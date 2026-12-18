use std::fs::File;
use std::collections::VecDeque;
use tape_decode::crosshatch::{Config,Field,Stream};
use std::io::{Seek, SeekFrom, Write};
use std::time::{Duration,Instant};
use std::sync::mpsc::{sync_channel,SyncSender,Receiver};
use std::thread::{self,JoinHandle};

use anyhow::{Context as _, Result};
use tape_decode::{DecoderMetadata, LumaOutput, WriteableField};

use crate::metadata::metadata_to_tbc;

struct WriterCore {
    outfile_video: File,
    restoration: Option<Stream>,
    pending_metadata: VecDeque<Option<DecoderMetadata>>,
    outfile_chroma: Option<File>,
    /// JSON sidecar, kept open and rewritten incrementally: after every field the
    /// file on disk is a complete, valid document (see [`Self::write_writeable`]).
    json_file: Option<File>,
    /// Byte offset of the array-closing `]` in the JSON file — i.e. just past the
    /// last field object written. The next field, or the final metadata, is
    /// written starting here, overwriting the previous `]` + trailing metadata.
    json_field_end: u64,
    field_count: usize,
    first_field_write: Option<Instant>,
    last_field_write: Option<Instant>,
}

// Restoration and file writes consume the final, already stitched sequence.
// A bounded FIFO allows the stitcher to continue while the preceding field
// is corrected. No correction is performed on speculative worker fields.
enum WriteMessage {
    Field(WriteableField,Option<DecoderMetadata>),
    Close(Option<DecoderMetadata>),
}
enum WriterMode {
    Direct(WriterCore),
    Pipeline { tx:SyncSender<WriteMessage>, join:JoinHandle<Result<()>> },
}
pub struct DecodeWriter {
    mode:Option<WriterMode>,
    queue_wait:Duration,
    queued_fields:usize,
}
impl DecodeWriter {
    pub fn new(luma:File,chroma:Option<File>,metadata:Option<File>)->Result<Self> {
        Ok(Self{mode:Some(WriterMode::Direct(WriterCore::new(luma,chroma,metadata)?)),
            queue_wait:Duration::ZERO,queued_fields:0})
    }
    pub(crate) fn set_restoration(&mut self,config:Option<Config>,threads:usize)->Result<()> {
        let Some(config)=config else {return Ok(());};
        // Private Rayon pool: avoid launching a second full-machine-sized
        // pool alongside the RF decoder's own worker threads.
        let pool=rayon::ThreadPoolBuilder::new().num_threads(threads)
            .thread_name(|i|format!("restoration-{i}")).build()?;
        let Some(WriterMode::Direct(mut core))=self.mode.take() else {
            anyhow::bail!("restoration writer already initialized");
        };
        core.restoration=Some(Stream::new(config));
        const QUEUE_FIELDS:usize=8;
        let (tx,rx)=sync_channel(QUEUE_FIELDS);
        let join=thread::Builder::new().name("restoration-output".into()).spawn(move ||
            pool.install(move || run_pipeline(core,rx)))?;
        self.mode=Some(WriterMode::Pipeline{tx,join});
        tracing::info!(threads,queue_fields=QUEUE_FIELDS,"Restoration output pipeline");
        Ok(())
    }
    pub(crate) fn write_writeable(&mut self,field:&WriteableField,metadata:Option<&DecoderMetadata>)->Result<()> {
        let sent=match self.mode.as_mut().context("output writer closed")? {
            WriterMode::Direct(core)=>return core.write_writeable(field,metadata),
            WriterMode::Pipeline{tx,..}=>{
                let started=Instant::now();
                let sent=tx.send(WriteMessage::Field(field.clone(),metadata.cloned()));
                self.queue_wait+=started.elapsed();
                self.queued_fields+=1;
                sent
            }
        };
        if sent.is_err(){
            if let Some(WriterMode::Pipeline{tx,join})=self.mode.take(){
                drop(tx);
                join_pipeline(join)?;
            }
            anyhow::bail!("restoration output pipeline stopped unexpectedly");
        }
        Ok(())
    }
    pub(crate) fn close(&mut self,metadata:Option<DecoderMetadata>)->Result<()> {
        match self.mode.take().context("output writer closed")? {
            WriterMode::Direct(mut core)=>core.close(metadata),
            WriterMode::Pipeline{tx,join}=>{
                let sent=tx.send(WriteMessage::Close(metadata));
                drop(tx);
                join_pipeline(join)?;
                sent.context("restoration output pipeline closed before EOF")?;
                if self.queued_fields>0{
                    tracing::debug!("Restoration queue wait: {:.3} s ({:.3} ms/field over {} fields)",
                        self.queue_wait.as_secs_f64(),self.queue_wait.as_secs_f64()*1000.0/self.queued_fields as f64,self.queued_fields);
                }
                Ok(())
            }
        }
    }
}
impl Drop for DecodeWriter {
    fn drop(&mut self) {
        // On an early RF/read error, disconnect the queue and join. Never
        // leave a background writer racing file cleanup or process exit.
        if let Some(WriterMode::Pipeline{tx,join})=self.mode.take(){
            drop(tx);
            let _=join.join();
        }
    }
}
fn join_pipeline(join:JoinHandle<Result<()>>)->Result<()> {
    join.join().map_err(|_|anyhow::anyhow!("restoration output thread panicked"))?
}
fn run_pipeline(mut core:WriterCore,rx:Receiver<WriteMessage>)->Result<()> {
    while let Ok(message)=rx.recv(){
        match message {
            WriteMessage::Field(field,metadata)=>core.write_writeable(&field,metadata.as_ref())?,
            WriteMessage::Close(metadata)=>return core.close(metadata),
        }
    }
    Ok(())
}

fn fps(field_count: usize, elapsed: f64) -> f64 {
    if elapsed > 0.0 {
        field_count as f64 / (elapsed * 2.0)
    } else {
        0.0
    }
}

impl WriterCore {
    pub fn new(luma: File, chroma: Option<File>, mut metadata: Option<File>) -> Result<Self> {
        const FIELDS_OPEN: &[u8] = b"{\"fields\":[";
        if let Some(metadata) = metadata.as_mut() {
            let mut chunk = FIELDS_OPEN.to_vec();
            append_tail(&mut chunk, None, 0)?;
            metadata.write_all(&chunk)?;
        }
        Ok(Self {
            outfile_video: luma,
            restoration: None,
            pending_metadata: VecDeque::new(),
            outfile_chroma: chroma,
            json_file: metadata,
            json_field_end: FIELDS_OPEN.len() as u64,
            field_count: 0,
            first_field_write: None,
            last_field_write: None,
        })
    }

    pub(crate) fn write_writeable(
        &mut self,
        field: &WriteableField,
        metadata: Option<&DecoderMetadata>,
    ) -> Result<()> {
        if let Some(stream)=self.restoration.as_mut() {
            self.pending_metadata.push_back(metadata.cloned());
            if let Some(out)=stream.push(Field::new(field.clone()))? {
                let meta=self.pending_metadata.pop_front().context("missing restoration metadata")?;
                self.write_picture(&out.inner,meta.as_ref(),Some(&out))?;
            }
            return Ok(());
        }
        self.write_picture(field,metadata,None)
    }

    fn write_picture(&mut self,field:&WriteableField,metadata:Option<&DecoderMetadata>,restored:Option<&Field>)->Result<()> {
        if let Some(out)=restored {
            write_native_slice(&mut self.outfile_video,out.luma())?;
        } else {
            match field.luma() {
                LumaOutput::Encoded(values) => write_native_slice(&mut self.outfile_video, values)?,
                LumaOutput::Raw(values) => write_native_slice(&mut self.outfile_video, values)?,
            }
        }
        if let Some(outfile) = &mut self.outfile_chroma {
            if let Some(out)=restored {
                write_native_slice(outfile,out.chroma().context("missing restored chroma")?)?;
            } else {
                let chroma=field.chroma_output().context("missing chroma output for chroma file")?;
                write_native_slice(outfile,&chroma)?;
            }
        }
        let now = Instant::now();
        let start = self.first_field_write.get_or_insert(now);
        self.last_field_write = Some(now);

        self.field_count += 1;

        if let Some(json_file) = self.json_file.as_mut() {
            // Starting at the array-closing `]`, append this field's object followed
            // by a fresh `]` and the metadata "as if decoding had finished here", so
            // the file is a complete, valid document the instant it hits disk. Track
            // where this field's object ends and seek back there: the next field
            // overwrites the tail with `,<field>]...`, and the final pass overwrites
            // it with the authoritative metadata. Field + tail go out as one write.

            let mut chunk = Vec::new();
            if self.field_count > 1 {
                chunk.push(b',');
            }
            serde_json::to_writer(&mut chunk, &field.info)?;
            let field_end = self.json_field_end + chunk.len() as u64;

            json_file.seek(SeekFrom::Start(self.json_field_end))?;
            append_tail(&mut chunk, metadata, self.field_count)?;
            json_file.write_all(&chunk)?;

            self.json_field_end = field_end;
        }

        const LOG_INTERVAL: usize = 500;

        let field_num = self.field_count;
        tracing::debug!("Written field {field_num}");
        if field_num.is_multiple_of(LOG_INTERVAL) {
            let elapsed = now.duration_since(*start).as_secs_f64();
            let fps = fps(field_num, elapsed);
            tracing::info!(
                "Decoded {} fields so far in {:.3}s ({:.2} FPS)",
                field_num,
                elapsed,
                fps
            );
        }

        Ok(())
    }

    pub(crate) fn close(&mut self, metadata: Option<DecoderMetadata>) -> Result<()> {
        if let Some(mut stream)=self.restoration.take(){
            while let Some(out)=stream.pop(){
                let meta=self.pending_metadata.pop_front().context("missing restoration metadata at EOF")?;
                self.write_picture(&out.inner,meta.as_ref(),Some(&out))?;
            }
            anyhow::ensure!(self.pending_metadata.is_empty(),"unflushed restoration fields");
            stream.log_timings();
        }
        let field_count = self.field_count;
        let elapsed = match (self.first_field_write, self.last_field_write) {
            (Some(first), Some(last)) => last.duration_since(first).as_secs_f64(),
            _ => 0.0,
        };
        let fps = fps(field_count, elapsed);
        tracing::info!(
            "Decode finished: {} fields in {:.3}s ({:.2} FPS)",
            field_count,
            elapsed,
            fps,
        );

        if let Some(json_file) = self.json_file.as_mut() {
            // Overwrite the trailing `]` + metadata with the final, authoritative
            // metadata and truncate, so the file matches a one-shot serialization
            // exactly (the array was opened up front by `open`).
            let mut chunk = Vec::new();
            append_tail(&mut chunk, metadata.as_ref(), field_count)?;
            json_file.seek(SeekFrom::Start(self.json_field_end))?;
            json_file.write_all(&chunk)?;
            json_file.set_len(self.json_field_end + chunk.len() as u64)?;
        }

        Ok(())
    }
}

/// Append the array-closing `]`, the flattened metadata (when present), and the
/// document-closing `}` plus newline to `chunk`. With `metadata` set this yields
/// `],"pcmAudioParameters":{…},"videoParameters":{…}}\n`; without it, `]}\n`.
fn append_tail(
    chunk: &mut Vec<u8>,
    metadata: Option<&DecoderMetadata>,
    field_count: usize,
) -> Result<()> {
    chunk.push(b']');
    if let Some(metadata) = metadata {
        // Serialize the metadata object on its own, then splice its body into the
        // root by replacing its leading `{` with `,` and dropping its trailing `}`.
        let bytes = serde_json::to_vec(&metadata_to_tbc(metadata, field_count))?;
        chunk.push(b',');
        chunk.extend_from_slice(&bytes[1..bytes.len() - 1]);
    }
    chunk.push(b'}');
    chunk.push(b'\n');
    Ok(())
}

fn write_native_slice<T>(file: &mut dyn Write, values: &[T]) -> Result<()> {
    // Write the values' native-endian bytes directly, without an intermediate buffer.
    let bytes = unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    };
    file.write_all(bytes)?;
    Ok(())
}
