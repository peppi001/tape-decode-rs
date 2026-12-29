//! Bounded, seek-aware preprocessing before the serial or shared RF reader.
use crate::reader::SampleSource;
use anyhow::{bail, Result};
use rayon::prelude::*;
use tape_decode::ghost_remove::{GhostBatch, GhostRemove, GhostTiming, HALO, PAYLOAD};
use std::sync::{Arc, atomic::{AtomicU64, Ordering}};
use std::time::{Duration, Instant};

#[derive(Default)]
pub(crate) struct Waits {
    pub data_ns: AtomicU64,
    pub demand_ns: AtomicU64,
}

#[derive(Default)]
struct Profile {
    waits: Arc<Waits>,
    samples: u64,
    reported: u64,
    input: Duration,
    parallel: Duration,
    pipeline: Duration,
    work: GhostTiming,
    blocks: Vec<GhostTiming>,
}

impl Profile {
    fn report(&mut self) {
        if self.samples == self.reported {
            return;
        }
        self.reported = self.samples;
        // Count actual processed samples, independent of MT read-ahead.
        let fields = self.samples as f64 / 800_000.0;
        let ms = |d: Duration| d.as_secs_f64() * 1000.0 / fields;
        let wait = |ns: &AtomicU64| ms(Duration::from_nanos(ns.load(Ordering::Relaxed)));
        let t = self.work;
        tracing::debug!(target: "ghost_remove",
            "Ghost RF ({:.1} PAL field equivalents, cumulative ms/field): input {:.3}, parallel wall {:.3}, pipeline wall {:.3}, decoder wait sum {:.3}, reader idle {:.3}, Rayon threads {}",
            fields, ms(self.input), ms(self.parallel), ms(self.pipeline), wait(&self.waits.data_ns),
            wait(&self.waits.demand_ns), rayon::current_num_threads());
        tracing::debug!(target: "ghost_remove",
            "Ghost work (sum of worker ms/field): analysis {:.3}, phase {:.3}, levels {:.3}, including FFT {:.3}, IFFT {:.3}, FM/atan2 {:.3}",
            ms(t.h), ms(t.z), ms(t.t), ms(t.fft), ms(t.ifft), ms(t.fm));
    }
}

impl Drop for Profile {
    fn drop(&mut self) {
        self.report();
    }
}

// Several blocks per worker reduce idle time at the refill barrier. Keep
// bounded read-ahead even on large machines, always in complete payloads.
fn batch_size() -> usize {
    (2 * rayon::current_num_threads()).clamp(8, 48) * PAYLOAD
}

pub struct FilteredSource {
    source: Box<dyn SampleSource>,
    filter: GhostRemove,
    scratch: GhostBatch,
    batch: usize,
    profile: Option<Profile>,
    // At refill, the first HALO entries are history. The rest is lookahead.
    raw: Vec<f32>,
    // A seekable source may be one batch ahead. A read error belongs to
    // that next batch and must not suppress already valid output.
    next: Vec<f32>,
    prefetched: Option<Result<usize>>,
    ready: Vec<f32>,
    original: Vec<f32>,
    cursor: usize,
    position: u64,
    eof: bool,
}

impl FilteredSource {
    pub fn new(source: Box<dyn SampleSource>) -> Self {
        Self {
            source,
            filter: GhostRemove::default(),
            scratch: GhostBatch::default(),
            batch: batch_size(),
            profile: tracing::enabled!(target: "ghost_remove", tracing::Level::DEBUG).then(Profile::default),
            raw: vec![0.0; HALO],
            next: Vec::new(),
            prefetched: None,
            ready: Vec::new(),
            original: Vec::new(),
            cursor: 0,
            position: 0,
            eof: false,
        }
    }

    pub(crate) fn waits(&self) -> Option<Arc<Waits>> {
        self.profile.as_ref().map(|p| Arc::clone(&p.waits))
    }

    fn refill(&mut self) -> Result<bool> {
        if self.eof {
            return Ok(false);
        }
        let wall = self.profile.as_ref().map(|_| Instant::now());
        let (retained, got) = if let Some(result) = self.prefetched.take() {
            (2 * HALO, result?)
        } else {
            let retained = self.raw.len();
            self.raw.resize(self.batch + 2 * HALO, 0.0);
            let started = self.profile.as_ref().map(|_| Instant::now());
            let got = self.source.read_rf(&mut self.raw[retained..])?;
            if let (Some(p), Some(start)) = (&mut self.profile, started) {
                p.input += start.elapsed();
            }
            (retained, got)
        };
        let available = retained + got - HALO;
        let n = available.min(self.batch);
        self.eof = available <= self.batch;
        if n == 0 {
            return Ok(false);
        }
        self.ready.resize(n, 0.0);
        self.original.clear();
        self.original.extend_from_slice(&self.raw[HALO..HALO+n]);
        // A pipe could block waiting for a future batch. Keep synchronous
        // reads there, and whenever we lack a complete right halo at EOF.
        let overlap = available == self.batch + HALO && self.source.is_seekable();
        let filter = &self.filter;
        let scratch = &mut self.scratch;
        let raw = &self.raw;
        let profile = &mut self.profile;
        let ready = &mut self.ready;
        if overlap {
            let next = &mut self.next;
            next.resize(self.batch + 2 * HALO, 0.0);
            next[..2 * HALO].copy_from_slice(&raw[n..n + 2 * HALO]);
            let source = &mut self.source;
            let ((result, elapsed), filtered) = rayon::join(
                || {
                    let start = wall.map(|_| Instant::now());
                    let result = source.read_rf(&mut next[2 * HALO..]);
                    // Recycled storage past a short read is not valid RF.
                    if let Ok(count) = &result {
                        next[2 * HALO + *count..].fill(0.0);
                    }
                    (result, start.map(|t| t.elapsed()))
                },
                || Self::filter_batch(filter, raw, ready, profile, scratch),
            );
            filtered?;
            if let (Some(p), Some(elapsed)) = (profile.as_mut(), elapsed) {
                p.input += elapsed;
            }
            std::mem::swap(&mut self.raw, &mut self.next);
            self.prefetched = Some(result);
        } else {
            Self::filter_batch(filter, raw, ready, profile, scratch)?;
            self.raw.copy_within(n..HALO + available, 0);
            self.raw.truncate(HALO + available - n);
        }
        self.cursor = 0;
        if let (Some(p), Some(start)) = (profile.as_mut(), wall) {
            // Read and filter times overlap. Only wall time covers both.
            p.pipeline += start.elapsed();
            p.samples += n as u64;
            if p.samples / 400_000_000 > p.reported / 400_000_000 {
                p.report();
            }
        }
        Ok(true)
    }

    fn filter_batch(
        filter: &GhostRemove,
        raw: &[f32],
        ready: &mut [f32],
        profile: &mut Option<Profile>,
        scratch: &mut GhostBatch,
    ) -> Result<()> {
        let n = ready.len();
        if filter.shared_pass() {
            let start = Instant::now();
            let timing = scratch.process(filter, &raw[..n+2*HALO], ready)?;
            if let Some(p) = profile {
                p.parallel += start.elapsed();
                p.work.h += timing.h;
                p.work.z += timing.z;
                p.work.t += timing.t;
                p.work.fft += timing.fft;
                p.work.ifft += timing.ifft;
                p.work.fm += timing.fm;
            }
            return Ok(());
        }
        let chunks = ready.par_chunks_mut(PAYLOAD).enumerate();
        if let Some(p) = profile {
            p.blocks.resize(n.div_ceil(PAYLOAD), GhostTiming::default());
            let start = Instant::now();
            chunks.zip(p.blocks.par_iter_mut()).try_for_each(|((i, out), timing)| {
                let from = i * PAYLOAD;
                *timing = filter.process_timed(&raw[from..from + out.len() + 2 * HALO], out)?;
                Ok::<(), anyhow::Error>(())
            })?;
            p.parallel += start.elapsed();
            for b in &p.blocks {
                p.work.h += b.h;
                p.work.z += b.z;
                p.work.t += b.t;
                p.work.fft += b.fft;
                p.work.ifft += b.ifft;
                p.work.fm += b.fm;
            }
        } else {
            chunks.try_for_each(|(i, out)| {
                let from = i * PAYLOAD;
                filter.process(&raw[from..from + out.len() + 2 * HALO], out)
            })?;
        }
        Ok(())
    }
}

impl SampleSource for FilteredSource {
    fn read(&mut self, out: &mut [f32]) -> Result<usize> {
        self.read_paired(out, &mut Vec::new())
    }

    fn read_paired(&mut self, out: &mut [f32], raw: &mut Vec<f32>) -> Result<usize> {
        let mut done = 0;
        while done < out.len() {
            if self.cursor == self.ready.len() && !self.refill()? {
                break;
            }
            let n = (self.ready.len() - self.cursor).min(out.len() - done);
            out[done..done + n].copy_from_slice(&self.ready[self.cursor..self.cursor + n]);
            raw.extend_from_slice(&self.original[self.cursor..self.cursor + n]);
            done += n;
            self.cursor += n;
        }
        self.position += done as u64;
        Ok(done)
    }

    fn is_seekable(&self) -> bool {
        self.source.is_seekable()
    }

    fn seek_samples(&mut self, sample: u64) -> Result<()> {
        if sample == self.position {
            return Ok(());
        }
        if !self.is_seekable() {
            if sample < self.position {
                bail!("cannot seek backward on a non-seekable RF input");
            }
            // The underlying pipe may already be ahead of the requested offset.
            let mut discard = vec![0.0; PAYLOAD];
            while sample > self.position {
                let n = (sample - self.position).min(PAYLOAD as u64) as usize;
                if self.read(&mut discard[..n])? < n {
                    break;
                }
            }
            return Ok(());
        }
        let start = sample.saturating_sub(HALO as u64);
        self.source.seek_samples(start)?;
        self.prefetched = None;
        self.ready.clear();
        self.cursor = 0;
        self.position = sample;
        self.raw.clear();
        self.raw.resize(HALO, 0.0);
        let history = (sample - start) as usize;
        self.eof = history != 0 && self.source.read(&mut self.raw[HALO - history..])? < history;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Input(usize);

    impl SampleSource for Input {
        fn read(&mut self, out: &mut [f32]) -> Result<usize> {
            let n = (batch_size() + 17).saturating_sub(self.0).min(out.len());
            for v in &mut out[..n] {
                *v = (((self.0 % 10) as f32) * std::f32::consts::TAU / 10.0).sin() * 0.2;
                self.0 += 1;
            }
            Ok(n)
        }

        fn is_seekable(&self) -> bool { true }

        fn seek_samples(&mut self, sample: u64) -> Result<()> {
            self.0 = sample as usize;
            Ok(())
        }
    }

    #[test]
    fn prefetch_matches_synchronous_reads_and_seek_discards_lookahead() {
        struct Samples { pos: usize, seekable: bool }
        impl SampleSource for Samples {
            fn is_seekable(&self) -> bool { self.seekable }
            fn seek_samples(&mut self, pos: u64) -> Result<()> {
                self.pos = pos as usize;
                Ok(())
            }
            fn read(&mut self, dst: &mut [f32]) -> Result<usize> {
                let n = dst.len().min((4 * PAYLOAD + 53).saturating_sub(self.pos));
                for v in &mut dst[..n] {
                    *v = ((self.pos % 1237) as f32 * 0.64).sin() * 0.12;
                    self.pos += 1;
                }
                Ok(n)
            }
        }
        let make = |seekable| {
            let mut s = FilteredSource::new(Box::new(Samples { pos: 0, seekable }));
            s.batch = PAYLOAD;
            s
        };
        let mut serial = make(false);
        let mut pipeline = make(true);
        let mut expected = vec![0.0; 4 * PAYLOAD + 80];
        let mut actual = expected.clone();
        let n = serial.read(&mut expected).unwrap();
        assert_eq!(n, 4 * PAYLOAD + 53);
        assert_eq!(pipeline.read(&mut actual[..7]).unwrap(), 7);
        assert!(pipeline.prefetched.is_some());
        pipeline.seek_samples(0).unwrap();
        assert!(pipeline.prefetched.is_none());
        assert_eq!(pipeline.read(&mut actual).unwrap(), n);
        assert_eq!(actual, expected);
        assert!(serial.prefetched.is_none());
        pipeline.seek_samples(23).unwrap();
        let mut raw = Vec::new();
        pipeline.read_paired(&mut actual[..41], &mut raw).unwrap();
        pipeline.read_paired(&mut actual[41..], &mut raw).unwrap();
        assert_eq!(raw.len(), n - 23);
        for (i, &v) in raw.iter().enumerate() {
            assert_eq!(v, (((i + 23) % 1237) as f32 * 0.64).sin() * 0.12);
        }
    }

    #[test]
    fn split_reads_tail_and_seek_keep_sample_positions() {
        let mut src = FilteredSource::new(Box::new(Input(0)));
        let mut data = vec![0.0; batch_size() + 40];
        assert_eq!(src.read(&mut data[..27]).unwrap(), 27);
        assert_eq!(src.read(&mut data[27..]).unwrap(), batch_size() - 10);
        let mut tail = [0.0; 25];
        assert_eq!(src.read(&mut tail).unwrap(), 0);
        src.seek_samples((batch_size() - 8) as u64).unwrap();
        assert_eq!(src.read(&mut tail).unwrap(), 25);
        for (actual, expected) in tail.iter().zip(&data[batch_size()-8..]) {
            assert!((actual - expected).abs() <= 3.0 / 32768.0);
        }
    }
}

