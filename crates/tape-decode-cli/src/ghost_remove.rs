//! Bounded, seek-aware preprocessing before the serial or shared RF reader.
use crate::reader::SampleSource;
use anyhow::{bail, Result};
use rayon::prelude::*;
use tape_decode::ghost_remove::{GhostRemove, GhostTiming, HALO, PAYLOAD};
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
            "Ghost RF ({:.1} PAL field equivalents, cumulative ms/field): input {:.3}, parallel wall {:.3}, decoder wait sum {:.3}, reader idle {:.3}, Rayon threads {}",
            fields, ms(self.input), ms(self.parallel), wait(&self.waits.data_ns),
            wait(&self.waits.demand_ns), rayon::current_num_threads());
        tracing::debug!(target: "ghost_remove",
            "Ghost work (sum of worker ms/field): H {:.3}, Z {:.3}, T {:.3}, including FFT {:.3}, IFFT {:.3}, FM/atan2 {:.3}",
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
    (3 * rayon::current_num_threads()).clamp(16, 96) * PAYLOAD
}

pub struct FilteredSource {
    source: Box<dyn SampleSource>,
    filter: GhostRemove,
    batch: usize,
    profile: Option<Profile>,
    // At refill, the first HALO entries are history. The rest is lookahead.
    raw: Vec<f32>,
    ready: Vec<f32>,
    cursor: usize,
    position: u64,
    eof: bool,
}

impl FilteredSource {
    pub fn new(source: Box<dyn SampleSource>) -> Self {
        Self {
            source,
            filter: GhostRemove::default(),
            batch: batch_size(),
            profile: tracing::enabled!(target: "ghost_remove", tracing::Level::DEBUG).then(Profile::default),
            raw: vec![0.0; HALO],
            ready: Vec::new(),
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
        let retained = self.raw.len();
        self.raw.resize(self.batch + 2 * HALO, 0.0);
        let started = self.profile.as_ref().map(|_| Instant::now());
        let got = self.source.read(&mut self.raw[retained..])?;
        if let (Some(p), Some(start)) = (&mut self.profile, started) {
            p.input += start.elapsed();
        }
        let available = retained + got - HALO;
        let n = available.min(self.batch);
        self.eof = available <= self.batch;
        if n == 0 {
            return Ok(false);
        }
        self.ready.resize(n, 0.0);
        let filter = &self.filter;
        let raw = &self.raw;
        let chunks = self.ready.par_chunks_mut(PAYLOAD).enumerate();
        if let Some(p) = &mut self.profile {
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
            p.samples += n as u64;
            if p.samples / 400_000_000 > p.reported / 400_000_000 {
                p.report();
            }
        } else {
            chunks.try_for_each(|(i, out)| {
                let from = i * PAYLOAD;
                filter.process(&raw[from..from + out.len() + 2 * HALO], out)
            })?;
        }
        self.cursor = 0;
        self.raw.copy_within(n..HALO + available, 0);
        self.raw.truncate(HALO + available - n);
        Ok(true)
    }
}

impl SampleSource for FilteredSource {
    fn read(&mut self, out: &mut [f32]) -> Result<usize> {
        let mut done = 0;
        while done < out.len() {
            if self.cursor == self.ready.len() && !self.refill()? {
                break;
            }
            let n = (self.ready.len() - self.cursor).min(out.len() - done);
            out[done..done + n].copy_from_slice(&self.ready[self.cursor..self.cursor + n]);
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
