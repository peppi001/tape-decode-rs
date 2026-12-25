//! Bounded, seek-aware preprocessing before the serial or shared RF reader.
use crate::reader::SampleSource;
use anyhow::{bail, Result};
use rayon::prelude::*;
use tape_decode::ghost_remove::{GhostRemove, HALO, PAYLOAD};

// Several blocks per worker reduce idle time at the refill barrier. Keep
// bounded read-ahead even on large machines, always in complete payloads.
fn batch_size() -> usize {
    (3 * rayon::current_num_threads()).clamp(16, 96) * PAYLOAD
}

pub struct FilteredSource {
    source: Box<dyn SampleSource>,
    filter: GhostRemove,
    batch: usize,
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
            raw: vec![0.0; HALO],
            ready: Vec::new(),
            cursor: 0,
            position: 0,
            eof: false,
        }
    }

    fn refill(&mut self) -> Result<bool> {
        if self.eof {
            return Ok(false);
        }
        let retained = self.raw.len();
        self.raw.resize(self.batch + 2 * HALO, 0.0);
        let got = self.source.read(&mut self.raw[retained..])?;
        let available = retained + got - HALO;
        let n = available.min(self.batch);
        self.eof = available <= self.batch;
        if n == 0 {
            return Ok(false);
        }
        self.ready.resize(n, 0.0);
        let filter = &self.filter;
        let raw = &self.raw;
        self.ready.par_chunks_mut(PAYLOAD).enumerate().try_for_each(|(i, out)| {
            let from = i * PAYLOAD;
            filter.process(&raw[from..from + out.len() + 2 * HALO], out)
        })?;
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
