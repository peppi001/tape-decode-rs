//! Bounded, seek-aware preprocessing before the serial or shared RF reader.
use crate::reader::SampleSource;
use anyhow::{bail, Result};
use rayon::prelude::*;
use tape_decode::rf_sideband::{SidebandT, HALO, PAYLOAD};

const BATCH: usize = 16 * PAYLOAD;

pub struct FilteredSource {
    source: Box<dyn SampleSource>,
    filter: SidebandT,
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
            filter: SidebandT::default(),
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
        self.raw.resize(BATCH + 2 * HALO, 0.0);
        let got = self.source.read(&mut self.raw[retained..])?;
        let available = retained + got - HALO;
        let n = available.min(BATCH);
        self.eof = available <= BATCH;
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
