//! Share the expensive RF transforms across adjacent normalization windows.
//! Each task owns exactly half a payload. This keeps the FFT grid aligned
//! across refills, including a partial final read.
use super::*;
use rayon::prelude::*;

const CHUNK: usize = HALO;
const LEN: usize = 7*VALID + 2*BORDER;
const OFFSET: usize = (LEN-CHUNK)/2;

thread_local! {
    static LOCAL: RefCell<Option<Workspace>> = const { RefCell::new(None) };
    static GAIN: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[derive(Default)]
pub struct GhostBatch {
    original: Vec<f32>,
    filtered: Vec<f32>,
    carrier: Vec<f32>,
    correction: Vec<f32>,
    timing: Vec<GhostTiming>,
}

impl GhostRemove {
    pub fn shared_pass(&self) -> bool {
        self.real.len() == SMALL/2+1
    }

    fn segment(&self, raw: &[f32], pos: usize, original: &mut [f32], filtered: &mut [f32],
               carrier: &mut [f32], correction: &mut [f32]) -> anyhow::Result<GhostTiming> {
        LOCAL.with(|slot| {
            let mut slot = slot.borrow_mut();
            let w = slot.get_or_insert_with(|| Workspace::sized(self, LEN));
            let mut t = GhostTiming::default();
            let start = Instant::now();
            let lo = pos.saturating_sub(OFFSET);
            let skip = OFFSET.saturating_sub(pos);
            let count = (LEN-skip).min(raw.len()-lo);
            let source = if count == LEN {
                Some(&raw[lo..lo+LEN])
            } else {
                w.input[..skip].fill(0.0);
                w.input[skip..skip+count].copy_from_slice(&raw[lo..lo+count]);
                w.input[skip+count..].fill(0.0);
                None
            };
            self.tiles(w, &mut t, true, source, None)?;
            t.h = start.elapsed();
            let start = Instant::now();
            phase(&w.re, &w.im, &mut w.delta, &mut t, &mut w.phase, true);
            t.z = start.elapsed();
            let start = Instant::now();
            let range = OFFSET..OFFSET+original.len();
            for ((x,&r),&q) in original.iter_mut().zip(&w.re[range.clone()]).zip(&w.im[range.clone()]) {
                *x = (r*r+q*q).sqrt();
            }
            correction.copy_from_slice(&w.delta[range]);
            self.tiles(w, &mut t, false, source, Some((OFFSET,carrier,filtered)))?;
            t.t = start.elapsed();
            Ok(t)
        })
    }
}

// Reduce independent windows together so the CPU can overlap their
// dependency chains. Keep each sum in its original left-to-right f32 order.
fn envelope_levels(x: &[f32], y: &[f32]) -> ([f32; 4], f32) {
    assert_eq!(x.len(), 5 * STEP);
    assert_eq!(x.len(), y.len());
    let mut before = [0.0_f32; 4];
    let mut after = [0.0_f32; 4];
    // The dropout reference starts at the second window. Accumulate
    // its prefix alongside the independent level sums, reusing x loads.
    let mut reference = -0.0_f32;
    for i in 0..2*STEP {
        reference += x[i+STEP];
        for j in 0..4 {
            before[j] += x[i+j*STEP];
            after[j] += y[i+j*STEP];
        }
    }
    for &v in &x[3*STEP..4*STEP] { reference += v; }
    let levels = std::array::from_fn(|j| {
        let den = after[j] / (2*STEP) as f32;
        if den > 1e-10 {
            ((before[j] / (2*STEP) as f32)/den).clamp(0.75,1.25)-1.0
        } else {
            0.0
        }
    });
    (levels, reference / PAYLOAD as f32)
}

impl GhostBatch {
    pub fn process(&mut self, filter: &GhostRemove, raw: &[f32], out: &mut [f32])
        -> anyhow::Result<GhostTiming>
    {
        anyhow::ensure!(filter.shared_pass() && raw.len() == out.len()+2*HALO);
        let n = raw.len();
        self.original.resize(n,0.0);
        self.filtered.resize(n,0.0);
        self.carrier.resize(n,0.0);
        self.correction.resize(n,0.0);
        self.timing.resize(n.div_ceil(CHUNK), GhostTiming::default());
        let Self { original, filtered, carrier, correction, timing } = self;
        original.par_chunks_mut(CHUNK)
            .zip(filtered.par_chunks_mut(CHUNK))
            .zip(carrier.par_chunks_mut(CHUNK))
            .zip(correction.par_chunks_mut(CHUNK))
            .zip(timing.par_iter_mut()).enumerate()
            .try_for_each(|(i, ((((a,b),c),d),t))| -> anyhow::Result<()> {
                *t = filter.segment(raw, i*CHUNK, a,b,c,d)?;
                Ok(())
            })?;

        let mut total = GhostTiming::default();
        for t in timing.iter() {
            total.h += t.h;
            total.z += t.z;
            total.t += t.t;
            total.fm += t.fm;
            total.fft += t.fft;
            total.ifft += t.ifft;
        }
        // Keep the original payload boundaries for envelope matching and
        // dropout decisions. A partial payload needs one final gain knot.
        let elapsed = out.par_chunks_mut(PAYLOAD).enumerate()
            .map(|(index, dest)| -> anyhow::Result<Duration> {
                let start = Instant::now();
                let base = index*PAYLOAD;
                let lo = base+HALO;
                let (levels,reference) = if dest.len() == PAYLOAD {
                    let span = lo-STEP..lo+PAYLOAD+STEP;
                    envelope_levels(&original[span.clone()], &filtered[span])
                } else {
                    let mut levels = [0.0; PAYLOAD/STEP+1];
                    for (j, level) in levels[..=dest.len().div_ceil(STEP)].iter_mut().enumerate() {
                        let center = lo+j*STEP;
                        let range = center-STEP..(center+STEP).min(n);
                        let den = mean(&filtered[range.clone()]);
                        if den > 1e-10 {
                            *level = (mean(&original[range])/den).clamp(0.75,1.25)-1.0;
                        }
                    }
                    (levels,mean(&original[lo..lo+dest.len()]))
                };
                GAIN.with(|slot| -> anyhow::Result<()> {
                    let mut buf = slot.borrow_mut();
                    buf.resize(N,1.0);
                    let env = &original[base..(base+N).min(n)];
                    let guarded = protection(env,reference, &mut buf);
                    for (k, part) in dest.chunks_mut(STEP).enumerate() {
                        let j = lo+k*STEP;
                        let range = j..j+part.len();
                        let x = &raw[range.clone()];
                        let d = &correction[range.clone()];
                        let a = &carrier[range];
                        let slope = levels[k+1]-levels[k];
                        let gain = &buf[HALO+k*STEP..HALO+k*STEP+part.len()];
                        let mut first = 0;
                        #[cfg(target_arch = "x86_64")]
                        if !guarded && is_x86_feature_detected!("avx2") {
                            // SAFETY: feature checked here and lengths checked by the helper.
                            first = unsafe { avx2::finish(x,d,a,levels[k],slope,part)? };
                        }
                        for i in first..part.len() {
                            let weight = if guarded { gain[i] } else { 1.0 };
                            let level = levels[k]+slope*(i as f32/STEP as f32);
                            let value = x[i]+weight*(d[i]+level*a[i]);
                            part[i] = (value*32768.0).round_ties_even().clamp(-32768.0,32767.0)/32768.0;
                        }
                        anyhow::ensure!(part[first..].iter().all(|v| v.is_finite()), "Non-finite RF sample");
                    }
                    Ok(())
                })?;
                Ok(start.elapsed())
            }).try_reduce(Duration::default, |a,b| Ok(a+b))?;
        total.t += elapsed;
        Ok(total)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleaved_levels_keep_scalar_bits() {
        let x: Vec<_> = (0..5*STEP).map(|i| (i%157) as f32/113.0).collect();
        let y: Vec<_> = (0..5*STEP).map(|i| (i%131) as f32/101.0).collect();
        let (levels,reference) = envelope_levels(&x,&y);
        assert_eq!(reference.to_bits(),mean(&x[STEP..4*STEP]).to_bits());
        for (i, v) in levels.iter().enumerate() {
            let r = i*STEP..(i+2)*STEP;
            let expected = (mean(&x[r.clone()])/mean(&y[r])).clamp(0.75,1.25)-1.0;
            assert_eq!(v.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn shared_pass_preserves_dropout_and_refill_boundaries() {
        let filter = GhostRemove::plan(true);
        let mut batch = GhostBatch::default();
        let mut signal: Vec<f32> = (0..3*PAYLOAD+2*HALO+33)
            .map(|i| (0.25*(i as f64*0.68).sin()) as f32).collect();
        let center = HALO+PAYLOAD;
        signal[center-400..center+400].fill(0.0);
        let mut together = vec![0.0; 3*PAYLOAD+33];
        batch.process(&filter,&signal,&mut together).unwrap();
        assert!(together[PAYLOAD-200..PAYLOAD+200].iter().all(|&x| x == 0.0));
        let mut split = vec![0.0; together.len()];
        for (i,p) in split.chunks_mut(PAYLOAD).enumerate() {
            let lo = i*PAYLOAD;
            batch.process(&filter,&signal[lo..lo+p.len()+2*HALO],p).unwrap();
        }
        assert_eq!(split,together);
        let mut reference = vec![0.0;PAYLOAD];
        filter.process(&signal[..N],&mut reference).unwrap();
        for (a,b) in reference.iter().zip(&together) {
            assert!((a-b).abs() <= 2.0/32768.0);
        }
    }
}
