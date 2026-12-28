//! Optional PAL VHS ghost removal preprocessor, before any decoder RF filtering.
//! Overlap-save discards the support of the cascaded FIRs, detectors and
//! sync mask. No filter state is shared between workers or recordings.
mod taps;
mod s5;
mod s5_model;
mod m1;
mod m1_model;
mod m2;
mod m2_model;
mod texture;

use num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::cell::{Cell, RefCell};
use std::time::{Duration, Instant};
use std::sync::Arc;

const N: usize = 32768;
const T_HALO: usize = 2048;
const T_PAYLOAD: usize = N - 2 * T_HALO;
// Two T blocks per task. S5 looks three lines out for confidence, then
// up to two more lines for gap repair. Leave room for FIR and T support.
pub const HALO: usize = 19_456;
pub const PAYLOAD: usize = 2 * T_PAYLOAD;

// Signals are one full RF block. Keep a bounded free list per worker.
// Buffers are always initialized, but callers must overwrite every entry
// before reading it, or use zeroed() for accumulators.
thread_local! {
    static FREE: RefCell<Vec<Vec<f32>>> = const { RefCell::new(Vec::new()) };
}

#[derive(Debug, PartialEq)]
struct Signal(Vec<f32>);

impl Signal {
    fn acquire() -> Self {
        Self(FREE.with(|pool| pool.borrow_mut().pop()).unwrap_or_else(|| vec![0.0; N]))
    }

    fn zeroed() -> Self {
        let mut block = Self::acquire();
        block.fill(0.0);
        block
    }
}

impl std::ops::Deref for Signal {
    type Target = [f32];
    fn deref(&self) -> &[f32] { &self.0[..N] }
}

impl std::ops::DerefMut for Signal {
    fn deref_mut(&mut self) -> &mut [f32] { &mut self.0[..N] }
}

impl Drop for Signal {
    fn drop(&mut self) {
        let _ = FREE.try_with(|pool| {
            let mut free = pool.borrow_mut();
            if free.len() < 12 {
                free.push(std::mem::take(&mut self.0));
            }
        });
    }
}

type Spectrum = Vec<Complex32>;

pub struct GhostRemove {
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    kernels: Vec<Spectrum>,
    pulse: [f32; 81],
}

#[derive(Clone, Copy)]
enum Filter {
    Rf, RfQ, Eq, EqQ, Echo, Base, Low, Upper, Ext, Noise, Mid, Inverse, Project,
}

fn map(mut f: impl FnMut(usize) -> f32) -> Signal {
    let mut out = Signal::acquire();
    for (i, dst) in out.iter_mut().enumerate() {
        *dst = f(i);
    }
    out
}

// The FFT domain is periodic. All wrap-around samples are in the discarded halo.
#[inline]
fn at(i: usize, delta: isize) -> usize {
    i.wrapping_add_signed(delta) & (N - 1)
}

fn mean(x: &[f32], width: usize) -> Signal {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: this kernel needs AVX2 only, independent of the FM backend.
        return unsafe { avx2::mean(x, width) };
    }
    scalar_mean(x, width)
}

fn scalar_mean(x: &[f32], width: usize) -> Signal {
    let start = -((width / 2) as isize);
    let mut sum = (0..width).map(|j| x[at(j, start)] as f64).sum::<f64>();
    map(|i| {
        let v = (sum / width as f64) as f32;
        sum += x[at(i, start + width as isize)] as f64 - x[at(i, start)] as f64;
        v
    })
}

// A thresholded event only needs the peak test at its own position.
// Keep equal maxima, including plateaus that straddle the block boundary.
#[inline]
fn is_peak(x: &[f32], i: usize, radius: isize) -> bool {
    let v = x[i];
    (1..=radius).all(|d| x[at(i, -d)] <= v && x[at(i, d)] <= v)
}

// Event trains are sparse and nonnegative. Scatter each peak over the
// output interval containing it. For even widths the right side is longer.
fn gate(x: &[f32], width: usize, delay: isize, smooth: usize) -> Signal {
    let mut m = Signal::zeroed();
    let start = delay + (width / 2) as isize + 1 - width as isize;
    for (i, &v) in x.iter().enumerate() {
        if v > 0.0 {
            let first = at(i, start);
            for j in 0..width {
                let dst = &mut m[(first + j) & (N - 1)];
                *dst = (*dst).max(v);
            }
        }
    }
    mean(&m, smooth)
}

fn unit(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

/// Per-block elapsed time. The FFT and FM counters are subsets of H/Z/T.
#[derive(Clone, Copy, Default)]
pub struct GhostTiming {
    pub h: Duration,
    pub z: Duration,
    pub t: Duration,
    pub fft: Duration,
    pub ifft: Duration,
    pub fm: Duration,
}

thread_local! {
    // No clock reads on the normal path. Each block stays on one worker.
    static TIMING: Cell<Option<GhostTiming>> = const { Cell::new(None) };
}

#[inline]
fn measure<T>(counter: fn(&mut GhostTiming) -> &mut Duration, run: impl FnOnce() -> T) -> T {
    TIMING.with(|slot| {
        if slot.get().is_none() {
            return run();
        }
        let start = Instant::now();
        let value = run();
        let elapsed = start.elapsed();
        // Fetch after running so nested counters are preserved.
        let mut totals = slot.get().unwrap();
        *counter(&mut totals) += elapsed;
        slot.set(Some(totals));
        value
    })
}

const SCALE: f32 = 40.0 / std::f32::consts::TAU;

#[inline]
fn scalar_sample(re: &[f32], im: &[f32], i: usize) -> f32 {
    let j = at(i, -1);
    let cross = im[i] * re[j] - re[i] * im[j];
    let dot = re[i] * re[j] + im[i] * im[j];
    cross.atan2(dot) * SCALE
}

#[cfg(target_arch = "x86_64")]
mod avx2;

#[cfg(target_arch = "x86_64")]
fn vector_backend() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        let reason = if std::env::var_os("TAPE_DECODE_GHOST_SCALAR").as_deref()
            == Some(std::ffi::OsStr::new("1")) {
            "scalar (override)"
        } else if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            "scalar (CPU)"
        } else {
            // Different host math libraries need not round atan2f identically.
            // Exercise the common carrier band and both scalar boundaries.
            let mut phase = 0.0_f64;
            let mut r = vec![0.0; N];
            let mut q = vec![0.0; N];
            for i in 0..N {
                phase += if i < N / 2 {
                    0.46 + i as f64 * (1.06 / N as f64)
                } else {
                    0.48 + ((i * 7919) % 4096) as f64 / 8192.0
                };
                let (s, c) = phase.sin_cos();
                r[i] = (c * 8000.0) as f32;
                q[i] = (s * 8000.0) as f32;
            }
            // SAFETY: both CPU features were checked above.
            let result = unsafe { avx2::frequency(&r, &q) };
            if result.iter().enumerate().all(|(i, v)| {
                v.to_bits() == scalar_sample(&r, &q, i).to_bits()
            }) {
                tracing::debug!(target: "ghost_remove", "Ghost FM: AVX2 + FMA (self-test passed)");
                return true;
            }
            "scalar (host atan2 mismatch)"
        };
        tracing::debug!(target: "ghost_remove", "Ghost FM: {}", reason);
        false
    })
}

fn frequency(re: &[f32], im: &[f32]) -> Signal {
    #[cfg(target_arch = "x86_64")]
    if vector_backend() {
        // SAFETY: vector_backend checks AVX2 and FMA before enabling this path.
        return measure(|t| &mut t.fm, || unsafe { avx2::frequency(re, im) });
    }
    measure(|t| &mut t.fm, || map(|i| scalar_sample(re, im, i)))
}

fn events(freq: &[f32], threshold: f32, scale: f32, rebound: Option<(f32, f32)>) -> Signal {
    let f = mean(freq, 8);
    let slope = map(|i| f[at(i, -6)] - f[at(i, 6)]);
    let late = rebound.map(|_| mean(&f, 20));
    map(|i| {
        let g = slope[i];
        if g <= threshold || g >= 4.2 || !is_peak(&slope, i, 15) {
            return 0.0;
        }
        let mut strength = unit((g - threshold) * scale);
        if let (Some((floor, gain)), Some(late)) = (rebound, &late) {
            // The original 11-sample peak is centered 17 samples ahead.
            let early = (12..=22).map(|d| f[at(i, d)]).fold(f32::NEG_INFINITY, f32::max);
            strength *= unit((early - late[at(i, 43)] - floor) * gain);
        }
        strength
    })
}

// RealFFT destroys its input. Reuse those buffers and the planner's scratch
// per worker, never sharing mutable state between concurrent blocks.
#[derive(Default)]
struct Workspace {
    input: Vec<f32>,
    bins: Spectrum,
    product: Spectrum,
    scratch: Spectrum,
}

thread_local! {
    static FFT_WORK: RefCell<Workspace> = RefCell::new(Workspace::default());
}

impl Default for GhostRemove {
    fn default() -> Self {
        use taps::*;
        let mut planner = RealFftPlanner::<f32>::new();
        let forward = planner.plan_fft_forward(N);
        let inverse = planner.plan_fft_inverse(N);
        let kernels = [RF, RF_Q, EQ, EQ_Q, ECHO, BASE, LOW, UPPER, EXT, NOISE, MID, INVERSE, PROJECT]
            .iter().enumerate().map(|(index, h)| {
                let odd = index == Filter::RfQ as usize || index == Filter::EqQ as usize;
                let mut x = vec![0.0; N];
                for (i, &v) in h.iter().enumerate() {
                    x[i] = v / N as f32;
                    if i != 0 {
                        x[N-i] = if odd { -x[i] } else { x[i] };
                    }
                }
                let mut spec = forward.make_output_vec();
                forward.process(&mut x, &mut spec).unwrap();
                spec
            }).collect();
        // H reference, sampled at 40 MS/s. Positive offsets follow the edge.
        let pulse = std::array::from_fn(|j| {
            let t = j as f64 - 40.0;
            let bell = |center: f64, width: f64| (-0.5 * ((t - center) / width).powi(2)).exp();
            (-0.55 * bell(9.0, 4.0) + 0.27 * bell(16.0, 3.8) + 0.065 * bell(1.0, 3.8)) as f32
        });
        Self { forward, inverse, kernels, pulse }
    }
}

// A block stays on one worker. Reserve all storage once before the five
// forward transforms, including the larger of the two scratch requirements.
impl Workspace {
    fn prepare(&mut self, plan: &GhostRemove) {
        let scratch = plan.forward.get_scratch_len().max(plan.inverse.get_scratch_len());
        self.input.resize(N, 0.0);
        self.bins.resize(N / 2 + 1, Complex32::default());
        self.product.resize(N / 2 + 1, Complex32::default());
        self.scratch.resize(scratch, Complex32::default());
    }

    fn forward(&mut self, plan: &GhostRemove, x: &[f32]) {
        self.input.copy_from_slice(x);
        Self::transform(plan, &mut self.input, &mut self.bins, &mut self.scratch);
    }

    fn transform(plan: &GhostRemove, x: &mut [f32], bins: &mut [Complex32], scratch: &mut [Complex32]) {
        measure(|t| &mut t.fft, || {
            plan.forward.process_with_scratch(x, bins, scratch).unwrap();
        });
    }

    fn inverse(plan: &GhostRemove, bins: &mut [Complex32], scratch: &mut [Complex32]) -> Signal {
        let mut out = Signal::acquire();
        measure(|t| &mut t.ifft, || {
            plan.inverse.process_with_scratch(bins, &mut out, scratch).unwrap();
        });
        out
    }

    // Preserve the forward spectrum while more filters still need it.
    fn filter(&mut self, plan: &GhostRemove, k: Filter) -> Signal {
        let kernel = &plan.kernels[k as usize];
        for ((dst, &x), &h) in self.product.iter_mut().zip(&self.bins).zip(kernel) {
            *dst = x * h;
        }
        Self::inverse(plan, &mut self.product, &mut self.scratch)
    }

    // Only the last filter of each stage may consume the spectrum.
    // The following forward transform overwrites every bin.
    fn last_filter(&mut self, plan: &GhostRemove, k: Filter) -> Signal {
        for (x, &h) in self.bins.iter_mut().zip(&plan.kernels[k as usize]) {
            *x = *x * h;
        }
        Self::inverse(plan, &mut self.bins, &mut self.scratch)
    }

    fn fm(&mut self, plan: &GhostRemove) -> Signal {
        let re = self.filter(plan, Filter::Rf);
        let im = self.filter(plan, Filter::RfQ);
        frequency(&re, &im)
    }
}

impl GhostRemove {
    // H operates on the original RF before the existing T pipeline. Detect
    // overshoot only when the carrier settles on a brighter plateau.
    fn correct_rising_edges(&self, x: &mut [f32], fft: &mut Workspace) -> (Signal, Signal, Signal) {
        fft.forward(self, x);
        let re = fft.filter(self, Filter::Rf);
        let im = fft.last_filter(self, Filter::RfQ);
        let f = mean(&frequency(&re, &im), 8);
        let slope = map(|i| f[at(i, 6)] - f[at(i, -6)]);
        let before = mean(&f, 20);
        let after = mean(&f, 19);
        let mut phase = Signal::zeroed();
        for (i, &g) in slope.iter().enumerate() {
            if g <= 0.48 || g >= 3.6 || !is_peak(&slope, i, 14) {
                continue;
            }
            let pre = before[at(i, -16)];
            let post = after[at(i, 27)];
            let weight = unit((g - 0.48) * 1.5)
                * unit((post - pre - 0.03) * 4.3)
                * unit((f[at(i, 6)] - post - 0.22) * 1.9)
                * (unit((4.41 - pre) * 6.0) * unit((post - 4.19) * 6.0));
            if weight > 0.0 {
                for (j, &tap) in self.pulse.iter().enumerate() {
                    phase[at(i, j as isize - 40)] += weight * tap;
                }
            }
        }
        drop((slope, before, after));
        for (i, v) in x.iter_mut().enumerate() {
            if phase[i] != 0.0 {
                let (sin, cos) = phase[i].sin_cos();
                *v += (cos - 1.0) * re[i];
                *v -= sin * im[i];
            }
            *v = v.round_ties_even();
        }
        (re, im, f)
    }

    // Reproduce the Z reference, including its s16 intermediate rounding.
    fn condition(&self, mut x: Signal, fft: &mut Workspace) -> Signal {
        use Filter::*;
        fft.forward(self, &x);
        let area = gate(&events(&fft.fm(self), 0.38, 2.0, Some((0.02, 5.0))), 125, 16, 39);
        // H already rounded x. An empty mask makes this whole stage identity.
        if area.iter().all(|&v| v == 0.0) {
            return x;
        }
        let re = fft.filter(self, Eq);
        let im = fft.last_filter(self, EqQ);
        let f = mean(&frequency(&re, &im), 7);
        let delta = map(|i| (f[at(i,-6)] - f[at(i,6)] - 0.16).clamp(0.0, 1.8));
        drop(f);
        let g = mean(&mean(&delta, 9), 9);
        drop(delta);
        let a = map(|i| {
            let phase = (g[at(i,-17)] - 0.5 * g[at(i,-28)]) * 0.22;
            let (sin, cos) = if phase == 0.0 { (phase, 1.0) } else { phase.sin_cos() };
            (x[i] + 0.23 * re[at(i,-10)] - 0.26 * re[at(i,-19)]
                + 0.06 * re[at(i,10)] - 0.03 * re[at(i,-18)]
                + (cos - 1.0) * re[i] - sin * im[i]).round_ties_even()
        });
        drop((re, im, g));
        fft.forward(self, &a);
        let imp = events(&fft.fm(self), 0.65, 1.75, None);
        let edge = gate(&imp, 22, 3, 8);
        let tail = gate(&imp, 57, 45, 10);
        let band = fft.last_filter(self, Echo);
        for (i, value) in x.iter_mut().enumerate() {
            let mix = edge[i] * 0.09 - tail[i] * (1.0 - edge[i]) * 1.09;
            *value = (*value + area[i] * (a[i] - *value + mix * band[i])).round_ties_even();
        }
        x
    }

    fn compensate(&self, fft: &mut Workspace, freq: &[f32]) -> Signal {
        use Filter::*;
        let power = |v: &[f32]| {
            let mut p = mean(&map(|i| v[i] * v[i]), 39);
            p.iter_mut().for_each(|v| *v = v.max(1.0));
            p
        };
        let low = fft.filter(self, Low);
        let pl = power(&low);
        let pu = power(&fft.filter(self, Upper));
        let pn = power(&fft.filter(self, Noise));
        let reliable = mean(&map(|i| {
            unit((pu[i] - 1.6 * pn[i]) / (pu[i] + 2.0 * pn[i]))
                * unit((pl[i] - pn[i]) / (pl[i] + pn[i]))
        }), 15);
        let tilt = mean(&map(|i| unit((pl[i] - pu[i]) / (pl[i] + pu[i] + pn[i]))), 13);
        drop((pl, pu, pn));
        let event = events(freq, 0.35, 1.8, Some((0.015, 6.0)));
        let edge = gate(&event, 27, 3, 8);
        let tail = gate(&event, 49, 42, 9);
        drop(event);
        let mut base = fft.filter(self, Base);
        let ext = fft.filter(self, Ext);
        let mid = fft.filter(self, Mid);
        for (i, value) in base.iter_mut().enumerate() {
            let lower = tilt[i] * low[i];
            *value = (*value + reliable[i] * (0.27 * ext[i] - 0.16 * lower)
                + edge[i] * 0.22 * (0.45 * mid[i] + 0.92 * low[i])
                - 0.47 * tail[i] * (1.0 - edge[i]) * (lower + 0.42 * mid[i])).round_ties_even();
        }
        base
    }

    /// Execute exactly the normal block path with worker-local counters.
    pub fn process_timed(&self, input: &[f32], out: &mut [f32]) -> anyhow::Result<GhostTiming> {
        struct Reset<'a>(&'a Cell<Option<GhostTiming>>, Option<GhostTiming>);
        impl Drop for Reset<'_> {
            fn drop(&mut self) {
                self.0.set(self.1);
            }
        }
        TIMING.with(|slot| {
            let _reset = Reset(slot, slot.replace(Some(GhostTiming::default())));
            self.process(input, out)?;
            Ok(slot.get().unwrap())
        })
    }

    /// Input is normalized RF with HALO samples on each side of the output.
    /// At EOF a short final block is padded internally. No sample is inserted.
    pub fn process(&self, input: &[f32], out: &mut [f32]) -> anyhow::Result<()> {
        anyhow::ensure!(out.len() <= PAYLOAD && input.len() == out.len() + 2 * HALO,
            "invalid RF ghost removal block size");
        FFT_WORK.with(|cell| {
            let mut work = cell.borrow_mut();
            work.prepare(self);
            let (rf, original, mut protection) = measure(|t| &mut t.h, || s5::preprocess(self, input, &mut work));
            let edges = measure(|t| &mut t.t, || m1::detect(&original, &protection));
            // Gate the final correction after the models have read their
            // original, frozen evidence. Never synthesize a replacement line.
            protection.limit_uncertain_edges(&original);
            for (index, dst) in out.chunks_mut(T_PAYLOAD).enumerate() {
                let start = HALO - T_HALO + index * T_PAYLOAD;
                let len = dst.len() + 2 * T_HALO;
                let mut x = Signal::zeroed();
                x[..len].copy_from_slice(&rf[start..start+len]);
                self.finish_block(x, dst, &mut work, &edges, start)?;
                protection.restore(input, dst, start + T_HALO);
            }
            Ok(())
        })
    }

    fn finish_block(&self, x: Signal, out: &mut [f32], fft: &mut Workspace,
                    edges: &m1::Edges, start: usize) -> anyhow::Result<()> {
        use Filter::*;
        let z = measure(|t| &mut t.z, || self.condition(x, fft));
        measure(|t| &mut t.t, || {
            fft.forward(self, &z);
            let freq = fft.fm(self);
            let pulse = map_from_sync(&freq);
            let mut correction = self.compensate(fft, &freq);
            let projected = fft.last_filter(self, Project);
            // The correction is no longer needed in the time domain.
            Workspace::transform(self, &mut correction, &mut fft.bins, &mut fft.scratch);
            let mut restored = fft.last_filter(self, Inverse);
            // Retain the overlap for M1 so pulses can cross T block boundaries.
            for (i, sample) in restored.iter_mut().enumerate() {
                *sample = (z[i] + (1.0 - pulse[i]) * (*sample - projected[i])).round_ties_even();
            }
            m1::apply(self, fft, &mut restored, edges, start, out.len());
            for (j, dst) in out.iter_mut().enumerate() {
                let i = T_HALO + j;
                let value = restored[i];
                anyhow::ensure!(value.is_finite() && (-32768.0..=32767.0).contains(&value),
                    "--ghost-remove: RF overflow or non-finite sample; reduce input level");
                *dst = value / 32768.0;
            }
            Ok(())
        })
    }
}

fn map_from_sync(freq: &[f32]) -> Signal {
    let carrier = mean(freq, 140);
    // Dense binary sync mask: track distance from the last hit in the
    // window [i - 485, i + 224], including history before output zero.
    let mut age = 710;
    let mut mask = Signal::zeroed();
    for j in 0..N + 709 {
        age = if carrier[at(j, -485)] < 3.82 { 0 } else { age + 1 };
        if j >= 709 && age < 710 {
            mask[j - 709] = 1.0;
        }
    }
    mean(&mask, 90)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::VecDeque;

    // Monotone queue keeps even the 710-sample sync window linear in block size.
    fn peak(x: &[f32], width: usize) -> Vec<f32> {
        let mut q: VecDeque<(usize, f32)> = VecDeque::with_capacity(width);
        let mut out = Vec::with_capacity(N);
        for j in 0..N + width - 1 {
            let v = x[at(j, -((width / 2) as isize))];
            if q.front().is_some_and(|p| p.0 + width <= j) {
                q.pop_front();
            }
            while q.back().is_some_and(|p| p.1 <= v) {
                q.pop_back();
            }
            q.push_back((j, v));
            if j + 1 >= width {
                out.push(q[0].1);
            }
        }
        out
    }

    fn reference_gate(x: &[f32], width: usize, delay: isize, smooth: usize) -> Signal {
        let m = peak(x, width);
        mean(&map(|i| m[at(i, -delay)]), smooth)
    }

    #[test]
    fn rolling_means_keep_scalar_order() {
        let x = map(|i| {
            let sign = if i % 7 == 0 { -1.0 } else { 1.0 };
            sign * ((i * 919) % 1031) as f32 * 2.0_f32.powi((i % 53) as i32 - 24)
        });
        for width in [7, 8, 9, 10, 13, 15, 19, 20, 39, 90, 140] {
            let expected = scalar_mean(&x, width);
            let actual = mean(&x, width);
            for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "width {width}, sample {i}");
            }
        }
    }

    #[test]
    fn partial_tail_after_nonzero_block_is_clean() {
        let filter = GhostRemove::default();
        let data: Vec<_> = (0..PAYLOAD+2*HALO).map(|i| (i as f32 * 0.63).sin() * 0.13).collect();
        filter.process(&data, &mut vec![0.0; PAYLOAD]).unwrap();
        let mut tail = [1.0; 41];
        filter.process(&vec![0.0; 2 * HALO + 41], &mut tail).unwrap();
        assert_eq!(tail, [0.0; 41]);
    }

    #[test]
    fn fm_matches_scalar_across_quadrants_and_block_edges() {
        let mut r = map(|i| (i as f64 * 0.66).cos() as f32 * 4137.0);
        let mut q = map(|i| (i as f64 * 0.66).sin() as f32 * 4137.0);
        for i in (0..N).step_by(113) {
            r[i] = 0.0;
            q[i] = -0.0;
        }
        for i in (3..N).step_by(251) {
            r[i] = -r[i];
            q[i] = -q[i];
        }
        let output = frequency(&r, &q);
        for (i, value) in output.iter().enumerate() {
            assert_eq!(value.to_bits(), scalar_sample(&r, &q, i).to_bits(), "sample {i}");
        }
    }

    #[test]
    fn profiling_preserves_samples_and_resets_after_errors() {
        let filter = GhostRemove::default();
        let input: Vec<_> = (0..PAYLOAD+2*HALO).map(|i| (i as f32 * 0.67).sin() * 0.1).collect();
        let mut plain = vec![0.0; PAYLOAD];
        let mut timed = plain.clone();
        filter.process(&input, &mut plain).unwrap();
        assert!(filter.process_timed(&input[..N-1], &mut timed).is_err());
        assert!(TIMING.with(|s| s.get().is_none()));
        let t = filter.process_timed(&input, &mut timed).unwrap();
        assert!(TIMING.with(|s| s.get().is_none()));
        assert_eq!(plain, timed);
        assert!(t.fft + t.ifft + t.fm <= t.h + t.z + t.t);
    }

    #[test]
    fn reused_fft_buffers_match_fresh_transforms() {
        let filter = GhostRemove::default();
        let mut fft = Workspace::default();
        fft.prepare(&filter);
        for period in [101, 59] {
            let input = map(|i| (i % period) as f32 - 24.0);
            let mut bins = filter.forward.make_output_vec();
            filter.forward.process(&mut input.to_vec(), &mut bins).unwrap();
            use Filter::*;
            for k in [Rf, RfQ, Eq, EqQ, Echo, Base, Low, Upper, Ext, Noise, Mid, Inverse, Project] {
                fft.forward(&filter, &input);
                assert_eq!(fft.bins, bins);
                let mut product: Spectrum = bins.iter().zip(&filter.kernels[k as usize])
                    .map(|(&v, &h)| v * h).collect();
                let mut output = filter.inverse.make_output_vec();
                filter.inverse.process(&mut product, &mut output).unwrap();
                let shared = fft.filter(&filter, k);
                assert_eq!(fft.bins, bins);
                let last = fft.last_filter(&filter, k);
                for i in 0..N {
                    assert_eq!(shared[i].to_bits(), output[i].to_bits());
                    assert_eq!(last[i].to_bits(), output[i].to_bits());
                }
            }
        }
    }

    #[test]
    fn fast_windows_match_original_queue() {
        let x = map(|i| if i % 17 < 2 { (i % 7) as f32 / 7.0 } else { 0.0 });
        for radius in [14, 15] {
            let expected = peak(&x, 2 * radius + 1);
            for i in 0..N {
                assert_eq!(is_peak(&x, i, radius as isize), x[i] == expected[i]);
            }
        }
        for (w, d, n) in [(125,16,39), (22,3,8), (57,45,10), (27,3,8), (49,42,9)] {
            assert_eq!(gate(&x, w, d, n), reference_gate(&x, w, d, n));
        }
        let freq = map(|i| if i % 2300 < 200 { 3.5 } else { 4.3 });
        let carrier = mean(&freq, 140);
        let hits = map(|i| if carrier[i] < 3.82 { 1.0 } else { 0.0 });
        assert_eq!(map_from_sync(&freq), reference_gate(&hits, 710, 130, 90));
    }

    #[test]
    fn matches_rising_edge_reference() {
        // Independent SciPy H output for a 3.9 -> 5.4 -> 4.6 MHz transition.
        let mut phase = 0usize;
        let mut input = map(|i| {
            phase = (phase + match i % 400 {
                0..=159 => 39,
                160..=176 => 54,
                _ => 46,
            }) % 400;
            (6500.0 * (phase as f64 * std::f64::consts::TAU / 400.0).sin()).round() as f32
        });
        let filter = GhostRemove::default();
        let mut fft = Workspace::default();
        fft.prepare(&filter);
        filter.correct_rising_edges(&mut input, &mut fft);
        let expected: [i16; 32] = [
            5914, 3272, -583, -4233, -6319, -6049, -3543, 210,
            4953, 6455, 3929, -863, -5058, -6426, -4297, 307,
            4922, 6512, 3440, -2440, -6354, -4776, 912, 5769,
            5983, 2430, -2216, -5626, -6373, -4219, -125, 4069,
        ];
        for (i, &v) in expected.iter().enumerate() {
            let error = input[4152 + i] - f32::from(v);
            assert!(error.abs() <= 2.0, "sample {i}, error {error}");
        }
    }

    #[test]
    fn preserves_falling_edge_reference() {
        // Integer FM phase steps and deterministic dither avoid differences
        // in trigonometric functions between platforms.
        let mut phase = 0usize;
        let input = map(|i| {
            phase = (phase + match i % 400 {
                0..=159 => 11,
                160..=169 => 8,
                170..=179 => 12,
                180..=189 => 9,
                190..=199 => 11,
                _ => 10,
            }) % 100;
            let v = (6500.0 * (phase as f64 * std::f64::consts::TAU / 100.0).sin()).round();
            let dither = ((i as u64 * 214013 + 2531011) >> 12) % 259;
            (v as f32 + dither as f32 - 129.0) / 32768.0
        });
        // Samples 4160..4224 of the independent SciPy T pipeline, in s16 units.
        let expected: [i16; 64] = [
            -5993, -6605, -5870, -3506, -274, 3129, 5894, 6994,
            6443, 4010, -1279, -6007, -7783, -5412, -618, 4106,
            6694, 6070, 3131, -1001, -4032, -6110, -6255, -3623,
            590, 4583, 6642, 5757, 2919, -843, -4802, -6530,
            -5639, -2194, 2085, 5482, 6687, 5011, 1554, -2533,
            -5403, -6338, -5073, -1528, 2694, 5872, 6683, 4547,
            800, -3240, -5954, -6318, -4508, -804, 3180, 6000,
            6623, 4551, 967, -3041, -5937, -6591, -4961, -1188,
        ];
        // This fixture covers the original H/T stages independently of S5.
        let mut out = vec![0.0; T_PAYLOAD];
        let plan = GhostRemove::default();
        let mut fft = Workspace::default();
        fft.prepare(&plan);
        let mut x = map(|i| input[i] * 32768.0);
        plan.correct_rising_edges(&mut x, &mut fft);
        plan.finish_block(x, &mut out, &mut fft, &m1::Edges::default(), 0).unwrap();
        for (i, v) in expected.iter().enumerate() {
            let error = out[4160 - T_HALO + i] * 32768.0 - f32::from(*v);
            assert!(error.abs() <= 3.0, "sample {i}, error {error}");
        }
    }

    #[test]
    fn silence_and_partial_tail() {
        let mut out = [1.0; 31];
        GhostRemove::default().process(&vec![0.0; 2 * HALO + out.len()], &mut out).unwrap();
        assert_eq!(out, [0.0; 31]);
    }
}
