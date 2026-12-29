//! Streaming version of the 40 MS/s PAL VHS Plateau RF equalizer.
//! The two phase terms are independent additive corrections to the original RF.
mod model;
mod batch;
pub use batch::GhostBatch;
#[cfg(target_arch = "x86_64")]
mod avx2;

// 22 valid intervals cover every level window plus over 3900 samples of
// context per side. The largest filter has 192 samples of support per side.
const SMALL: usize = 8192;
const BORDER: usize = 192;
const VALID: usize = SMALL - 2*BORDER;
const MARGIN: usize = (N - 22*VALID)/2;
use model::*;
use num_complex::Complex32 as C;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::cell::RefCell;
use std::sync::Arc;
use std::time::{Duration, Instant};

const STEP: usize = 32768;
pub const HALO: usize = STEP + STEP / 2;
pub const PAYLOAD: usize = 3 * STEP;
const N: usize = PAYLOAD + 2 * HALO;

#[derive(Default, Debug, Clone, Copy)]
pub struct GhostTiming {
    pub h: Duration,
    pub z: Duration,
    pub t: Duration,
    pub fft: Duration,
    pub ifft: Duration,
    pub fm: Duration,
}

pub struct GhostRemove {
    #[cfg(target_arch = "x86_64")]
    packed: Option<avx2::PackedFft>,
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    real: Vec<C>,
    imag: Vec<C>,
    equalizer: Vec<C>,
}

impl Default for GhostRemove {
    fn default() -> Self {
        Self::plan(Self::fast_enabled(std::env::var("TAPE_DECODE_GHOST_FAST").ok().as_deref()))
    }
}

impl GhostRemove {
    fn fast_enabled(setting: Option<&str>) -> bool {
        setting != Some("0")
    }

    fn plan(fast: bool) -> Self {
        let size = if fast { SMALL } else { N };
        let mut planner = RealFftPlanner::<f32>::new();
        let forward = planner.plan_fft_forward(size);
        let inverse = planner.plan_fft_inverse(size);
        let response = |taps: &[f32]| {
            let mut x = vec![0.0; size];
            for (i, &v) in taps.iter().enumerate() {
                x[(size + i - taps.len() / 2) % size] = v / size as f32;
            }
            let mut spectrum = forward.make_output_vec();
            forward.process(&mut x, &mut spectrum).unwrap();
            spectrum
        };
        Self {
            #[cfg(target_arch = "x86_64")]
            packed: if fast && is_x86_feature_detected!("avx2") {
                avx2::PackedFft::checked(&*forward,&*inverse)
            } else { None },
            real: response(&REAL),
            imag: response(&IMAG),
            equalizer: response(&FIR),
            forward,
            inverse,
        }
    }
}

fn unit(v: f32) -> f32 { v.clamp(0.0, 1.0) }
fn ramp(v: f32) -> f32 {
    let t = unit(v);
    t * t * (3.0 - 2.0 * t)
}
fn mean(x: &[f32]) -> f32 { x.iter().sum::<f32>() / x.len() as f32 }
fn max(x: &[f32]) -> f32 { x.iter().copied().fold(f32::NEG_INFINITY, f32::max) }

fn error(x: &[f32], template: &[f32]) -> f32 {
    x.iter().zip(template).map(|(&v, &t)| ((v-t)*(v-t)).min(0.55)).sum::<f32>() / x.len() as f32
}

fn add(angle: &mut [f32], start: usize, profile: &[f32], weight: f32) {
    if weight > 0.01 {
        for (v, &p) in angle[start..].iter_mut().zip(profile) {
            *v += weight * p;
        }
    }
}

fn rising(angle: &mut [f32], i: usize, x: &[f32], height: f32) {
    let w = unit((0.235-error(x, &RISE))/0.16)
        * unit((max(&x[31..42])-4.17)*2.5)
        * unit((4.48-mean(&x[24..30]))*2.0)
        * unit((mean(&x[29..39])-3.96)*4.0)
        * unit((mean(&x[52..72])-4.10)*8.0);
    add(angle, i-12, &LIGHT_EDGE, w);
    let prior = unit((4.55-mean(&x[..11]))*3.5);
    let long = unit((0.156-error(&x[..50], &BRIGHT))/0.105)
        * unit((mean(&x[29..39])-4.65)*2.8) * prior;
    let short = unit((0.15-error(&x[..29], &BRIGHT))/0.105)
        * unit((mean(&x[28..34])-4.60)*3.2) * prior;
    add(angle, i-12, &LONG, long);
    add(angle, i-12, &SHORT, short-long);
    if height >= 1.05 {
        let level = max(&x[29..38]);
        let dip = mean(&x[23..29]);
        let tail = x[39..70].iter().copied().fold(f32::INFINITY, f32::min);
        let weight = ramp((max(&x[15..21])-5.3)/0.55)
            * ramp((level-4.77)/0.43) * ramp((4.59-mean(&x[..10]))/0.33)
            * ramp((level-dip-0.15)/0.47) * ramp((4.69-tail)/0.49)
            * ramp((dip-3.75)/0.48);
        add(angle, i-10, &PLATEAU, weight);
    }
}

// All signal buffers are overwritten before use. Retain one workspace per
// CPU worker so processing a long capture does not allocate per transform.
struct Workspace {
    input: Vec<f32>,
    re: Vec<f32>,
    im: Vec<f32>,
    delta: Vec<f32>,
    original: Vec<f32>,
    phase: PhaseBuffers,
    tile: Vec<f32>,
    spectrum: Vec<C>,
    product: Vec<C>,
    scratch: Vec<C>,
}

struct PhaseBuffers {
    d: Vec<f32>,
    u: Vec<f32>,
    f: Vec<f32>,
    pulse: Vec<f32>,
    peaks: [Vec<(f32, usize)>; 2],
    used: Vec<bool>,
}

impl Workspace {
    fn new(filter: &GhostRemove) -> Self {
        Self::sized(filter, N)
    }

    fn sized(filter: &GhostRemove, len: usize) -> Self {
        let signal = || vec![0.0; len];
        let size = filter.forward.get_scratch_len().max(filter.inverse.get_scratch_len());
        Self {
            input: signal(), re: signal(), im: signal(), delta: signal(),
            original: signal(),
            phase: PhaseBuffers {
                d: signal(), u: signal(), f: signal(), pulse: signal(),
                peaks: [Vec::new(), Vec::new()], used: vec![false; len],
            },
            tile: vec![0.0; SMALL],
            spectrum: filter.forward.make_output_vec(),
            product: filter.inverse.make_input_vec(),
            scratch: vec![C::default(); size],
        }
    }
}

thread_local! {
    static WORK: RefCell<Option<Workspace>> = const { RefCell::new(None) };
}

fn events(f: &[f32], angle: &mut [f32], bins: &mut [Vec<(f32,usize)>; 2], used: &mut [bool]) {
    angle.fill(0.0);
    for peaks in bins.iter_mut() { peaks.clear(); }
    let mut i = 151;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: CPU feature checked here, slice bounds checked in collect.
        i = unsafe { avx2::collect(f,bins) };
    }
    while i < f.len()-210 {
        let v = f[i+6]-f[i-6];
        let sign = v.signum();
        if v.abs() >= 0.78 && v.abs() > sign*(f[i+5]-f[i-7]) {
            record_peak(f,sign,i,v.abs(),&mut bins[(v > 0.0) as usize]);
        }
        i += 1;
    }
    // Preserve V5.1's falling-then-rising order for overlapping pulses.
    for (sign,peaks) in [-1.0,1.0].into_iter().zip(bins.iter_mut()) {
        if peaks.is_empty() { continue; }
        // Stronger peaks take priority within 35 samples for each polarity.
        peaks.sort_unstable_by(|a,b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
        used.fill(false);
        for &(height, i) in peaks.iter() {
            if used[i] { continue; }
            used[i-34..=i+34].fill(true);
            let x = &f[i-12..i+63];
            if sign < 0.0 {
                let w = unit((0.145-error(x, &FALL))/0.085)
                    * unit((max(&x[4..11])-4.5)*3.0)
                    * unit((mean(&f[i-42..i-15])-4.34)*6.25);
                add(angle, i-12, &DARK_EDGE, w);
            } else {
                rising(angle, i, x, height);
            }
        }
    }
}

fn record_peak(f: &[f32], sign: f32, i: usize, h: f32, peaks: &mut Vec<(f32, usize)>) {
    let slope = |j: usize| sign * (f[j+6]-f[j-6]);
    let mut right = i;
    while right < f.len()-210 && slope(right+1) == h { right += 1; }
    if h > slope(right+1) { peaks.push((h, (i+right)/2)); }
}

fn accumulate_scalar(d: &mut [f32], u: &[f32], pad: usize, end: usize) {
    // Keep the delayed samples and accumulator in L1 across all 13 taps.
    // The accumulation order for each sample is identical to the reference.
    const TILE: usize = 2048;
    for (block, tile) in d[pad+100..end-100].chunks_mut(TILE).enumerate() {
        tile.fill(0.0);
        for k in 0..LINEAR.len() {
            let src = pad + block*TILE + 106-5*k;
            let source = &u[src..src+tile.len()];
            for (a, &v) in tile.iter_mut().zip(source) {
                *a += LINEAR[k]*v + QUADRATIC[k]*(v*v);
            }
        }
    }
}

fn scalar_sample(re: &[f32], im: &[f32], i: usize) -> f32 {
    (im[i]*re[i-1]-re[i]*im[i-1]).atan2(re[i]*re[i-1]+im[i]*im[i-1])
}

fn phase(re: &[f32], im: &[f32], delta: &mut [f32], timing: &mut GhostTiming,
         buf: &mut PhaseBuffers, fast: bool) {
    phase_blocks::<1024>(re, im, delta, timing, buf, fast);
}

fn phase_blocks<const BLOCK: usize>(re: &[f32], im: &[f32], delta: &mut [f32],
    timing: &mut GhostTiming, buf: &mut PhaseBuffers, fast: bool) {
    let start = Instant::now();
    let PhaseBuffers { d, u, f, pulse, peaks, used } = buf;
    let pad = if re.len() != N { BORDER } else if fast { MARGIN } else { 0 };
    let end = re.len()-pad;
    d[pad] = 0.0;
    let mut from = pad+1;
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
            && (fast || avx2::compatible()) {
            // SAFETY: both features are checked. Buffer lengths are checked by frequency.
            unsafe { avx2::frequency(re, im, d, pad) };
            from = end;
        }
    }
    for i in from..end { d[i] = scalar_sample(re, im, i); }
    // Compute eight adjacent windows together, preserving the original
    // left-to-right f32 additions within each lane.
    let mut i = pad+4;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked here, slice lengths checked by windows.
        i = unsafe { avx2::windows(d, u, f, pad) };
    }
    for j in i..end-3 {
        let sum = d[j-3..=j+3].iter().sum::<f32>();
        u[j] = (sum*(6.3662/7.0)-4.45).clamp(-1.2, 1.4);
        f[j] = (sum+d[j-4])*(6.3662/8.0);
    }
    timing.fm = start.elapsed();
    events(f, pulse, peaks, used);
    let mut first = pad+100;
    #[cfg(target_arch = "x86_64")]
    if fast && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // Consume each block of tap sums while it is still in L1. A multiple
        // of 32 keeps both SIMD groupings and both scalar tails unchanged.
        while first < end-100 {
            let stop = (first+BLOCK).min(end-100);
            // SAFETY: CPU features checked here, bounds checked by both helpers.
            let tail = unsafe { avx2::accumulate(u, d, first, stop) };
            for i in tail..stop {
                d[i] = 0.0;
                for k in 0..LINEAR.len() {
                    let v = u[i+6-5*k];
                    d[i] += LINEAR[k]*v + QUADRATIC[k]*(v*v);
                }
            }
            // SAFETY: as above. Only the last block can have a scalar tail.
            first = unsafe { avx2::rotate(re, im, delta, d, pulse, first, stop) };
            if first < stop { break; }
        }
    } else {
        accumulate_scalar(d, u, pad, end);
    }
    #[cfg(not(target_arch = "x86_64"))]
    accumulate_scalar(d, u, pad, end);
    for i in first..end-100 {
        let rotate = |a: f32| {
            let (s,c) = a.sin_cos();
            re[i]*(c-1.0)-im[i]*s
        };
        delta[i] += rotate(d[i]);
        if pulse[i] != 0.0 { delta[i] += rotate(pulse[i]); }
    }
}

// Use the original RF envelope for a streaming substitute for the offline
// dropout list. A sustained carrier collapse bypasses four lines on each
// side, fading back over two lines. Ignore zero padding outside the file.
fn protection(env: &[f32], reference: f32, gain: &mut [f32]) -> bool {
    // Every run of 24 low samples contains a multiple of 24. Skip the
    // bidirectional fade only if the exact detector cannot trigger.
    let threshold = reference*0.30;
    let mut end = 0;
    for i in (0..env.len()).step_by(24) {
        if env[i] < threshold {
            let mut j = i;
            while j > end && env[j-1] < threshold { j -= 1; }
            let mut k = i+1;
            while k < env.len() && k-j < 24 && env[k] < threshold { k += 1; }
            if k-j >= 24 { return fill_gain(env, reference, gain); }
        }
        end = i+1;
    }
    false
}

fn fill_gain(env: &[f32], reference: f32, gain: &mut [f32]) -> bool {
    let Some(first) = env.iter().position(|&a| a > reference*0.25) else { return false };
    let last = env.iter().rposition(|&a| a > reference*0.25).unwrap();
    gain.fill(1.0);
    let mut distance = 15360usize;
    let mut low = 0;
    for i in first..=last {
        low = if env[i] < reference*0.30 { low+1 } else { 0 };
        if low >= 24 { distance = 0; }
        if distance < 15360 {
            gain[i] = ramp((distance as f32-10240.0)/5120.0);
            distance += 1;
        }
    }
    distance = 15360;
    low = 0;
    for i in (first..=last).rev() {
        low = if env[i] < reference*0.30 { low+1 } else { 0 };
        if low >= 24 { distance = 0; }
        if distance < 15360 {
            gain[i] = gain[i].min(ramp((distance as f32-10240.0)/5120.0));
            distance += 1;
        }
    }
    true
}

// The right overlap is overwritten by the next valid region. Preserve
// both exterior margins, including the zero padding used by the FIR pass.
fn store_tile(dst: &mut [f32], saved: &mut [f32], last: bool,
              inverse: impl FnOnce(&mut [f32]) -> anyhow::Result<()>) -> anyhow::Result<()> {
    let edge = SMALL-BORDER;
    saved[..BORDER].copy_from_slice(&dst[..BORDER]);
    if last { saved[BORDER..2*BORDER].copy_from_slice(&dst[edge..]); }
    let result = inverse(dst);
    dst[..BORDER].copy_from_slice(&saved[..BORDER]);
    if last { dst[edge..].copy_from_slice(&saved[BORDER..2*BORDER]); }
    result
}

impl GhostRemove {
    // Overlap-save on the interior only. Both passes use the same timeline
    // as the full FFT. Never feed an inverse transform back into the input.
    fn tiled(&self, work: &mut Workspace, t: &mut GhostTiming, with_fir: bool)
        -> anyhow::Result<()>
    {
        self.tiles(work,t,with_fir,None,None)
    }

    // The batch reader can provide contiguous input directly. During the
    // envelope pass consume the valid inverse samples while still in cache.
    fn tiles(&self, work: &mut Workspace, t: &mut GhostTiming, with_fir: bool,
             source: Option<&[f32]>, mut output: Option<(usize,&mut [f32],&mut [f32])>)
        -> anyhow::Result<()>
    {
        let Workspace { input, re, im, delta, spectrum, product, scratch, tile, .. } = work;
        let pad = if input.len() == N { MARGIN } else { BORDER };
        for lo in (pad..input.len()-pad).step_by(VALID) {
            let now = Instant::now();
            let span = lo-BORDER..lo+VALID+BORDER;
            let x = &source.unwrap_or(input)[span.clone()];
            if output.is_some() {
                for ((dst,&v),&d) in tile.iter_mut().zip(x).zip(&delta[span]) {
                    *dst = v+d;
                }
            } else {
                tile.copy_from_slice(x);
            }
            #[cfg(target_arch = "x86_64")]
            if let Some(plan) = &self.packed {
                // SAFETY: only the checked AVX2 plan is installed.
                unsafe { plan.forward(tile,spectrum,scratch) };
            } else {
                self.forward.process_with_scratch(tile,spectrum,scratch)?;
            }
            #[cfg(not(target_arch = "x86_64"))]
            self.forward.process_with_scratch(tile,spectrum,scratch)?;
            t.fft += now.elapsed();
            let now = Instant::now();
            let mut inverse = |kernel: &[C], tile: &mut [f32]| -> anyhow::Result<()> {
                #[cfg(target_arch = "x86_64")]
                if let Some(plan) = &self.packed {
                    // SAFETY: this plan is only created on AVX2 hosts.
                    unsafe { plan.apply(spectrum,kernel,product,tile,scratch) };
                    return Ok(());
                }
                for ((dst, &v), &k) in product.iter_mut().zip(spectrum.iter()).zip(kernel) {
                    *dst = v*k;
                }
                self.inverse.process_with_scratch(product, tile, scratch)?;
                Ok(())
            };
            if let Some((offset, carrier, filtered)) = output.as_mut() {
                let left = lo.max(*offset);
                let right = (lo+VALID).min(*offset+carrier.len());
                if left >= right { continue; }
                let dest = left-*offset..right-*offset;
                let src = BORDER+left-lo..BORDER+right-lo;
                let r = &mut carrier[dest.clone()];
                inverse(&self.real, tile)?;
                r.copy_from_slice(&tile[src.clone()]);
                inverse(&self.imag, tile)?;
                for ((dst,&v),&q) in filtered[dest].iter_mut().zip(r.iter()).zip(&tile[src]) {
                    *dst = (v*v+q*q).sqrt();
                }
            } else {
                // Write the inverse directly to its final position. Only
                // the overlap at the left and the final right edge survive.
                let last = lo+VALID == input.len()-pad;
                let mut store = |kernel: &[C], dst: &mut [f32]| {
                    store_tile(&mut dst[lo-BORDER..lo+VALID+BORDER],tile,last,
                               |out| inverse(kernel,out))
                };
                store(&self.real,re)?;
                store(&self.imag,im)?;
                if with_fir { store(&self.equalizer,delta)?; }
            }
            t.ifft += now.elapsed();
        }
        Ok(())
    }

    fn analyze(&self, work: &mut Workspace, t: &mut GhostTiming, with_fir: bool)
        -> anyhow::Result<()>
    {
        if self.real.len() == SMALL/2+1 {
            return self.tiled(work, t, with_fir);
        }
        let Workspace { input, re, im, delta, spectrum, product, scratch, .. } = work;
        let now = Instant::now();
        self.forward.process_with_scratch(input, spectrum, scratch)?;
        t.fft += now.elapsed();
        let now = Instant::now();
        let mut apply = |kernel: &[C], out: &mut [f32]| -> anyhow::Result<()> {
            for ((dst, &v), &k) in product.iter_mut().zip(spectrum.iter()).zip(kernel) {
                *dst = v*k;
            }
            self.inverse.process_with_scratch(product, out, scratch)?;
            Ok(())
        };
        apply(&self.real, re)?;
        apply(&self.imag, im)?;
        if with_fir { apply(&self.equalizer, delta)?; }
        t.ifft += now.elapsed();
        Ok(())
    }

    pub fn process(&self, input: &[f32], out: &mut [f32]) -> anyhow::Result<()> {
        self.process_timed(input, out).map(|_| ())
    }

    pub fn process_timed(&self, input: &[f32], out: &mut [f32]) -> anyhow::Result<GhostTiming> {
        anyhow::ensure!(out.len() <= PAYLOAD && input.len() == out.len()+2*HALO);
        WORK.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot.as_ref().is_some_and(|w| w.spectrum.len() != self.real.len()) {
                *slot = None;
            }
            let work = slot.get_or_insert_with(|| Workspace::new(self));
            self.run(input, out, work)
        })
    }

    fn run(&self, input: &[f32], out: &mut [f32], work: &mut Workspace) -> anyhow::Result<GhostTiming> {
        let mut t = GhostTiming::default();
        let start = Instant::now();
        work.input[..input.len()].copy_from_slice(input);
        work.input[input.len()..].fill(0.0);
        self.analyze(work, &mut t, true)?;
        t.h = start.elapsed();
        let start = Instant::now();
        phase(&work.re, &work.im, &mut work.delta, &mut t, &mut work.phase, self.real.len() == SMALL/2+1);
        t.z = start.elapsed();
        let start = Instant::now();
        for i in 0..N {
            let (r,q) = (work.re[i],work.im[i]);
            work.original[i] = (r*r+q*q).sqrt();
        }
        for ((x, &v), &d) in work.input.iter_mut().zip(input).zip(&work.delta) {
            *x = v+d;
        }
        work.input[input.len()..].copy_from_slice(&work.delta[input.len()..]);
        self.analyze(work, &mut t, false)?;
        let Workspace { re: a, im: filtered, delta, original, input: gain, .. } = work;
        // The second quadrature buffer is dead after forming the envelope.
        for (&r, q) in a.iter().zip(filtered.iter_mut()) {
            let v = *q;
            *q = (r*r + v*v).sqrt();
        }
        let mut levels = [0.0; PAYLOAD/STEP+1];
        for (j, level) in levels.iter_mut().enumerate() {
            let center = HALO+j*STEP;
            let range = center-STEP..center+STEP;
            let den = mean(&filtered[range.clone()]);
            if den > 1e-10 {
                *level = (mean(&original[range])/den).clamp(0.75,1.25)-1.0;
            }
        }
        let guarded = protection(original, mean(&original[HALO..HALO+out.len().max(1)]), gain);
        for (j, dst) in out.iter_mut().enumerate() {
            let i = HALO+j;
            let k = j/STEP;
            let level = levels[k]+(levels[k+1]-levels[k])*((j%STEP) as f32/STEP as f32);
            let weight = if guarded { gain[i] } else { 1.0 };
            let value = input[i]+weight*(delta[i]+level*a[i]);
            anyhow::ensure!(value.is_finite(), "Non-finite RF sample");
            *dst = (value*32768.0).round_ties_even().clamp(-32768.0,32767.0)/32768.0;
        }
        t.t = start.elapsed();
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocked_phase_matches_single_pass_before_quantization() {
        let filter = GhostRemove::plan(true);
        let mut seed = 391_u32;
        for len in [7*VALID+2*BORDER,N] {
            let mut w = Workspace::sized(&filter,len);
            for v in &mut w.input {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = (seed as i32 as f32) / 2147483648.0;
            }
            w.input[15800..17500].fill(0.0);
            let mut t = GhostTiming::default();
            filter.tiled(&mut w,&mut t,true).unwrap();
            let mut reference = w.delta.clone();
            phase_blocks::<N>(&w.re,&w.im,&mut reference,&mut t,&mut w.phase,true);
            phase(&w.re,&w.im,&mut w.delta,&mut t,&mut w.phase,true);
            assert!(reference.iter().zip(w.delta).all(|(a,b)| a.to_bits()==b.to_bits()));
        }
    }

    #[test]
    fn direct_tiles_match_copy_including_outer_margins() {
        for (len,pad) in [(7*VALID+2*BORDER,BORDER),(N,MARGIN)] {
            let mut reference = vec![-0.0f32;len];
            let mut actual = reference.clone();
            let mut saved = vec![0.0;SMALL];
            for lo in (pad..len-pad).step_by(VALID) {
                let tile: Vec<_> = (0..SMALL).map(|i| (lo*11+i) as f32).collect();
                reference[lo..lo+VALID].copy_from_slice(&tile[BORDER..SMALL-BORDER]);
                store_tile(&mut actual[lo-BORDER..lo+VALID+BORDER], &mut saved,
                    lo+VALID == len-pad, |out| { out.copy_from_slice(&tile); Ok(()) }).unwrap();
            }
            assert!(reference.iter().zip(actual).all(|(a,b)| a.to_bits()==b.to_bits()));
        }
    }

    #[test]
    fn fast_is_default_with_full_transform_override() {
        assert!(GhostRemove::fast_enabled(None));
        assert!(GhostRemove::fast_enabled(Some("1")));
        assert!(!GhostRemove::fast_enabled(Some("0")));
    }

    #[test]
    fn short_bright_run_matches_python() {
        let base = [0,5706,9233,9233,5706,0,-5706,-9233,-9233,-5706];
        let bright = [0,7000,9900,7000,0,-7000,-9900,-7000];
        let mut input: Vec<f32> = (0..N).map(|i| base[i%10] as f32/32768.0).collect();
        for j in 0..40 { input[N/2+j] = bright[j%8] as f32/32768.0; }
        let mut out = vec![0.0; PAYLOAD];
        GhostRemove::default().process(&input, &mut out).unwrap();
        // Every third signed sample from the offline Plateau reference.
        let expected = [-335,6058,-9871,6577,3207,-8453,9618,-6129,-1896,8301,-10433,
            6260,1522,-8565,-3185,-5618,8675,545,-11198,6839,5353,-9357,-559,8746,-5431,-5184,8629];
        for (i,v) in expected.into_iter().enumerate() {
            let actual = out[PAYLOAD/2+3*i]*32768.0;
            assert!((actual-v as f32).abs() <= 4.0, "{i}: {actual} vs {v}");
        }
    }

    #[test]
    fn fast_guard_covers_every_alignment() {
        let mut env = vec![1.0; 128];
        let mut gain = vec![0.0; 128];
        for i in 24..48 {
            env.fill(1.0);
            env[i..i+23].fill(0.0);
            assert!(!protection(&env, 1.0, &mut gain));
            env[i+23] = 0.0;
            assert!(protection(&env, 1.0, &mut gain));
        }
    }

    #[test]
    fn reused_buffers_do_not_leak_into_partial_blocks() {
        let filter = GhostRemove::default();
        let mut out = vec![0.0; PAYLOAD];
        filter.process(&vec![0.25; N], &mut out).unwrap();
        filter.process(&vec![0.0; 2*HALO+17], &mut out[..17]).unwrap();
        assert_eq!(&out[..17], &[0.0; 17]);
    }

    #[test]
    fn tiled_fft_tracks_full_at_seams_and_after_mode_switch() {
        let mut state = 123_u32;
        let input: Vec<f32> = (0..N).map(|i| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            0.25 * (i as f64 * 0.69).sin() as f32 + 0.002*(state as i32 as f32 / i32::MAX as f32)
        }).collect();
        let full = GhostRemove::plan(false);
        let fast = GhostRemove::plan(true);
        let mut reference = vec![0.0; PAYLOAD];
        let mut result = reference.clone();
        full.process(&input, &mut reference).unwrap();
        fast.process(&input, &mut result).unwrap();
        for (i, (&a,&b)) in reference.iter().zip(&result).enumerate() {
            assert!((a-b).abs() <= 2.0/32768.0, "sample {i}: {a} vs {b}");
        }
        full.process(&input, &mut result).unwrap();
        assert_eq!(reference, result);
    }

    #[test]
    fn dropout_bypass_has_smooth_shoulders() {
        let mut env = vec![1.0; N];
        let i = N/2;
        env[i..i+80].fill(0.0);
        let mut gain = vec![0.0; N];
        assert!(protection(&env,1.0,&mut gain));
        assert!(gain[i-10240..i+80+10240].iter().all(|&x| x == 0.0));
        assert_eq!(gain[i-12800],0.5);
        assert_eq!(gain[i+79+12800],0.5);
        assert_eq!(gain[i-15360],1.0);
    }
}


