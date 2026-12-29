//! Streaming version of the 40 MS/s PAL VHS Plateau RF equalizer.
//! The two phase terms are independent additive corrections to the original RF.
mod model;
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
    forward: Arc<dyn RealToComplex<f32>>,
    inverse: Arc<dyn ComplexToReal<f32>>,
    real: Vec<C>,
    imag: Vec<C>,
    equalizer: Vec<C>,
}

impl Default for GhostRemove {
    fn default() -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let forward = planner.plan_fft_forward(N);
        let inverse = planner.plan_fft_inverse(N);
        let response = |taps: &[f32]| {
            let mut x = vec![0.0; N];
            for (i, &v) in taps.iter().enumerate() {
                x[(N + i - taps.len() / 2) % N] = v / N as f32;
            }
            let mut spectrum = forward.make_output_vec();
            forward.process(&mut x, &mut spectrum).unwrap();
            spectrum
        };
        Self {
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
    spectrum: Vec<C>,
    product: Vec<C>,
    scratch: Vec<C>,
}

struct PhaseBuffers {
    d: Vec<f32>,
    u: Vec<f32>,
    f: Vec<f32>,
    pulse: Vec<f32>,
    peaks: Vec<(f32, usize)>,
    used: Vec<bool>,
}

impl Workspace {
    fn new(filter: &GhostRemove) -> Self {
        let signal = || vec![0.0; N];
        let size = filter.forward.get_scratch_len().max(filter.inverse.get_scratch_len());
        Self {
            input: signal(), re: signal(), im: signal(), delta: signal(),
            original: signal(),
            phase: PhaseBuffers {
                d: signal(), u: signal(), f: signal(), pulse: signal(),
                peaks: Vec::new(), used: vec![false; N],
            },
            spectrum: filter.forward.make_output_vec(),
            product: filter.inverse.make_input_vec(),
            scratch: vec![C::default(); size],
        }
    }
}

thread_local! {
    static WORK: RefCell<Option<Workspace>> = const { RefCell::new(None) };
}

fn events(f: &[f32], angle: &mut [f32], peaks: &mut Vec<(f32, usize)>, used: &mut [bool]) {
    angle.fill(0.0);
    for sign in [-1.0, 1.0] {
        let slope = |i: usize| sign * (f[i+6]-f[i-6]);
        peaks.clear();
        let mut i = 151;
        while i < N-210 {
            let h = slope(i);
            if h >= 0.78 && h > slope(i-1) {
                let left = i;
                while i < N-210 && slope(i+1) == h { i += 1; }
                if h > slope(i+1) { peaks.push((h, (left+i)/2)); }
            }
            i += 1;
        }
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

fn phase(re: &[f32], im: &[f32], delta: &mut [f32], timing: &mut GhostTiming, buf: &mut PhaseBuffers) {
    let start = Instant::now();
    let PhaseBuffers { d, u, f, pulse, peaks, used } = buf;
    d[0] = 0.0;
    for i in 1..N {
        d[i] = (im[i]*re[i-1]-re[i]*im[i-1]).atan2(re[i]*re[i-1]+im[i]*im[i-1]);
    }
    for i in 4..N-3 {
        let sum = d[i-3..=i+3].iter().sum::<f32>();
        u[i] = (sum*(6.3662/7.0)-4.45).clamp(-1.2, 1.4);
        f[i] = (sum+d[i-4])*(6.3662/8.0);
    }
    timing.fm = start.elapsed();
    events(f, pulse, peaks, used);
    // Keep the delayed samples and accumulator in L1 across all 13 taps.
    // The accumulation order for each sample is identical to the reference.
    const TILE: usize = 2048;
    for (block, tile) in d[100..N-100].chunks_mut(TILE).enumerate() {
        tile.fill(0.0);
        for k in 0..LINEAR.len() {
            let src = block*TILE + 106-5*k;
            let source = &u[src..src+tile.len()];
            for (a, &v) in tile.iter_mut().zip(source) {
                *a += LINEAR[k]*v + QUADRATIC[k]*(v*v);
            }
        }
    }
    for i in 100..N-100 {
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

impl GhostRemove {
    fn analyze(&self, work: &mut Workspace, t: &mut GhostTiming, with_fir: bool)
        -> anyhow::Result<()>
    {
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
        phase(&work.re, &work.im, &mut work.delta, &mut t, &mut work.phase);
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
