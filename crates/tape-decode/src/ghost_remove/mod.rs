//! Streaming version of the 40 MS/s PAL VHS Plateau RF equalizer.
//! The two phase terms are independent additive corrections to the original RF.
mod model;
use model::*;
use num_complex::Complex32 as C;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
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

fn events(f: &[f32]) -> Vec<f32> {
    let mut angle = vec![0.0; N];
    for sign in [-1.0, 1.0] {
        let slope = |i: usize| sign * (f[i+6]-f[i-6]);
        let mut peaks = Vec::new();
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
        let mut used = vec![false; N];
        for (height, i) in peaks {
            if used[i] { continue; }
            used[i-34..=i+34].fill(true);
            let x = &f[i-12..i+63];
            if sign < 0.0 {
                let w = unit((0.145-error(x, &FALL))/0.085)
                    * unit((max(&x[4..11])-4.5)*3.0)
                    * unit((mean(&f[i-42..i-15])-4.34)*6.25);
                add(&mut angle, i-12, &DARK_EDGE, w);
            } else {
                rising(&mut angle, i, x, height);
            }
        }
    }
    angle
}

fn phase(re: &[f32], im: &[f32], delta: &mut [f32], timing: &mut GhostTiming) {
    let start = Instant::now();
    let mut d = vec![0.0; N];
    for i in 1..N {
        d[i] = (im[i]*re[i-1]-re[i]*im[i-1]).atan2(re[i]*re[i-1]+im[i]*im[i-1]);
    }
    let mut u = vec![0.0; N];
    let mut f = vec![0.0; N];
    for i in 4..N-3 {
        let sum = d[i-3..=i+3].iter().sum::<f32>();
        u[i] = (sum*(6.3662/7.0)-4.45).clamp(-1.2, 1.4);
        f[i] = (sum+d[i-4])*(6.3662/8.0);
    }
    timing.fm = start.elapsed();
    let pulse = events(&f);
    d.fill(0.0);
    for k in 0..LINEAR.len() {
        let src = 106-5*k;
        for (a, &v) in d[100..N-100].iter_mut().zip(&u[src..]) {
            *a += LINEAR[k]*v + QUADRATIC[k]*(v*v);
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
fn protection(env: &[f32], reference: f32) -> Vec<f32> {
    let mut gain = vec![1.0_f32; N];
    let Some(first) = env.iter().position(|&a| a > reference*0.25) else { return gain };
    let last = env.iter().rposition(|&a| a > reference*0.25).unwrap();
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
    gain
}

impl GhostRemove {
    fn analyze(&self, x: &mut [f32], t: &mut GhostTiming, with_fir: bool)
        -> anyhow::Result<(Vec<f32>, Vec<f32>, Vec<f32>)>
    {
        let now = Instant::now();
        let mut spectrum = self.forward.make_output_vec();
        self.forward.process(x, &mut spectrum)?;
        t.fft += now.elapsed();
        let now = Instant::now();
        let mut tmp = self.inverse.make_input_vec();
        let mut apply = |kernel: &[C]| -> anyhow::Result<Vec<f32>> {
            for ((dst, &v), &k) in tmp.iter_mut().zip(&spectrum).zip(kernel) {
                *dst = v*k;
            }
            let mut out = self.inverse.make_output_vec();
            self.inverse.process(&mut tmp, &mut out)?;
            Ok(out)
        };
        let re = apply(&self.real)?;
        let im = apply(&self.imag)?;
        let delta = if with_fir { apply(&self.equalizer)? } else { Vec::new() };
        t.ifft += now.elapsed();
        Ok((re, im, delta))
    }

    pub fn process(&self, input: &[f32], out: &mut [f32]) -> anyhow::Result<()> {
        self.process_timed(input, out).map(|_| ())
    }

    pub fn process_timed(&self, input: &[f32], out: &mut [f32]) -> anyhow::Result<GhostTiming> {
        anyhow::ensure!(out.len() <= PAYLOAD && input.len() == out.len()+2*HALO);
        let mut t = GhostTiming::default();
        let start = Instant::now();
        let mut x = vec![0.0; N];
        x[..input.len()].copy_from_slice(input);
        let (re, im, mut delta) = self.analyze(&mut x, &mut t, true)?;
        t.h = start.elapsed();
        let start = Instant::now();
        phase(&re, &im, &mut delta, &mut t);
        t.z = start.elapsed();
        let start = Instant::now();
        for i in 0..N { x[i] = input.get(i).copied().unwrap_or_default()+delta[i]; }
        let (a,b,_) = self.analyze(&mut x, &mut t, false)?;
        let envelope = |r: &[f32], q: &[f32]| -> Vec<f32> {
            r.iter().zip(q).map(|(&v,&w)| (v*v+w*w).sqrt()).collect()
        };
        let original = envelope(&re,&im);
        let filtered = envelope(&a,&b);
        let mut levels = [0.0; PAYLOAD/STEP+1];
        for (j, level) in levels.iter_mut().enumerate() {
            let center = HALO+j*STEP;
            let range = center-STEP..center+STEP;
            let den = mean(&filtered[range.clone()]);
            if den > 1e-10 {
                *level = (mean(&original[range])/den).clamp(0.75,1.25)-1.0;
            }
        }
        let gain = protection(&original, mean(&original[HALO..HALO+out.len().max(1)]));
        for (j, dst) in out.iter_mut().enumerate() {
            let i = HALO+j;
            let k = j/STEP;
            let level = levels[k]+(levels[k+1]-levels[k])*((j%STEP) as f32/STEP as f32);
            let value = input[i]+gain[i]*(delta[i]+level*a[i]);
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
    fn dropout_bypass_has_smooth_shoulders() {
        let mut env = vec![1.0; N];
        let i = N/2;
        env[i..i+80].fill(0.0);
        let gain = protection(&env,1.0);
        assert!(gain[i-10240..i+80+10240].iter().all(|&x| x == 0.0));
        assert_eq!(gain[i-12800],0.5);
        assert_eq!(gain[i+79+12800],0.5);
        assert_eq!(gain[i-15360],1.0);
    }
}
