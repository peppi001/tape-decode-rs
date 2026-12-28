//! S5 RF phase correction for PAL VHS at 40 MS/s.
//! Keep H, the wide-edge model and the narrow-edge model separate: each
//! predictor reads a frozen phase trace from the preceding stage.
use super::s5_model::{EDGE, NARROW, W1};
use super::{unit, GhostRemove, Signal, Workspace, N};
use std::sync::OnceLock;

const LINE: usize = 2560;
const PAD: usize = 256;
const INNER: usize = N - 2 * PAD;
const FEATURES: usize = 58;
type Coeff = [f32; 14];

pub(super) struct Model {
    pub(super) mu: [f32; FEATURES],
    pub(super) sd: [f32; FEATURES],
    pub(super) model: [Coeff; FEATURES + 1],
}

struct Trace {
    re: Vec<f32>,
    im: Vec<f32>,
    f: Vec<f32>,
}

struct Event {
    i: usize,
    weight: f32,
    confidence: f32,
}

struct Correction {
    i: usize,
    c: Coeff,
    strong: bool,
}

pub(super) fn avg(x: &[f32], i: usize, n: usize) -> f32 {
    let a = i - n / 2;
    (x[a..a+n].iter().map(|&v| v as f64).sum::<f64>() / n as f64) as f32
}

// Max-pool sparse event weights along each line, then average the other
// lines. Never wrap from one end of the processing batch to the other.
pub(super) fn support(src: &[f32], i: usize, radius: usize, lines: usize) -> f32 {
    let mut total = 0.0;
    for j in 1..=lines {
        for center in [i.checked_sub(j * LINE), Some(i + j * LINE)].into_iter().flatten() {
            if center >= radius && center + radius < src.len() {
                total += src[center-radius..=center+radius].iter().copied().fold(0.0, f32::max);
            }
        }
    }
    total / (2 * lines) as f32
}

fn pulses() -> &'static [[f32; 217]; 4] {
    static TABLE: OnceLock<[[f32; 217]; 4]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|k| std::array::from_fn(|j| {
        let v: f32 = W1[k].iter().enumerate().map(|(p, &c)| {
            let z = (j as f32 - 102.0 - 6.0 * p as f32) / 4.4;
            c * (-0.5 * z * z).exp()
        }).sum();
        if v.abs() > 1e-6 { v } else { 0.0 }
    })))
}

fn add_base(phase: &mut [f32], i: usize, k: usize, weight: f32) {
    if weight > 0.0 {
        for (v, &tap) in phase[i-108..=i+108].iter_mut().zip(&pulses()[k]) {
            *v += weight * tap;
        }
    }
}

fn basis() -> &'static [Coeff; 106] {
    static TABLE: OnceLock<[Coeff; 106]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|j| std::array::from_fn(|p| {
        let z = (j as f32 - 19.0 - 5.0 * p as f32) / 3.9;
        (-0.5 * z * z).exp()
    })))
}

fn dot(x: &Coeff, y: &Coeff) -> f32 {
    x.iter().zip(y).map(|(a,b)| a*b).sum()
}

fn scatter(phase: &mut [f32], i: usize, c: &Coeff, scale: f32) {
    for (v, taps) in phase[i-43..=i+62].iter_mut().zip(basis()) {
        *v += scale * dot(c, taps);
    }
}

impl Model {
    fn predict(&self, trace: &Trace, phase: &[f32], event: Event, limit: f32) -> Correction {
        let Event { i, weight, confidence } = event;
        let mut x = [0.0; FEATURES];
        for (p, value) in x[..30].iter_mut().enumerate() {
            *value = trace.f[i - 14 + p * 2];
        }
        for (p, value) in x[30..46].iter_mut().enumerate() {
            let j = i - 10 + p * 3;
            *value = trace.re[j].hypot(trace.im[j]);
        }
        let norm = x[30..46].iter().sum::<f32>() / 16.0 + 0.01;
        for value in &mut x[30..46] { *value /= norm; }
        x[46] = weight;
        x[47] = confidence;
        for (p, value) in x[48..].iter_mut().enumerate() {
            *value = phase[i - 6 + p * 4];
        }

        let mut c = self.model[0];
        let mut distance = 0.0;
        for (j, value) in x.iter().enumerate() {
            let z = (value - self.mu[j]) / self.sd[j];
            distance += z.abs().min(5.0);
            for (dst, &v) in c.iter_mut().zip(&self.model[j+1]) {
                *dst += z.clamp(-3.0, 3.0) * v;
            }
        }
        let peak = basis().iter().map(|row| dot(&c, row).abs()).fold(0.0, f32::max);
        let scale = weight * (limit / (peak + 0.001)).min(1.0)
            * unit((2.35 - distance / FEATURES as f32) * 1.4);
        for v in &mut c { *v *= scale; }
        Correction { i, c, strong: peak * scale > 0.55 }
    }
}

fn nearest<'a>(peaks: &[&'a Correction], target: usize) -> &'a Correction {
    let j = peaks.partition_point(|p| p.i < target).clamp(1, peaks.len()-1);
    if peaks[j-1].i.abs_diff(target) < peaks[j].i.abs_diff(target) {
        peaks[j-1]
    } else {
        peaks[j]
    }
}

fn apply_narrow(f: &[f32], phase: &mut [f32], events: &[Correction]) {
    let peaks: Vec<_> = events.iter().filter(|e| e.strong).collect();
    for e in events {
        let mut c = e.c;
        if e.strong && peaks.len() > 2 {
            let next = nearest(&peaks, e.i + 2 * LINE);
            let mid = (e.i + next.i) / 2;
            if next.i.abs_diff(e.i + 2 * LINE) < 12
                && nearest(&peaks, mid).i.abs_diff(mid) > 9
                && avg(f, mid+6, 5) > 5.2 && avg(f, mid+14, 5) < 4.55
                && avg(f, mid-9, 5) < 4.65
            {
                let fill = std::array::from_fn(|p| (e.c[p] + next.c[p]) * 0.5);
                scatter(phase, mid, &fill, 1.0);
            }
            for target in [e.i.checked_sub(LINE), Some(e.i + LINE)].into_iter().flatten() {
                let other = nearest(&peaks, target);
                if other.i.abs_diff(target) < 7 {
                    for (j, v) in c.iter_mut().enumerate() {
                        *v += 0.14 * (other.c[j] - e.c[j]);
                    }
                }
            }
        }
        scatter(phase, e.i, &c, 1.12);
    }
}

#[derive(Default)]
struct Masks {
    fall: f32,
    rise: f32,
    white: f32,
    narrow: f32,
}

impl Trace {
    fn phase(&self) -> Vec<f32> {
        let f = &self.f;
        let n = f.len();
        let mut phase = vec![0.0; n];
        let mut candidates = Vec::new();
        let mut rising = vec![0.0; n];
        let mut falling_edges = vec![0.0; n];
        let mut white_mask = vec![0.0; n];
        let mut narrow_mask = vec![0.0; n];

        for i in 121..n-120 {
            let g = f[i+6] - f[i-6];
            if (-0.85..=1.3).contains(&g) { continue; }
            let falling = g < 0.0;
            if (i-15..=i+15).any(|j| {
                let other = f[j+6] - f[j-6];
                if falling { other < g } else { other > g }
            }) { continue; }

            let pre = avg(f, i-20, 23);
            let post = avg(f, i+29, 24);
            let mut m = Masks::default();
            if falling {
                m.fall = unit((-g-0.85)*2.3) * unit((pre-4.32)*5.0) * unit((pre-post-0.22)*4.0);
                if m.fall == 0.0 { continue; }
                let score = f[i+17]-f[i+26]+f[i+35]-f[i+43]+f[i+52]-f[i+60];
                falling_edges[i] = m.fall * unit((score-0.24)*2.1) * unit((pre-4.37)*4.0)
                    * unit((4.31-avg(f,i+28,19))*6.0) * unit((4.55-avg(f,i+47,16))*4.0);
            } else {
                if f[i+6] > 5.54 {
                    m.narrow = unit((avg(f,i+6,4)-5.62)*3.2) * unit((4.55-avg(f,i-16,18))*6.0);
                    narrow_mask[i] = m.narrow;
                }
                m.rise = unit((g-1.35)*2.5) * unit((4.62-pre)*6.0) * unit((post-pre-0.08)*5.0);
                if m.rise > 0.0 {
                    rising[i] = m.rise * unit((avg(f,i+6,5)-5.8)*4.0)
                        * unit((avg(f,i+20,7)-4.62)*3.5) * unit((avg(f,i+28,19)-pre-0.23)*4.0);
                    m.white = unit((avg(f,i+6,4)-5.67)*3.8) * unit((avg(f,i+14,5)-3.85)*3.0)
                        * unit((avg(f,i+20,6)-4.39)*2.5);
                    white_mask[i] = m.white;
                } else if m.narrow == 0.0 { continue; }
            }
            candidates.push((i, m));
        }

        let mut wide = Vec::new();
        let mut narrow = Vec::new();
        for (i, m) in candidates {
            if m.narrow > 0.0 {
                let z = m.narrow * unit((support(&narrow_mask,i,14,3)-0.15)*3.0)
                    * unit((4.95-avg(f,i+14,5))*1.5) * unit((4.85-avg(f,i+24,13))*2.0);
                if z > 0.001 { narrow.push(Event { i, weight: z, confidence: z }); }
            }
            if m.rise == 0.0 && m.fall == 0.0 { continue; }
            let pre = avg(f,i-20,23);
            let post = avg(f,i+28,19);
            let support_mask = if m.fall > 0.0 { &falling_edges } else { &rising };
            let weight = unit((support(support_mask,i,15,3)-0.06)*4.0);
            let local = |amp: f32, delta: f32| {
                (0.55*support_mask[i]).max(weight*unit((delta-0.24)*5.0)*unit(amp*3.0))
            };
            if m.fall > 0.0 {
                let a = local(m.fall,pre-post) * unit((avg(f,i-49,35)-4.20)*6.0)
                    * unit((4.35-post)*5.0) * unit((4.39-avg(f,i+52,22))*5.0);
                add_base(&mut phase,i,0,a);
            } else {
                let a = local(m.rise,post-pre) * unit((post-4.43)*4.0);
                let valley = avg(f,i+14,5);
                let w = unit((m.white+0.85*support(&white_mask,i,14,2)-0.5)*1.6)
                    * unit((valley-3.72)*3.0);
                // Do not drive the base pulses from an FM collapse before a rise.
                // Keep the original confidence for the two learned stages.
                let guard = unit((f[i-6] - 2.5) / 0.9);
                add_base(&mut phase,i,1,guard*a*(1.0-w));
                add_base(&mut phase,i,2,guard*w);
                add_base(&mut phase,i,3,guard*w*unit((5.14-valley)/0.72));
                let wt = w.max(unit((avg(f,i+6,5)-5.67)*4.0) * unit((valley-3.85)*2.5)
                    * unit((avg(f,i+20,5)-4.19)*3.0));
                if wt > 0.001 { wide.push(Event { i, weight: wt, confidence: w }); }
            }
        }

        let first: Vec<_> = wide.into_iter().map(|e| EDGE.predict(self,&phase,e,0.95)).collect();
        for e in first { scatter(&mut phase,e.i,&e.c,1.0); }
        let second: Vec<_> = narrow.into_iter().map(|e| NARROW.predict(self,&phase,e,2.35)).collect();
        apply_narrow(f,&mut phase,&second);
        phase
    }
}

// Reuse the original H analysis. Discard FFT wraparound before looking at
// neighboring PAL lines, and retain the original quadrature pair for S5.
pub(super) fn preprocess(plan: &GhostRemove, input: &[f32], fft: &mut Workspace) -> (Vec<f32>, Vec<f32>, super::texture::Protection) {
    let n = input.len();
    let mut trace = Trace {
        re: Vec::with_capacity(n), im: Vec::with_capacity(n), f: Vec::with_capacity(n),
    };
    let mut h = Vec::with_capacity(n);
    let mut block = Signal::acquire();
    for start in (0..n).step_by(INNER) {
        let lo = start.saturating_sub(PAD);
        let hi = n.min(start + INNER + PAD);
        let offset = PAD - (start-lo);
        block.fill(0.0);
        for (dst, src) in block[offset..].iter_mut().zip(&input[lo..hi]) {
            *dst = src * 32768.0;
        }
        let (re,im,f) = plan.correct_rising_edges(&mut block,fft);
        let range = PAD..PAD+INNER.min(n-start);
        trace.re.extend_from_slice(&re[range.clone()]);
        trace.im.extend_from_slice(&im[range.clone()]);
        trace.f.extend_from_slice(&f[range.clone()]);
        h.extend_from_slice(&block[range]);
    }
    let mut protection = super::texture::analyze(&trace.f);
    protection.prepare_tails(&trace.re, &trace.im);
    let phase = trace.phase();
    for (i, v) in h.iter_mut().enumerate() {
        let rotation = phase[i] * protection.model_gain(i);
        if rotation != 0.0 {
            let (sin,cos) = rotation.sin_cos();
            *v = (*v + (cos-1.0)*trace.re[i] - sin*trace.im[i]).round_ties_even();
        }
    }
    (h, trace.f, protection)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ghost_remove::{HALO, PAYLOAD, T_PAYLOAD};

    // Reference samples from the independent S5 prototype, before Z/T.
    // Repeated FM transitions also exercise support across FFT boundaries.
    fn check_fixture(steps: [usize; 7], expected: [i16; 24]) {
        let center = HALO + T_PAYLOAD;
        let mut angle = 0;
        let input: Vec<f32> = (0..PAYLOAD + 2 * HALO).map(|i| {
            let p = (i as isize - center as isize + 1280).rem_euclid(2560) - 1280;
            let step = match p {
                ..=-101 => 49,
                -100..=-93 => 32,
                -92..=-1 => 40,
                0..=8 => steps[0],
                9..=15 => steps[1],
                16..=22 => steps[2],
                23..=28 => steps[3],
                29..=35 => steps[4],
                36..=43 => steps[5],
                44..=53 => steps[6],
                _ => 49,
            };
            angle = (angle + step) % 400;
            let v = (6500.0 * (angle as f64 * std::f64::consts::PI / 200.0).sin()).round();
            v as f32 / 32768.0
        }).collect();

        let plan = GhostRemove::default();
        let mut fft = Workspace::default();
        fft.prepare(&plan);
        for offset in [0, 15701] {
            let (rf, _, _) = preprocess(&plan, &input[offset..], &mut fft);
            for (j, &sample) in expected.iter().enumerate() {
                let err = rf[center - offset - 6 + j] - f32::from(sample);
                assert!(err.abs() <= 4.0, "S5 sample {j}, offset {offset}, error {err}");
            }
        }
    }

    #[test]
    fn broad_transition() {
        check_fixture([62,46,53,51,46,49,47], [
            -6154,-6278,-3186,1231,4502,5701,5003,838,-4024,-6547,-4946,180,
            5468,6590,2162,-3229,-6507,-4348,1468,5955,5843,1854,-3595,-6716,
        ]);
    }

    #[test]
    fn narrow_transition() {
        check_fixture([63,34,41,46,42,42,43], [
            -5645,-6808,-5128,-1488,2246,4590,5946,2637,-2862,-6320,-5077,-38,
            4997,6203,2835,215,-3333,-6150,-6716,-4776,-1206,2674,5841,6273,
        ]);
    }
}
