//! Optional PAL VHS ghost removal preprocessor, before any decoder RF filtering.
//! Overlap-save discards the support of the cascaded FIRs, detectors and
//! sync mask. No filter state is shared between workers or recordings.
mod taps;

use num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::collections::VecDeque;
use std::sync::Arc;

const N: usize = 32768;
pub const HALO: usize = 2048;
pub const PAYLOAD: usize = N - 2 * HALO;

type Signal = Vec<f32>;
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
    (0..N).map(&mut f).collect()
}

// The FFT domain is periodic. All wrap-around samples are in the discarded halo.
#[inline]
fn at(i: usize, delta: isize) -> usize {
    i.wrapping_add_signed(delta) & (N - 1)
}

fn mean(x: &[f32], width: usize) -> Signal {
    let start = -((width / 2) as isize);
    let mut sum = (0..width).map(|j| x[at(j, start)] as f64).sum::<f64>();
    map(|i| {
        let v = (sum / width as f64) as f32;
        sum += x[at(i, start + width as isize)] as f64 - x[at(i, start)] as f64;
        v
    })
}

// Monotone queue keeps even the 710-sample sync window linear in block size.
fn peak(x: &[f32], width: usize) -> Signal {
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

fn gate(x: &[f32], width: usize, delay: isize, smooth: usize) -> Signal {
    let m = peak(x, width);
    mean(&map(|i| m[at(i, -delay)]), smooth)
}

fn unit(v: f32) -> f32 {
    v.clamp(0.0, 1.0)
}

fn frequency(re: &[f32], im: &[f32]) -> Signal {
    map(|i| {
        let j = at(i, -1);
        let cross = im[i] * re[j] - re[i] * im[j];
        let dot = re[i] * re[j] + im[i] * im[j];
        cross.atan2(dot) * (40.0 / std::f32::consts::TAU)
    })
}

fn events(freq: &[f32], threshold: f32, scale: f32, rebound: Option<(f32, f32)>) -> Signal {
    let f = mean(freq, 8);
    let slope = map(|i| f[at(i, -6)] - f[at(i, 6)]);
    let maxima = peak(&slope, 31);
    let mut event = map(|i| {
        let g = slope[i];
        if g == maxima[i] && g < 4.2 { unit((g - threshold) * scale) } else { 0.0 }
    });
    if let Some((floor, gain)) = rebound {
        let early = peak(&f, 11);
        let late = mean(&f, 20);
        for (i, v) in event.iter_mut().enumerate() {
            *v *= unit((early[at(i, 17)] - late[at(i, 43)] - floor) * gain);
        }
    }
    event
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

impl GhostRemove {
    fn spectrum(&self, x: &[f32]) -> Spectrum {
        let mut bins = self.forward.make_output_vec();
        self.forward.process(&mut x.to_vec(), &mut bins).unwrap();
        bins
    }

    fn filter(&self, s: &[Complex32], k: Filter) -> Signal {
        let mut bins: Spectrum = s.iter().zip(&self.kernels[k as usize])
            .map(|(&v, &h)| v * h).collect();
        let mut out = self.inverse.make_output_vec();
        self.inverse.process(&mut bins, &mut out).unwrap();
        out
    }

    fn fm(&self, s: &[Complex32]) -> Signal {
        frequency(&self.filter(s, Filter::Rf), &self.filter(s, Filter::RfQ))
    }

    // H operates on the original RF before the existing T pipeline. Detect
    // overshoot only when the carrier settles on a brighter plateau.
    fn correct_rising_edges(&self, x: &mut [f32]) {
        let bins = self.spectrum(x);
        let re = self.filter(&bins, Filter::Rf);
        let im = self.filter(&bins, Filter::RfQ);
        let f = mean(&frequency(&re, &im), 8);
        let slope = map(|i| f[at(i, 6)] - f[at(i, -6)]);
        let maxima = peak(&slope, 29);
        let before = mean(&f, 20);
        let after = mean(&f, 19);
        let mut phase = vec![0.0; N];
        for (i, &g) in slope.iter().enumerate() {
            if g <= 0.48 || g >= 3.6 || g != maxima[i] {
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
        for (i, v) in x.iter_mut().enumerate() {
            if phase[i] != 0.0 {
                let (sin, cos) = phase[i].sin_cos();
                *v += (cos - 1.0) * re[i];
                *v -= sin * im[i];
            }
            *v = v.round_ties_even();
        }
    }

    // Reproduce the Z reference, including its s16 intermediate rounding.
    fn condition(&self, x: &[f32]) -> Signal {
        use Filter::*;
        let s = self.spectrum(x);
        let area = gate(&events(&self.fm(&s), 0.38, 2.0, Some((0.02, 5.0))), 125, 16, 39);
        let re = self.filter(&s, Eq);
        let im = self.filter(&s, EqQ);
        let f = mean(&frequency(&re, &im), 7);
        let delta = map(|i| (f[at(i,-6)] - f[at(i,6)] - 0.16).clamp(0.0, 1.8));
        let g = mean(&mean(&delta, 9), 9);
        let a = map(|i| {
            let phase = (g[at(i,-17)] - 0.5 * g[at(i,-28)]) * 0.22;
            let (sin, cos) = phase.sin_cos();
            (x[i] + 0.23 * re[at(i,-10)] - 0.26 * re[at(i,-19)]
                + 0.06 * re[at(i,10)] - 0.03 * re[at(i,-18)]
                + (cos - 1.0) * re[i] - sin * im[i]).round_ties_even()
        });
        let s = self.spectrum(&a);
        let imp = events(&self.fm(&s), 0.65, 1.75, None);
        let edge = gate(&imp, 22, 3, 8);
        let tail = gate(&imp, 57, 45, 10);
        let band = self.filter(&s, Echo);
        map(|i| {
            let mix = edge[i] * 0.09 - tail[i] * (1.0 - edge[i]) * 1.09;
            (x[i] + area[i] * (a[i] - x[i] + mix * band[i])).round_ties_even()
        })
    }

    fn compensate(&self, s: &[Complex32], freq: &[f32]) -> Signal {
        use Filter::*;
        let power = |v: &[f32]| {
            let mut p = mean(&map(|i| v[i] * v[i]), 39);
            p.iter_mut().for_each(|v| *v = v.max(1.0));
            p
        };
        let low = self.filter(s, Low);
        let pl = power(&low);
        let pu = power(&self.filter(s, Upper));
        let pn = power(&self.filter(s, Noise));
        let reliable = mean(&map(|i| {
            unit((pu[i] - 1.6 * pn[i]) / (pu[i] + 2.0 * pn[i]))
                * unit((pl[i] - pn[i]) / (pl[i] + pn[i]))
        }), 15);
        let tilt = mean(&map(|i| unit((pl[i] - pu[i]) / (pl[i] + pu[i] + pn[i]))), 13);
        let event = events(freq, 0.35, 1.8, Some((0.015, 6.0)));
        let edge = gate(&event, 27, 3, 8);
        let tail = gate(&event, 49, 42, 9);
        let base = self.filter(s, Base);
        let ext = self.filter(s, Ext);
        let mid = self.filter(s, Mid);
        map(|i| {
            let lower = tilt[i] * low[i];
            (base[i] + reliable[i] * (0.27 * ext[i] - 0.16 * lower)
                + edge[i] * 0.22 * (0.45 * mid[i] + 0.92 * low[i])
                - 0.47 * tail[i] * (1.0 - edge[i]) * (lower + 0.42 * mid[i])).round_ties_even()
        })
    }

    /// Input is normalized RF with HALO samples on each side of the output.
    /// At EOF a short final block is padded internally. No sample is inserted.
    pub fn process(&self, input: &[f32], out: &mut [f32]) -> anyhow::Result<()> {
        use Filter::*;
        anyhow::ensure!(out.len() <= PAYLOAD && input.len() == out.len() + 2 * HALO,
            "invalid RF ghost removal block size");
        let mut x = vec![0.0; N];
        for (v, &sample) in x.iter_mut().zip(input) {
            *v = sample * 32768.0;
        }
        self.correct_rising_edges(&mut x);
        let z = self.condition(&x);
        let s = self.spectrum(&z);
        let freq = self.fm(&s);
        let pulse = map_from_sync(&freq);
        let correction = self.compensate(&s, &freq);
        let projected = self.filter(&s, Project);
        let restored = self.filter(&self.spectrum(&correction), Inverse);
        for (j, dst) in out.iter_mut().enumerate() {
            let i = HALO + j;
            let value = (z[i] + (1.0 - pulse[i]) * (restored[i] - projected[i])).round_ties_even();
            anyhow::ensure!(value.is_finite() && (-32768.0..=32767.0).contains(&value),
                "--ghost-remove: RF overflow or non-finite sample; reduce input level");
            *dst = value / 32768.0;
        }
        Ok(())
    }
}

fn map_from_sync(freq: &[f32]) -> Signal {
    let carrier = mean(freq, 140);
    gate(&map(|i| if carrier[i] < 3.82 { 1.0 } else { 0.0 }), 710, 130, 90)
}

#[cfg(test)]
mod tests {
    use super::*;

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
        GhostRemove::default().correct_rising_edges(&mut input);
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
        let mut out = vec![0.0; PAYLOAD];
        GhostRemove::default().process(&input, &mut out).unwrap();
        for (i, v) in expected.iter().enumerate() {
            let error = out[4160 - HALO + i] * 32768.0 - f32::from(*v);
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
