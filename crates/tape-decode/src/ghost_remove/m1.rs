//! M1 residual phase correction after Z/T. Detect on the original carrier,
//! predict from a frozen post-T signal, then sum overlapping rotations.
use super::m1_model::{MU, SD, WEIGHTS};
use super::s5::{avg, support};
use super::{frequency, unit, Filter, GhostRemove, Signal, Workspace, T_HALO};
use std::sync::OnceLock;

const LEFT: usize = 35;
const RIGHT: usize = 145;
pub(super) const WIDTH: usize = LEFT + RIGHT + 1;

pub(super) struct Edge {
    pub(super) pos: usize,
    pub(super) gain: f32,
    pub(super) original: [f32; 39],
}

#[derive(Default)]
pub(super) struct Edges {
    first: Vec<Edge>,
    second: Vec<Edge>,
}

pub(super) fn detect(f: &[f32], protection: &super::texture::Protection) -> Edges {
    let mut first = detect_m1(f);
    let mut second = super::m2::detect(f);
    for edges in [&mut first, &mut second] {
        edges.retain_mut(|edge| {
            edge.gain *= protection.model_gain(edge.pos);
            edge.gain > 0.01
        });
    }
    Edges { first, second }
}

fn detect_m1(f: &[f32]) -> Vec<Edge> {
    let mut mask = vec![0.0; f.len()];
    let mut peaks = Vec::new();
    for i in 151..f.len().saturating_sub(150) {
        let slope = f[i + 6] - f[i - 6];
        if slope <= 1.0 || f[i + 6] <= 5.12
            || (i - 19..=i + 19).any(|j| f[j + 6] - f[j - 6] > slope)
        {
            continue;
        }
        mask[i] = unit((avg(f, i + 30, 22) - 4.47) * 6.0)
            * unit((avg(f, i + 55, 24) - 4.49) * 6.0);
        if mask[i] > 0.01 {
            peaks.push(i);
        }
    }
    peaks.into_iter().filter_map(|pos| {
        let gain = mask[pos] * unit((support(&mask, pos, 15, 3) - 0.19) * 4.0);
        (gain > 0.01).then(|| Edge {
            pos, gain,
            original: std::array::from_fn(|j| f[pos - 18 + 2 * j]),
        })
    }).collect()
}

fn basis() -> &'static [[f32; 16]; WIDTH] {
    static TABLE: OnceLock<[[f32; 16]; WIDTH]> = OnceLock::new();
    TABLE.get_or_init(|| std::array::from_fn(|j| {
        let x = j as f32 - LEFT as f32;
        std::array::from_fn(|k| {
            if k == 15 {
                unit((x + 5.0) / 20.0) * unit((145.0 - x) / 96.0)
            } else {
                let t = (x + 10.0 - 4.5 * k as f32) / 3.9;
                (-0.5 * t * t).exp()
            }
        })
    }))
}

fn predict(edge: &Edge, i: usize, re: &[f32], im: &[f32], fm: &[f32]) -> [f32; WIDTH] {
    let features = features(edge, i, re, im, fm);
    let mut c = WEIGHTS[0];
    for (j, value) in features.iter().enumerate() {
        let x = ((*value - MU[j]) / SD[j]).clamp(-3.0, 3.0);
        for (v, &w) in c.iter_mut().zip(&WEIGHTS[j + 1]) {
            *v += x * w;
        }
    }
    pulse(c, edge.gain, 1.3)
}

pub(super) fn features(edge: &Edge, i: usize, re: &[f32], im: &[f32], fm: &[f32]) -> [f32; 156] {
    let mut features = [0.0; 156];
    features[..39].copy_from_slice(&edge.original);
    for j in 0..39 {
        let p = i - 18 + 2 * j;
        features[39 + j] = avg(fm, p, 4);
        let power = (p - 3..p + 3).map(|k| re[k]*re[k] + im[k]*im[k]).sum::<f32>();
        features[78 + j] = (1.0 + power / 6.0).ln();
        features[117 + j] = fm[p];
    }
    features
}

pub(super) fn pulse(c: [f32; 16], gain: f32, limit: f32) -> [f32; WIDTH] {
    let mut pulse = [0.0; WIDTH];
    let mut peak = 0.0_f32;
    for (v, row) in pulse.iter_mut().zip(basis()) {
        *v = row.iter().zip(&c).map(|(a, b)| a*b).sum::<f32>();
        peak = peak.max(v.abs());
    }
    let scale = gain * (limit / (peak + 0.0001)).min(1.0);
    pulse.iter_mut().for_each(|v| *v *= scale);
    pulse
}

pub(super) fn apply(plan: &GhostRemove, fft: &mut Workspace, rf: &mut Signal,
                    edges: &Edges, start: usize, len: usize) {
    // M2 reads the frozen M1 result. Its earliest contributing pulse starts
    // 145 samples before the payload, with 21 feature and 96 FIR samples beyond it.
    const PAD: usize = 288;
    let payload = T_HALO..T_HALO + len;
    let second = intersect(&edges.second, start, payload.clone());
    let pad = if second.is_empty() { 0 } else { PAD };
    let extended = payload.start - pad..payload.end + pad;
    let first = intersect(&edges.first, start, extended.clone());
    run(plan, fft, rf, first, start, extended, predict);
    run(plan, fft, rf, second, start, payload, super::m2::predict);
}

fn intersect(edges: &[Edge], start: usize, span: std::ops::Range<usize>) -> &[Edge] {
    let lo = edges.partition_point(|e| e.pos + RIGHT < start + span.start);
    let hi = edges.partition_point(|e| e.pos < start + span.end + LEFT);
    &edges[lo..hi]
}

fn run(plan: &GhostRemove, fft: &mut Workspace, rf: &mut Signal, edges: &[Edge],
       start: usize, span: std::ops::Range<usize>,
       estimate: impl Fn(&Edge, usize, &[f32], &[f32], &[f32]) -> [f32; WIDTH]) {
    if edges.is_empty() { return; }
    fft.forward(plan, rf);
    let re = fft.filter(plan, Filter::Rf);
    let im = fft.last_filter(plan, Filter::RfQ);
    let fm = frequency(&re, &im);
    let mut phase = Signal::zeroed();
    for edge in edges {
        let i = edge.pos - start;
        let pulse = estimate(edge, i, &re, &im, &fm);
        for (v, delta) in phase[i-LEFT..=i+RIGHT].iter_mut().zip(pulse) {
            *v += delta;
        }
    }
    for i in span {
        if phase[i] != 0.0 {
            let (sin, cos) = phase[i].sin_cos();
            rf[i] = (rf[i] + (cos-1.0)*re[i] - sin*im[i]).round_ties_even()
                .clamp(-32768.0, 32767.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn require_repeated_rises_with_a_bright_plateau() {
        let mut f = vec![4.9; 24000];
        let center = 12000;
        f[center - 6] = 3.8;
        f[center + 6] = 6.0;
        assert!(detect_m1(&f).is_empty());
        for pos in [center - 2560, center + 2560] {
            f[pos - 6] = 3.8;
            f[pos + 6] = 6.0;
        }
        let edges = detect_m1(&f);
        assert!(edges.iter().any(|e| e.pos == center));
        f[center + 18..center + 70].fill(4.2);
        assert!(detect_m1(&f).iter().all(|e| e.pos != center));
    }

    #[test]
    fn phase_matches_independent_m1_reference() {
        let x: [f32; WIDTH] = std::array::from_fn(|j| j as f32 - LEFT as f32);
        let edge = Edge {
            pos: LEFT,
            gain: 1.0,
            original: std::array::from_fn(|j| {
                let t = (x[LEFT - 18 + j * 2] - 6.0) / 6.0;
                4.2 + 1.6 * (-t*t).exp()
            }),
        };
        let re = x.map(|p| 5500.0 * (p * 0.71).sin());
        let im = x.map(|p| 5800.0 * (p * 0.71).cos());
        let fm = x.map(|p| 4.75 + 0.8 * (p * 0.15).sin());
        let pulse = predict(&edge, LEFT, &re, &im, &fm);
        let expected = [
            0.019543, 0.006046, -0.024343, -0.026922, -0.230765, 0.158603,
            0.215509, 0.025850, 0.267125, 0.543922, 0.991889, 1.284269,
            1.205868, 0.858375, 0.624088, 0.579954,
        ];
        for (j, value) in expected.iter().enumerate() {
            assert!((pulse[20 + j * 5] - value).abs() < 0.0001);
        }
    }
}
