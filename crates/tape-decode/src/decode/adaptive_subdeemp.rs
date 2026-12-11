//! Conservative optional refinement of the legacy sub-deemphasis result.
//! No additional FFTs. All statistics are local and computed from the
//! unmodified legacy output, so the correction is not recursive.
use crate::request::AdaptiveSubdeempParams;
use std::collections::VecDeque;

#[inline]
fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Centered mean with truncated windows at the ends. f64 accumulation
/// avoids large rounding drift when the input contains an IRE offset.
fn local_mean(x: &[f32], radius: usize) -> Vec<f32> {
    let mut sum = 0.0_f64;
    let mut lo = 0;
    let mut hi = 0;
    let mut out = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        let next_lo = i.saturating_sub(radius);
        let next_hi = (i + radius + 1).min(x.len());
        while hi < next_hi {
            sum += f64::from(x[hi]);
            hi += 1;
        }
        while lo < next_lo {
            sum -= f64::from(x[lo]);
            lo += 1;
        }
        out.push((sum / (hi - lo) as f64) as f32);
    }
    out
}

/// Linear-time symmetric dilation of the edge detector.
fn local_max(x: &[f32], radius: usize) -> Vec<f32> {
    let mut q = VecDeque::<usize>::new();
    let mut next = 0;
    let mut out = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        let hi = (i + radius + 1).min(x.len());
        while next < hi {
            while q.back().is_some_and(|&j| x[j] <= x[next]) { q.pop_back(); }
            q.push_back(next);
            next += 1;
        }
        let lo = i.saturating_sub(radius);
        while q.front().is_some_and(|&j| j < lo) { q.pop_front(); }
        out.push(x[*q.front().expect("nonempty local window")]);
    }
    out
}

/// The largest absolute local normalized correlation at several physical
/// lags protects coherent narrowband detail. This is a conservative
/// heuristic, not a proof that a residual is noise.
fn coherence(residual: &[f32], power: &[f32], radius: usize, rate: f64) -> Vec<f32> {
    let n = residual.len();
    let mut result = vec![0.0_f32; n];
    let mut product = vec![0.0_f32; n];
    let mut previous = 0;
    for us in [0.25, 0.45, 0.65, 0.85] {
        let lag = (us * rate / 1e6).round().clamp(2.0, 128.0) as usize;
        if lag == previous || lag >= n { continue; }
        previous = lag;
        let a = lag / 2;
        let b = lag - a;
        product.fill(0.0);
        for i in a..n-b {
            product[i] = residual[i-a] * residual[i+b];
        }
        let cov = local_mean(&product, radius);
        for i in (a+radius)..n.saturating_sub(b+radius) {
            let denom = (power[i-a].max(0.0)*power[i+b].max(0.0)).sqrt();
            if denom > 1e-8 {
                result[i] = result[i].max((cov[i].abs()/denom).min(1.0));
            }
        }
    }
    result
}

/// Add only bounded attenuation of the HF component that survived the
/// original sub-deemphasis. Strong edges and coherent detail reduce the
/// correction, as do locally weak RF and implausible residual amplitudes.
pub(super) fn refine(
    output: &mut [f32],
    hf: &[f32],
    amplitude: &[f32],
    static_gain: f32,
    env: &[f32],
    rate: f64,
    hz_ire: f32,
    p: AdaptiveSubdeempParams,
) {
    let n = output.len();
    if p.strength == 0.0 || n == 0 || !rate.is_finite() || rate <= 0.0
        || !hz_ire.is_finite() || hz_ire <= 0.0 || !static_gain.is_finite()
        || hf.len() != n || amplitude.len() != n || env.len() != n
        || output.iter().chain(hf).chain(amplitude).chain(env).any(|v| !v.is_finite())
    { return; }
    // Even at unusual input rates, the combined window support stays
    // comfortably within the existing 1024-sample FFT margins.
    let radius = (p.window_us * rate / 1e6).round().clamp(3.0,128.0) as usize;
    let small = (0.18 * rate / 1e6).round().clamp(1.0,32.0) as usize;
    let guard = radius + small + 128;
    if n <= 2*guard { return; }
    let y: Vec<f32> = output.iter().map(|&v| v/hz_ire).collect();
    let low = local_mean(&y, small);
    let residual: Vec<f32> = y.iter().zip(&low).map(|(&v,&l)| v-l).collect();
    let squared: Vec<f32> = residual.iter().map(|&v| v*v).collect();
    let power = local_mean(&squared, radius);
    let edge: Vec<f32> = (0..n).map(|i|
        (low[(i+small).min(n-1)]-low[i.saturating_sub(small)]).abs()
    ).collect();
    let edge_peak = local_max(&edge, radius);
    let coherent = coherence(&residual, &power, radius, rate);
    let rf_reference = local_mean(env, radius);
    for i in guard..n-guard {
        // Exclude sync tips and excessive transients. The gradual mask
        // avoids creating a new hard transition near nominal blanking.
        let level_gate = smoothstep((low[i]+12.0)/9.0)
            * (1.0-smoothstep((low[i]-105.0)/15.0));
        let rms = power[i].max(0.0).sqrt();
        let noise_gate = smoothstep((rms-p.noise_floor_ire)/p.noise_floor_ire)
            * (1.0-smoothstep((rms-0.65*p.noise_ceiling_ire)/(0.35*p.noise_ceiling_ire)));
        let edge_gate = 1.0-smoothstep((edge_peak[i]-0.5*p.edge_threshold_ire)/(0.5*p.edge_threshold_ire));
        let texture_gate = 1.0-smoothstep((coherent[i]-p.coherence_threshold)/(0.5*(1.0-p.coherence_threshold)));
        let rf_gate = if rf_reference[i] > 0.0 {
            smoothstep((env[i]/rf_reference[i]-0.35)/0.35)
        } else { 0.0 };
        let gate = p.strength*level_gate*noise_gate*edge_gate*texture_gate*rf_gate;
        if gate <= 0.0 { continue; }
        // The legacy output retains (amplitude - static_gain) of hf.
        // Do not increase HF gain or invert it even with unusual profiles.
        let remaining = (amplitude[i]-static_gain).clamp(0.0,1.0);
        let correction = hf[i]*remaining*gate/hz_ire;
        if correction*residual[i] > 0.0 {
            // Only move toward the local mean, without crossing it.
            let bounded = correction.signum()*correction.abs()
                .min(residual[i].abs()).min(p.max_correction_ire);
            output[i] -= bounded*hz_ire;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const N: usize = 4096;
    const RATE: f64 = 17_897_727.3;
    const HZ_IRE: f32 = 7000.0;

    fn run(y: &[f32], hf: &[f32], p: AdaptiveSubdeempParams) -> Vec<f32> {
        let mut out = y.to_vec();
        refine(&mut out, hf, &vec![1.0; N], 0.0, &vec![1.0; N], RATE, HZ_IRE, p);
        out
    }

    #[test]
    fn zero_strength_and_constant_are_exact() {
        let y = vec![20.0*HZ_IRE; N];
        assert_eq!(run(&y,&vec![0.0;N],Default::default()),y);
        let hf: Vec<f32> = (0..N).map(|i| (i as f32*0.7).sin()*HZ_IRE).collect();
        let y: Vec<f32> = hf.iter().map(|&v|20.0*HZ_IRE+v).collect();
        assert_eq!(run(&y,&hf,AdaptiveSubdeempParams{strength:0.0,..Default::default()}),y);
    }

    #[test]
    fn noise_is_reduced_and_large_step_is_protected() {
        let mut seed = 0x1234_5678u32;
        let hf: Vec<f32> = (0..N).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 8) as f32/16777216.0-0.5)*4.0*HZ_IRE
        }).collect();
        let y: Vec<f32> = hf.iter().enumerate().map(|(i,&v)|
            (if i<N/2 {20.0}else{80.0})*HZ_IRE+v
        ).collect();
        let out = run(&y,&hf,Default::default());
        let power = |v:&[f32]| v[300..1500].iter().map(|&x|(x-20.0*HZ_IRE).powi(2) as f64).sum::<f64>();
        assert!(power(&out)<power(&y)*0.90);
        assert_eq!(&out[N/2-12..N/2+12],&y[N/2-12..N/2+12]);
        assert!(out.iter().zip(&y).all(|(&a,&b)|(a-b).abs()<=2.5*HZ_IRE+0.1));
    }

    #[test]
    fn coherent_tone_is_preserved() {
        let hf: Vec<f32> = (0..N).map(|i| (std::f64::consts::TAU*2.0e6*i as f64/RATE).sin() as f32*2.0*HZ_IRE).collect();
        let y: Vec<f32> = hf.iter().map(|&v|40.0*HZ_IRE+v).collect();
        let out = run(&y,&hf,Default::default());
        let relative = |v:&[f32]| v[400..3500].iter().map(|&x|(x-40.0*HZ_IRE).powi(2) as f64).sum::<f64>();
        assert!(relative(&out)>relative(&y)*0.95);
    }

    #[test]
    fn invalid_tuning_is_rejected() {
        assert!(AdaptiveSubdeempParams::default().validate().is_ok());
        assert!(AdaptiveSubdeempParams{strength:f32::NAN,..Default::default()}.validate().is_err());
        assert!(AdaptiveSubdeempParams{noise_floor_ire:2.0,noise_ceiling_ire:3.0,..Default::default()}.validate().is_err());
    }
}
