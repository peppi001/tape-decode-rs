//! M2 predicts the residual rotation from original FM and post-M1 RF.
//! The fit approximates iterative RF corrections without decoding pictures.
use super::m1::{features, pulse, Edge, WIDTH};
use super::m2_model::{CENT, MU, SD, W1, W2, W3};
use super::s5::{avg, support};
use super::unit;

// Follow a delayed undershoot instead of assuming that the carrier is
// already back near black at sample 30. Require a second, negative lobe.
fn delayed_lobe(early: f32, post: f32, trough: f32) -> f32 {
    unit((early - post - 0.19) * 6.0) * unit((4.04 - trough) * 5.0)
}

pub(super) fn detect(f: &[f32]) -> Vec<Edge> {
    let mut mask = vec![0.0; f.len()];
    let mut spikes = vec![0.0; f.len()];
    let mut highlights = vec![0.0; f.len()];
    let mut candidates = Vec::new();
    for i in 151..f.len().saturating_sub(150) {
        let low = f[i - 6];
        let high = f[i + 6];
        let slope = high - low;
        if slope <= 0.95 || !(high > 4.95 || (low < 2.7 && high > 3.42))
            || (i - 19..=i + 19).any(|j| f[j + 6] - f[j - 6] > slope)
        {
            continue;
        }

        // Separate sustained transitions from short highlights and sync.
        // All carrier thresholds are in MHz at the original 40 MS/s rate.
        let pre = avg(f, i - 44, 28);
        let early = avg(f, i + 30, 22);
        let post = avg(f, i + 55, 24);
        let end = avg(f, i + 85, 28);
        let drift = (post - end).abs();
        let stable = unit((0.36 - drift) * 8.0) * unit((0.53 - (early - post).abs()) * 6.0);
        let bright = unit((post - 4.33) * 6.0) * unit((end - 4.32) * 6.0);
        let dark_start = unit((0.18 - (pre - 4.16).abs()) * 15.0);
        let dip = unit((2.7 - low) * 2.0);
        let dark = unit((post - 4.02) * 10.0) * unit((end - 4.02) * 10.0)
            * dark_start * unit((high - 5.28) * 3.0 + dip) * unit((early - pre + 0.16) * 12.0);
        let active = unit((pre - 3.85) * 8.0);
        let normal = stable * bright.max(dark) * active * unit((4.83 - avg(f, i - 18, 20)) * 5.0);
        // A brief carrier collapse can obscure the original rise. Keep the
        // S5 guard intact and require a stable recovery on adjacent lines.
        let recovery = dip * unit((pre - 3.94) * 10.0) * dark_start
            * unit((post - 3.92) * 8.0) * unit((end - 3.98) * 8.0) * unit((0.32 - drift) * 6.0);
        // Avoid driving M2 on every ordinary mid-tone transition. A narrow
        // dark line between bright plateaus, a strong overshoot or a short
        // FM collapse can still qualify. Apply this to gap repair as well.
        let thin = unit((pre - 4.55) * 6.0) * bright;
        let severe = unit((high - 5.72) * 3.8) * unit((early - 4.73) * 6.0);
        let ringing = unit((high - 5.76) * 4.0) * unit((4.38 - post) * 8.0);
        // Do not split a supported contour into alternating corrected
        // and uncorrected lines when the instantaneous peak fluctuates.
        let plateau = unit((post.min(end) - 4.55) * 7.0);
        let step = unit((pre - 4.09) * 14.0) * unit((high - 5.35) * 3.0);
        let confidence = thin.max(severe).max(ringing).max(dip).max(plateau).max(step);
        // A trailing undershoot can push the post window below black.
        // Confirm that signature independently on nearby scan lines so it
        // cannot increase ordinary edge support or trigger gap filling.
        let delayed = if high > 5.42 && early > 4.45 && post < 4.35 {
            let trough = f[i+34..=i+54].iter().copied().fold(f32::INFINITY, f32::min);
            delayed_lobe(early, post, trough)
        } else { 0.0 };
        spikes[i] = dark_start * unit((high - 5.42) * 4.0)
            * unit((4.41 - post) * 9.0) * unit((post - 3.64 + 0.20 * delayed) * 7.0)
            * unit((4.56 - end) * 6.0) * unit((end - 3.84) * 8.0)
            * unit((4.62 - early) * 7.0).max(delayed) * unit((low - 3.24) * 3.0);
        // A bright strip between dark surfaces also produces a delayed
        // undershoot. Look for a sustained white level AFTER the initial
        // peak and a separate falling edge. A single spike is insufficient.
        if pre < 4.49 && end < 4.53 && high > 5.32 {
            let middle = avg(f, i + 17, 14);
            let tail = avg(f, i + 21, 10);
            let low_after = f[i+25..=i+56].iter().copied().fold(f32::INFINITY, f32::min);
            highlights[i] = unit((middle - 4.51) * 5.0)
                * unit((tail - 4.46) * 5.0)
                * unit((tail - low_after - 0.62) * 4.0)
                * unit((4.53 - end) * 6.0);
        }
        mask[i] = normal.max(recovery);
        candidates.push((i, active * unit((post - 3.95) * 8.0), confidence, pre < 4.49 && end < 4.53));
    }
    candidates.into_iter().filter_map(|(pos, fallback, confidence, dark_sides)| {
        let hit = support(&mask, pos, 18, 3);
        let gain = confidence * unit((hit - 0.16) * 4.5) * mask[pos].max(unit((hit - 0.53) * 4.0) * fallback);
        let gain = if spikes[pos] > 0.0 {
            gain.max(spikes[pos] * unit((support(&spikes, pos, 14, 3) - 0.42) * 3.6))
        } else { gain };
        // Apply after both detection paths so gap repair cannot erase
        // repeated bright detail. Keep the existing M1 output there.
        let gain = if gain > 0.02 && dark_sides {
            let nearby = support(&highlights, pos, 20, 3);
            let keep = unit((nearby - 0.15) * 2.8)
                * unit(highlights[pos] + unit((nearby - 0.36) * 3.2));
            gain * (1.0 - keep)
        } else { gain };
        (gain > 0.02).then(|| Edge {
            pos, gain,
            original: std::array::from_fn(|j| f[pos - 18 + j * 2]),
        })
    }).collect()
}

fn dense<const N: usize>(x: &[f32], weights: &[[f32; N]]) -> [f32; N] {
    debug_assert_eq!(weights.len(), x.len() + 1);
    let mut out = weights[x.len()];
    for (&value, row) in x.iter().zip(weights) {
        for (dst, &w) in out.iter_mut().zip(row) {
            *dst += value * w;
        }
    }
    out
}

fn estimate(x: [f32; 60]) -> ([f32; 16], f32) {
    // Reject unfamiliar waveforms before clipping normalized features.
    let distance = CENT.iter().map(|center| {
        center.iter().zip(&x).map(|(a, b)| (a-b)*(a-b)).sum::<f32>() / 60.0
    }).fold(f32::INFINITY, f32::min);
    let trust = unit((3.5 - distance) * 0.72);
    if trust == 0.0 { return ([0.0; 16], 0.0); }
    let h = dense(&x.map(|v| v.clamp(-3.0, 3.0)), &W1).map(f32::tanh);
    let h = dense(&h, &W2).map(f32::tanh);
    (dense(&h, &W3), trust)
}

pub(super) fn predict(edge: &Edge, i: usize, re: &[f32], im: &[f32], fm: &[f32]) -> [f32; WIDTH] {
    let raw = features(edge, i, re, im, fm);
    // Original FM, smoothed FM, log power and instantaneous FM.
    let x = std::array::from_fn(|j| {
        let index = match j {
            0..=19 => 2 * j,
            20..=39 => 39 + 2 * (j - 20),
            40..=49 => 78 + 4 * (j - 40),
            _ => 117 + 2 * (j - 50),
        };
        (raw[index] - MU[j]) / SD[j]
    });
    let (c, trust) = estimate(x);
    let mut phase = pulse(c, edge.gain * trust, 2.5);
    limit_residual(edge, i, fm, &mut phase);
    phase
}

// A supported, isolated carrier spike can leave a broad bright ridge
// even after M2. Only trim residual phase advance between dark plateaus.
// The phase must return to zero without a second sharp FM excursion.
fn limit_residual(edge: &Edge, i: usize, fm: &[f32], phase: &mut [f32; WIDTH]) {
    let x = &edge.original;
    let before = avg(x, 3, 6);
    let after = avg(x, 34, 10);
    let trough = x[26..=36].iter().copied().fold(f32::INFINITY, f32::min);
    let early = avg(x, 24, 10);
    let delayed = delayed_lobe(early, after, trough) * unit((early - 4.36) * 5.0)
        * unit((x[12] - 5.54) * 4.0) * unit((4.37 - before) * 8.0)
        * unit((before - 3.84) * 8.0) * unit((4.33 - after) * 8.0);
    let confidence = edge.gain * unit((x[12] - 5.46) * 3.5)
        * unit((4.42 - before.max(after)) * 8.0)
        * unit((before.min(after) - 3.86) * 9.0)
        * unit((0.32 - (after - before).abs()) * 8.0);
    if confidence <= 0.0 && delayed <= 0.0 { return; }
    const ORIGIN: usize = 35;
    let target = before.max(after).max(avg(fm, i + 56, 24));
    let excess = (avg(fm, i + 14, 32) - target - 0.045) * 32.0 / super::SCALE
        + phase[ORIGIN + 29] - phase[ORIGIN - 3];
    // Leave headroom for the decoder's de-emphasis. With small residuals,
    // a full phase cancellation can turn the ridge into a dark streak.
    let trim = confidence * 0.65 * (excess - 0.75).clamp(0.0, 1.20);
    // A longer positive lobe needs a longer phase ramp. Bound its area
    // using the measured phase after M1 and the predicted M2 rotation.
    let broad = edge.gain * delayed * 0.82 * (excess - 0.52).clamp(0.0, 3.15);
    let extra = (broad - trim).max(0.0);
    if trim + extra == 0.0 { return; }
    let smooth = |t: f32| {
        let v = unit(t);
        v * v * (3.0 - 2.0 * v)
    };
    for (j, value) in phase.iter_mut().enumerate() {
        let t = j as f32 - ORIGIN as f32;
        *value -= extra * smooth((t + 4.0) / 39.0) * smooth((105.0 - t) / 70.0);
        *value -= trim * smooth((t + 5.0) / 34.0) * smooth((145.0 - t) / 116.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserve_supported_bright_intervals_but_correct_isolated_spikes() {
        let mut f = vec![4.15; 24000];
        for row in 0..7 {
            let p = 4320 + row * 2560;
            f[p + 6] = 6.1;
            f[p + 34..p + 43].fill(3.55);
        }
        assert!(detect(&f).iter().any(|e| e.pos == 12000));
        for row in 0..7 {
            let p = 4320 + row * 2560;
            f[p + 10..p + 29].fill(5.05);
        }
        assert!(!detect(&f).iter().any(|e| e.pos == 12000));
    }

    #[test]
    fn delayed_return_requires_a_trough_and_a_dark_background() {
        let mut f = vec![4.15; 24000];
        for row in 0..7 {
            let p = 4320 + row * 2560;
            f[p + 6] = 6.1;
            f[p + 19..p + 41].fill(4.85);
            f[p + 41..p + 54].fill(3.55);
        }
        let supported = |f: &[f32]| detect(f).iter().any(|e| e.pos == 12000 && e.gain > 0.95);
        assert!(supported(&f));
        f[12041..12054].fill(4.15);
        assert!(!supported(&f));
        f[12041..12054].fill(3.55);
        f[12071..12099].fill(4.86);
        assert!(!supported(&f));
    }

    #[test]
    fn undershoot_needs_a_repeated_dark_spike() {
        let mut f = vec![4.15; 24000];
        for row in 0..7 {
            let p = 4320 + row * 2560;
            f[p + 6] = 6.1;
            f[p + 43..p + 67].fill(3.90);
            if row == 0 { assert!(detect(&f).is_empty()); }
        }
        assert!(detect(&f).iter().any(|e| e.pos == 12000 && e.gain > 0.99));
    }

    #[test]
    fn residual_trim_preserves_steps_and_rejoins_original_phase() {
        let mut edge = Edge { pos: 100, gain: 1.0, original: [4.15; 39] };
        edge.original[12] = 6.1;
        let mut fm = [4.15; 200];
        let mut phase = [0.0; WIDTH];
        limit_residual(&edge, 100, &fm, &mut phase);
        assert_eq!(phase, [0.0; WIDTH]);
        fm[98..130].fill(4.31);
        limit_residual(&edge, 100, &fm, &mut phase);
        assert_eq!(phase, [0.0; WIDTH]);
        fm[98..130].fill(4.6);
        limit_residual(&edge, 100, &fm, &mut phase);
        assert!((-0.79..-0.65).contains(&phase[64]));
        assert_eq!((phase[0], phase[WIDTH-1]), (0.0, 0.0));
        edge.original[29..].fill(4.8);
        phase.fill(0.0);
        limit_residual(&edge, 100, &fm, &mut phase);
        assert_eq!(phase, [0.0; WIDTH]);
    }

    #[test]
    fn calibration_and_outlier_rejection() {
        let (c, trust) = estimate(CENT[0]);
        assert_eq!(trust, 1.0);
        let expected = [-0.246078, 0.051287, 1.161885, -0.224739, -0.020613, 0.447620,
            -0.408153, 0.684502, -0.299492, 0.063712, 0.179093, -0.257634,
            0.049311, 0.014809, -0.064182, 0.161182];
        for (v, reference) in c.iter().zip(expected) {
            assert!((*v - reference).abs() < 0.0001);
        }
        assert_eq!(estimate([10.0; 60]).1, 0.0);
    }

    #[test]
    fn gate_requires_line_support_and_rejects_sync() {
        let mut f = vec![4.7; 24000];
        let center = 12000;
        f[center - 6] = 3.9;
        f[center + 6] = 6.0;
        assert!(detect(&f).is_empty());
        for pos in [center - 2560, center + 2560] {
            f[pos - 6] = 3.9;
            f[pos + 6] = 6.0;
        }
        assert!(detect(&f).iter().any(|e| e.pos == center));
        f[center - 70..center - 12].fill(3.5);
        assert!(detect(&f).iter().all(|e| e.pos != center));
    }
}
