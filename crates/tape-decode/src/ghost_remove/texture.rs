//! Protect clusters of short RF transitions. A row of glyphs can have strong
//! vertical support but does not behave like an isolated step response.
use super::unit;

const LINE: usize = 2560;
const RADIUS: usize = 132;
const FADE: usize = 64;

#[derive(Default)]
pub(super) struct Protection {
    // 0: full chain, 1: H/Z/T only, 2: original RF.
    strength: Vec<f32>,
}

impl Protection {
    pub(super) fn model_gain(&self, pos: usize) -> f32 {
        1.0 - unit(self.strength[pos])
    }

    pub(super) fn restore(&self, input: &[f32], out: &mut [f32], start: usize) {
        for (i, dst) in out.iter_mut().enumerate() {
            let gain = unit(self.strength[start + i] - 1.0);
            if gain > 0.0 {
                let x = input[start + i];
                *dst = if gain == 1.0 { x } else {
                    ((*dst + gain * (x - *dst)) * 32768.0).round_ties_even() / 32768.0
                };
            }
        }
    }
}

pub(super) fn analyze(f: &[f32]) -> Protection {
    let n = f.len();
    let mut peaks = Vec::new();
    for i in 23..n.saturating_sub(23) {
        let g = f[i+6] - f[i-6];
        let sign = if g > 0.98 && f[i+6] > 4.95 {
            1.0
        } else if g < -1.0 && f[i-6] > 4.9 {
            -1.0
        } else {
            continue;
        };
        // One vote per local peak, including flat-topped maxima.
        if (i-17..=i+17).any(|j| {
            let other = f[j+6] - f[j-6];
            sign * other > sign * g || (j < i && other == g)
        }) { continue; }
        peaks.push(i);
    }

    // Mark the whole cluster, not just individual phase pulses. Keep the
    // weaker tier on lettering boundaries and in patterned fabric.
    let mut mask = vec![0u8; n];
    let mut wide = 0;
    let mut first = 0;
    for (index, &pos) in peaks.iter().enumerate() {
        while pos - peaks[first] > 2 * RADIUS {
            first += 1;
        }
        // Preserve pairs of isolated contours. Wider patterns such as
        // checks can still qualify through a second, longer window.
        while pos - peaks[wide] > 4 * RADIUS { wide += 1; }
        let count = index + 1 - first;
        if count < 7 && index + 1 - wide < 10 { continue; }
        let level = if count >= 9 { 2 } else { 1 };
        let lo = peaks[first].saturating_sub(126);
        let hi = n.min(pos + 161);
        for v in &mut mask[lo..hi] { *v = (*v).max(level); }
    }

    // Require two lines per tier to avoid switching on single-line noise.
    // Use a smoothed transition so the stronger tier cannot
    // activate before the learned rotations have been suppressed.
    let mut votes = vec![[0u8; 2]; n];
    for (i, &v) in mask.iter().enumerate() {
        if v == 0 { continue; }
        for j in -3isize..=3 {
            if let Some(dst) = votes.get_mut(i.wrapping_add_signed(j * LINE as isize)) {
                dst[0] += 1;
                dst[1] += u8::from(v == 2);
            }
        }
    }
    let mut strength = vec![0.0; n];
    for tier in 0..2 {
        let mut sum = 0usize;
        for (i, v) in votes.iter().enumerate() {
            sum += usize::from(v[tier] >= 2);
            if i >= FADE { sum -= usize::from(votes[i-FADE][tier] >= 2); }
            if i >= FADE / 2 {
                strength[i-FADE/2] += sum as f32 / FADE as f32;
            }
        }
    }
    Protection { strength }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separate_contours_retain_full_correction() {
        let mut f = vec![4.2; 9 * LINE];
        for row in 0..9 {
            for x in [1100, 1150, 1240] { f[row * LINE + x] = 6.0; }
        }
        let p = analyze(&f);
        assert_eq!(p.model_gain(4 * LINE + 1150), 1.0);
    }

    #[test]
    fn isolated_and_repeated_edges_are_distinct() {
        let mut f = vec![4.2; 9 * LINE];
        let center = 4 * LINE + 1100;
        for row in 0..9 {
            f[row * LINE + 1100] = 6.0;
        }
        assert_eq!(analyze(&f).model_gain(center), 1.0);
        for i in (center..center+240).step_by(40) { f[i] = 6.0; }
        assert_eq!(analyze(&f).model_gain(center), 1.0);
        for i in (center..center+240).step_by(40) { f[i+LINE] = 6.0; }
        let p = analyze(&f);
        assert_eq!(p.model_gain(center), 0.0);
        let mut out = [0.25; 32];
        p.restore(&vec![0.5; f.len()], &mut out, center);
        assert_eq!(out, [0.5; 32]);
        assert_eq!(p.model_gain(center + 600), 1.0);
    }
}
