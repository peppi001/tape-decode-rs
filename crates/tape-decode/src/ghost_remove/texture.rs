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
    tails: Vec<(usize, f32)>,
    corrections: Vec<(usize, [f32; 60])>,
}

impl Protection {
    // At 40 MS/s the residual after an isolated short highlight has a
    // damped second lobe. Rotate only the original RF following the peak.
    // These Gaussian weights were fitted to the PAL VHS impulse response.
    pub(super) fn prepare_tails(&mut self, re: &[f32], im: &[f32]) {
        const WEIGHTS: [f32; 10] = [
            0.048, -0.141, 0.128, 0.287, -0.128, -0.096, 0.263, -0.125, -0.045, 0.065,
        ];
        static TABLE: std::sync::OnceLock<[f32; 60]> = std::sync::OnceLock::new();
        let phase = TABLE.get_or_init(|| std::array::from_fn(|j| {
            WEIGHTS.iter().enumerate().map(|(k, w)| {
                let t = (j as f32 - 7.0 - 5.0 * k as f32) / 3.6;
                -w * (-0.5 * t * t).exp()
            }).sum()
        }));
        for (p, gain) in self.tails.drain(..) {
            let start = p + 12;
            let delta = std::array::from_fn(|j| {
                let (sin, cos) = (gain * phase[j]).sin_cos();
                let i = start + j;
                ((cos - 1.0) * re[i] - sin * im[i]) / 32768.0
            });
            self.corrections.push((start, delta));
        }
    }

    pub(super) fn model_gain(&self, pos: usize) -> f32 {
        1.0 - unit(self.strength[pos])
    }

    // A rise is not itself proof of a ghost. Look for an overshoot
    // or a repeated delayed lobe, then require consistent evidence at
    // corresponding edges on neighboring lines. The leading edge is
    // blended back to the original RF when that evidence is weak.
    pub(super) fn limit_uncertain_edges(&mut self, f: &[f32]) {
        use super::s5::avg;
        let mut edges = Vec::new();
        for p in 80..f.len().saturating_sub(100) {
            let slope = f[p+6] - f[p-6];
            if slope < 0.52 || f[p+6] < 4.84 { continue; }
            if (p-12..=p+12).any(|j| {
                let other = f[j+6] - f[j-6];
                other > slope || (other == slope && j < p)
            }) { continue; }
            let peak = avg(f, p+6, 5);
            let low = avg(f, p+16, 8);
            let middle = avg(f, p+28, 10);
            let late = avg(f, p+53, 18);
            let overshoot = unit((peak - 5.55) * 2.8);
            let rebound = unit((middle - low - 0.26) * 4.0)
                * unit((middle - late - 0.16) * 5.0);
            let plateau = unit((low.min(middle) - 4.48) * 5.0);
            let falling = unit((4.05 - (55..=91).step_by(6)
                .map(|j| avg(f, p+j, 8)).fold(f32::INFINITY, f32::min)) * 3.0);
            let confidence = overshoot * rebound.max(plateau * (1.0 - falling));
            edges.push((p, confidence));
        }
        for &(p, own) in &edges {
            // A narrow bright stroke may return to dark RF before the
            // correction has settled. Releasing at +34..+78 samples can
            // expose a different fraction of that correction on each line.
            // Keep the entire unsettled tail only on ambiguous dark returns.
            let dark_return = unit((4.48 - avg(f, p+73, 16)) * 6.0)
                * unit((4.68 - avg(f, p+16, 8)) * 5.0);
            let edge_protected = self.strength[p] >= 2.0;
            if edge_protected && dark_return == 0.0 { continue; }
            let mut votes = 0.0;
            for row in [-3isize, -2, -1, 1, 2, 3] {
                let Some(center) = p.checked_add_signed(row * LINE as isize) else { continue; };
                let radius = 6 + 5 * row.unsigned_abs();
                let j = edges.partition_point(|&(x, _)| x < center.saturating_sub(radius));
                let best = edges[j..].iter().take_while(|&&(x, _)| x <= center + radius)
                    .map(|&(_, weight)| weight).fold(0.0f32, f32::max);
                votes += best;
            }
            let confidence = unit((votes - 1.0) / 3.0) * (0.75 + 0.25 * own);
            if confidence >= 1.0 { continue; }
            if dark_return > 0.0 {
                let amount = dark_return * (1.0 - confidence);
                // Blend the original RF back in, with no cross-line sample
                // copying. Stop the fully protected interval before another
                // strong rising edge and fade out over 48 RF samples.
                let next = edges.partition_point(|&(x, _)| x < p + 48);
                let end = edges[next..].iter().take_while(|&&(x, _)| x < p + 160)
                    .find(|&&(_, weight)| weight > 0.75)
                    .map_or(160, |&(x, _)| x - p);
                let stop = (p + end).min(f.len());
                for (j, v) in self.strength[p..stop].iter_mut().enumerate() {
                    let t = unit((end-j) as f32 / 48.0).min(unit(j as f32 / 26.0));
                    *v = (*v).max(1.0 + amount * t * t * (3.0 - 2.0*t));
                }
            }
            if edge_protected { continue; }
            for (j, v) in self.strength[p-62..=p+78].iter_mut().enumerate() {
                let taper = unit(j.min(140-j) as f32 / 44.0);
                *v = (*v).max(1.0 + (1.0 - confidence) * taper);
            }
        }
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
        // Split a pulse at payload boundaries without wrapping its tail.
        for (pos, delta) in &self.corrections {
            let lo = start.max(*pos);
            let hi = (start + out.len()).min(*pos + delta.len());
            for i in lo..hi {
                let gain = unit(self.strength[i] - 1.0);
                let dst = &mut out[i - start];
                let sample = *dst + gain * delta[i - *pos];
                if (-1.0..=32767.0/32768.0).contains(&sample) {
                    *dst = (sample * 32768.0).round_ties_even() / 32768.0;
                }
            }
        }
    }
}

// Where a bright strip crosses a dark horizontal edge, the strip can
// narrow for a few lines. Follow the rising edge on both sides, but only
// protect a line if its own RF still contains a strong short pulse.
fn protect_crossings(f: &[f32], peaks: &[usize], strength: &mut [f32]) {
    use super::s5::avg;
    const REACH: usize = 6;
    let mut sustained = Vec::new();
    let mut short = Vec::new();
    for &p in peaks {
        if p < 48 || p + 72 >= f.len() || f[p+6] < 5.55 || f[p+6] - f[p-6] < 1.15
            || !(3.92..4.43).contains(&avg(f, p-27, 24)) {
            continue;
        }
        let middle = avg(f, p+17, 14);
        if middle >= 4.65 && avg(f, p+21, 10) >= 4.58 {
            sustained.push(p);
        } else if avg(f, p+7, 9) > 5.32 && avg(f, p+52, 22) < 4.44 {
            short.push(p);
        }
    }
    if sustained.len() < 4 { return; }
    for p in short {
        if p < REACH*LINE + 48 || p + REACH*LINE + 48 >= f.len() { continue; }
        // Allow sub-line timing variation. Require two distinct lines
        // above and below on the same trajectory, not just nearby peaks.
        let aligned = (-7isize..=7).any(|slope| {
            let stride = (LINE as isize + slope) as usize;
            [false, true].into_iter().all(|forward| {
                (1..=REACH).filter(|&row| {
                    let center = if forward { p + row*stride } else { p - row*stride };
                    let j = sustained.partition_point(|&x| x < center - 6);
                    sustained.get(j).is_some_and(|&x| x <= center + 6)
                }).take(2).count() == 2
            })
        });
        if !aligned { continue; }
        // Keep the original samples through the crossing. Taper only
        // the correction, never interpolate picture content between lines.
        for (j, v) in strength[p-80..=p+124].iter_mut().enumerate() {
            let weight = unit(j.min(204-j) as f32 / 64.0);
            *v = (*v).max(2.0 * weight);
        }
    }
}

// A repeated short impulse can also be the first lobe of ringing.
// Look for an undershoot followed by a rebound on distinct nearby lines.
// A strip that widens nearby is evidence against that interpretation.
struct Profile {
    pos: usize,
    ringing: f32,
    wide: f32,
    area: f32,
}

fn profiles(f: &[f32], peaks: &[usize]) -> Vec<Profile> {
    use super::s5::avg;
    peaks.iter().copied().filter_map(|pos| {
        if pos < 40 || pos + 67 > f.len() || f[pos+6] < 5.42
            || f[pos+6] <= f[pos-6] { return None; }
        let trough = avg(f, pos+16, 8);
        let rebound = avg(f, pos+27, 10);
        let background = avg(f, pos+55, 24);
        // A narrow highlight can undershoot and then simply return to the
        // background. Count a second lobe only if it rises above that level.
        let ringing = unit((4.19 - trough) * 8.0)
            * unit((rebound - trough - 0.12) * 6.0)
            * unit((rebound - background - 0.12) * 8.0)
            * unit((4.46 - avg(f, pos-27, 24)) * 10.0)
            * unit((4.54 - background) * 8.0);
        let wide = unit((avg(f, pos+16, 13) - 4.43) * 5.0);
        // As the strip narrows, a short fixed window can straddle the
        // falling edge. Integrated FM is less sensitive to peak timing.
        let area = unit((avg(f, pos+13, 26) - 4.71) * 6.0);
        Some(Profile { pos, ringing, wide, area })
    }).collect()
}

fn track_gain(profiles: &[Profile], p: usize) -> f32 {
    let (mut rings, mut strips, mut areas) = (0.0, 0.0, 0.0);
    for row in -6isize..=6 {
        let Some(center) = p.checked_add_signed(row * LINE as isize) else { continue; };
        let radius = 7 + 6 * row.unsigned_abs();
        let start = profiles.partition_point(|v| v.pos < center.saturating_sub(radius));
        let (mut ring, mut strip) = (0.0f32, 0.0f32);
        let mut area = 0.0f32;
        for v in &profiles[start..] {
            if v.pos > center + radius { break; }
            ring = ring.max(v.ringing);
            strip = strip.max(v.wide);
            area = area.max(v.area);
        }
        rings += ring;
        strips += strip;
        areas += area;
    }
    let pulse_support = unit((areas - 1.9) / 1.8);
    let plateau_support = unit((strips - 0.65) / 1.65);
    1.0 - unit((rings - 1.6) / 3.2) * (1.0 - plateau_support.max(pulse_support))
}

// A narrow highlight may persist for many lines without ever widening.
// Protect the measured RF pulse and the tail of its phase correction.
// Count distinct neighboring lines, never multiple peaks on one line.
fn protect_narrow_tracks(f: &[f32], peaks: &[usize], strength: &mut [f32],
                         tails: &mut Vec<(usize, f32)>) {
    use super::s5::avg;
    let tracks: Vec<usize> = peaks.iter().copied().filter(|&p| {
        p >= 80 && p + 176 < f.len()
            && f[p+6] > 5.52 && f[p+6] - f[p-6] > 1.08
            && (avg(f, p+7, 9) > 5.15
                || avg(f, p+5, 9) > 5.15 || avg(f, p+9, 9) > 5.15)
            && avg(f, p+17, 14) < 4.92
            && avg(f, p+55, 24) < 4.46
            && (3.85..4.85).contains(&avg(f, p-27, 24))
    }).collect();
    if tracks.len() < 3 { return; }
    let evidence = profiles(f, peaks);
    for &p in &tracks {
        let mut count = 0;
        for row in [-3isize, -2, -1, 1, 2, 3] {
            let Some(center) = p.checked_add_signed(row * LINE as isize) else { continue; };
            let radius = 6 + 6 * row.unsigned_abs();
            let j = tracks.partition_point(|&x| x < center.saturating_sub(radius));
            if tracks.get(j).is_some_and(|&x| x <= center + radius) { count += 1; }
            if count == 2 { break; }
        }
        if count < 2 { continue; }
        let gain = track_gain(&evidence, p);
        preserve_track(strength, p, gain);
        // Keep the peak intact. Require repeated post-peak oscillations
        // and reject another strong transition inside the tail window.
        if gain > 0.5 {
            let j = peaks.partition_point(|&x| x <= p + 20);
            if !peaks.get(j).is_some_and(|&x| x <= p + 76) {
                let echo = tail_support(f, &tracks, p);
                if echo > 0.0 { tails.push((p, echo)); }
            }
        }
        // FM can briefly collapse on a steep edge. Bridge one missing
        // detection only between aligned pulses, and only if a collapse
        // is actually present. Keep the samples from this line.
        let center = p + 2 * LINE;
        let j = tracks.partition_point(|&x| x < center - 18);
        if let Some(&next) = tracks.get(j).filter(|&&x| x <= center + 18) {
            let mid = p + (next - p) / 2;
            if avg(f, mid+6, 6) < 2.65 && avg(f, mid-24, 20) > 3.85
                && (3.85..4.50).contains(&avg(f, mid+55, 24)) {
                preserve_track(strength, mid, track_gain(&evidence, mid));
            }
        }
    }
}

fn tail_support(f: &[f32], tracks: &[usize], p: usize) -> f32 {
    use super::s5::avg;
    let mut support = 0.0;
    for row in -3isize..=3 {
        let Some(center) = p.checked_add_signed(row * LINE as isize) else { continue; };
        let radius = 6 + 6 * row.unsigned_abs();
        let j = tracks.partition_point(|&x| x < center.saturating_sub(radius));
        let Some(&q) = tracks.get(j).filter(|&&x| x <= center + radius) else { continue; };
        let dip = avg(f, q+36, 6);
        let lobes = (avg(f, q+27, 6) + avg(f, q+46, 6)) * 0.5;
        support += unit((lobes - dip - 0.045) * 8.0) * unit((4.12 - avg(f, q+16, 8)) * 5.0);
    }
    unit((support - 1.5) / 2.0)
}

fn preserve_track(strength: &mut [f32], p: usize, gain: f32) {
    for (j, v) in strength[p-80..=p+176].iter_mut().enumerate() {
        *v = (*v).max(2.0 * gain * unit(j.min(256-j) as f32 / 64.0));
    }
}

// A thin rim can separate two different dark levels. In that case the
// rebound alone is ambiguous. Follow a single slope over nine PAL lines
// and require a persistent background step, unlike a repeated echo.
fn protect_rims(f: &[f32], peaks: &[usize], strength: &mut [f32]) {
    use super::s5::avg;
    let candidates: Vec<_> = peaks.iter().copied().filter(|&p| {
        if p < 64 || p + 96 >= f.len() || f[p+6] < 5.28
            || f[p+6] - f[p-6] < 1.03 || avg(f, p+6, 9) < 5.04 {
            return false;
        }
        let before = avg(f, p-27, 24);
        let after = avg(f, p+55, 24);
        (3.98..4.38).contains(&before) && (3.78..4.22).contains(&after)
            && before - after > -0.09 && avg(f, p+17, 14) < 4.65
    }).collect();
    if candidates.len() < 5 { return; }
    for &p in &candidates {
        let mut support = 0.0f32;
        for slope in -7isize..=7 {
            let mut sides = [0usize; 2];
            let mut score = 0.0;
            for row in -4isize..=4 {
                let Some(center) = p.checked_add_signed(row * (LINE as isize + slope))
                    else { continue; };
                let j = candidates.partition_point(|&x| x < center.saturating_sub(5));
                let Some(&q) = candidates.get(j).filter(|&&x| x <= center + 5)
                    else { continue; };
                let step = avg(f, q-27, 24) - avg(f, q+55, 24);
                score += unit((step - 0.025) * 20.0);
                if row != 0 { sides[usize::from(row > 0)] += 1; }
            }
            // A noisy line can lose the step but still carry a strong
            // pulse. It contributes no vote. Require a coherent run on
            // both sides, or all four neighbors at the end of a run.
            let both = sides[0] > 0 && sides[1] > 0;
            let endpoint = sides.contains(&4) && score >= 3.85;
            if both || endpoint {
                support = support.max(unit(score - 3.0));
                if support >= 1.0 { break; }
            }
        }
        // Restore only the measured local pulse. Do not copy RF across
        // lines or disable the existing correction along the entire tail.
        if support > 0.0 {
            for (j, v) in strength[p-52..=p+76].iter_mut().enumerate() {
                *v = (*v).max(2.0 * support * unit(j.min(128-j) as f32 / 40.0));
            }
        }
    }
}

// A sustained bright band with a deep falling edge can be mistaken
// for an isolated overshoot. Guard its leading edge only when the
// plateau and the subsequent carrier dip recur on neighboring lines.
fn protect_bright_bands(f: &[f32], peaks: &[usize], strength: &mut [f32]) {
    use super::s5::avg;
    let bands: Vec<_> = peaks.iter().copied().filter(|&p| {
        if p < 64 || p + 80 >= f.len() || f[p+6] <= f[p-6]
            || avg(f, p-7, 8) > 4.12 || avg(f, p+16, 10) < 4.66
            || avg(f, p+31, 14) < 4.58 { return false; }
        if (43..=66).step_by(3).any(|j| avg(f, p+j, 7) < 3.65) {
            return true;
        }
        // A curved band may widen across scan lines. Accept a later
        // falling edge only while the original bright plateau continues.
        // Leave the protected leading-edge window unchanged.
        if p + 120 >= f.len() || avg(f, p+48, 18) < 4.32 {
            return false;
        }
        if (67..=73).step_by(3).any(|j| avg(f, p+j, 7) < 3.58) {
            return true;
        }
        (63..=75).step_by(3).any(|j| avg(f, p+j, 9) >= 4.30)
            && (76..=116).step_by(3).any(|j| avg(f, p+j, 7) < 3.58)
    }).collect();
    if bands.len() < 4 { return; }
    for &p in &bands {
        let mut count = 0;
        for row in [-3isize, -2, -1, 1, 2, 3] {
            let Some(center) = p.checked_add_signed(row * LINE as isize) else { continue; };
            let radius = 11 + 5 * row.unsigned_abs();
            let j = bands.partition_point(|&x| x < center.saturating_sub(radius));
            if bands.get(j).is_some_and(|&x| x <= center + radius) { count += 1; }
        }
        let gain = unit((count as f32 - 2.0) * 0.5);
        if gain > 0.0 {
            for (j, v) in strength[p-56..=p+64].iter_mut().enumerate() {
                *v = (*v).max(2.0 * gain * unit(j.min(120-j) as f32 / 36.0));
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
    protect_crossings(f, &peaks, &mut strength);
    protect_rims(f, &peaks, &mut strength);
    protect_bright_bands(f, &peaks, &mut strength);
    let mut tails = Vec::new();
    protect_narrow_tracks(f, &peaks, &mut strength, &mut tails);
    Protection { strength, tails, corrections: Vec::new() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_crossing_requires_local_pulse_and_two_sided_support() {
        let mut f = vec![4.15; 15 * LINE];
        let p = 7 * LINE + 1200;
        let stride = LINE - 5;
        let add = |f: &mut [f32], x: usize| {
            f[x+3..x+12].fill(5.8);
            f[x+6] = 6.1;
            f[x+12..x+28].fill(5.0);
        };
        add(&mut f, p - 2*stride);
        add(&mut f, p - 3*stride);
        f[p+3..p+12].fill(5.8);
        f[p+6] = 6.1;
        assert_eq!(analyze(&f).strength[p], 0.0);
        add(&mut f, p + 3*stride);
        add(&mut f, p + 4*stride);
        assert_eq!(analyze(&f).strength[p], 2.0);
        f[p+3..p+12].fill(4.15);
        assert_eq!(analyze(&f).strength[p], 0.0);
    }

    #[test]
    fn intermediate_widths_keep_integrated_carrier_support() {
        let p = 7 * LINE;
        let mut profiles: Vec<_> = (1..=13).map(|row| Profile {
            pos: row * LINE, ringing: 1.0, wide: 0.0, area: 0.0,
        }).collect();
        assert_eq!(track_gain(&profiles, p), 0.0);
        for v in &mut profiles { v.area = 0.22; }
        let partial = track_gain(&profiles, p);
        assert!(partial > 0.0 && partial < 1.0);
        for v in &mut profiles { v.area = 0.4; }
        assert_eq!(track_gain(&profiles, p), 1.0);
    }

    #[test]
    fn narrow_highlight_with_undershoot_returns_to_background() {
        let mut f = vec![4.20; 15 * LINE];
        let p = 7 * LINE + 1200;
        for row in 1..14 {
            let x = row * LINE + 1200;
            f[x+3..x+12].fill(5.55);
            f[x+6] = 6.05;
            f[x+12..x+20].fill(3.55);
            f[x+22..x+32].fill(4.26);
        }
        assert_eq!(analyze(&f).strength[p], 2.0);
    }

    #[test]
    fn residual_tail_requires_repetition_and_preserves_peak() {
        let mut f = vec![4.20; 15 * LINE];
        let p = 7 * LINE + 1200;
        for row in 1..14 {
            let x = row * LINE + 1200;
            f[x+3..x+12].fill(5.55);
            f[x+6] = 6.05;
            f[x+12..x+20].fill(3.55);
        }
        f[p+33..p+39].fill(3.88);
        assert!(analyze(&f).tails.is_empty());
        for row in 1..14 {
            let x = row * LINE + 1200;
            f[x+33..x+39].fill(3.88);
        }
        let mut guard = analyze(&f);
        guard.prepare_tails(&vec![0.0; f.len()], &vec![5000.0; f.len()]);
        let input = vec![0.0; f.len()];
        let mut out = [0.0; 90];
        guard.restore(&input, &mut out, p);
        assert_eq!(&out[..12], &[0.0; 12]);
        assert!(out[34].abs() > 0.01);
        let mut split = [0.0; 90];
        guard.restore(&input, &mut split[..32], p);
        guard.restore(&input, &mut split[32..], p+32);
        assert_eq!(out, split);
    }

    #[test]
    fn ambiguous_dark_return_keeps_its_own_samples_through_the_tail() {
        let mut f = vec![4.16; LINE * 11];
        for row in 1..10 {
            let x = row * (LINE - 2) + 1100;
            f[x+3..x+12].fill(5.42);
            f[x+6] = 5.53;
            f[x+23..x+35].fill(4.65);
        }
        let p = 5 * (LINE - 2) + 1100;
        let mut protection = Protection { strength: vec![0.0; f.len()], ..Default::default() };
        protection.strength[p] = 2.0;
        protection.limit_uncertain_edges(&f);
        let mut input = vec![0.0; f.len()];
        input[p+68] = 0.125;
        let mut output = [0.25; 180];
        protection.restore(&input, &mut output, p);
        assert_eq!(&output[40..110], &input[p+40..p+110]);
        assert!(output[136] > 0.0 && output[136] < 0.25);
        assert_eq!(output[160], 0.25);
    }

    #[test]
    fn weak_edges_retain_raw_rf_but_supported_overshoots_are_corrected() {
        let mut f = vec![4.10; LINE * 11];
        let p = 5 * LINE + 1100;
        for row in 1..10 {
            let x = row * LINE + 1100;
            f[x+3..x+12].fill(5.15);
            f[x+6] = 5.22;
            f[x+12..x+100].fill(4.78);
        }
        let mut protection = Protection { strength: vec![0.0; f.len()], ..Default::default() };
        protection.limit_uncertain_edges(&f);
        assert_eq!(protection.strength[p], 2.0);
        for row in 1..10 {
            let x = row * LINE + 1100;
            f[x+3..x+12].fill(6.10);
            f[x+6] = 6.15;
        }
        protection.strength.fill(0.0);
        protection.limit_uncertain_edges(&f);
        assert_eq!(protection.strength[p], 0.0);
    }

    #[test]
    fn curved_band_tracks_width_without_following_a_detached_dip() {
        let mut f = vec![4.15; 13 * LINE];
        let mut peaks = Vec::new();
        for row in 1usize..12 {
            let x = row * LINE + 1100 + row.abs_diff(6) * 5;
            peaks.push(x);
            f[x-12..x].fill(3.92);
            f[x+3..x+12].fill(6.0);
            f[x+12..x+58].fill(4.82);
            let end = x + 76 + row.abs_diff(6) * 5;
            f[end..end+12].fill(3.40);
        }
        let mut strength = vec![0.0; f.len()];
        protect_bright_bands(&f, &peaks, &mut strength);
        assert!(peaks.iter().all(|&x| strength[x] == 0.0));
        for (i, &x) in peaks.iter().enumerate() {
            f[x+58..x+76+i.abs_diff(5)*5].fill(4.72);
        }
        protect_bright_bands(&f, &peaks, &mut strength);
        for &x in &peaks[2..9] {
            assert_eq!(strength[x], 2.0);
            assert_eq!(strength[x+64], 0.0);
        }
    }

    #[test]
    fn bright_band_requires_a_repeated_falling_edge() {
        let mut f = vec![4.15; 11 * LINE];
        let p = 5 * LINE + 1100;
        let mut peaks = Vec::new();
        let mut strength = vec![0.0; f.len()];
        for row in 1..10 {
            let x = row * LINE + 1100;
            peaks.push(x);
            f[x-12..x].fill(3.75);
            f[x+3..x+12].fill(6.0);
            f[x+12..x+43].fill(4.85);
        }
        f[p+48..p+60].fill(3.32);
        protect_bright_bands(&f, &peaks, &mut strength);
        assert_eq!(strength[p], 0.0);
        for &x in &peaks { f[x+48..x+60].fill(3.32); }
        protect_bright_bands(&f, &peaks, &mut strength);
        assert_eq!(strength[p], 2.0);
        assert_eq!(strength[p+64], 0.0);
    }

    #[test]
    fn sloping_rim_requires_a_persistent_step_and_a_local_pulse() {
        let mut f = vec![4.16; 15 * LINE];
        let stride = LINE - 3;
        let p = 7 * stride + 1200;
        for row in 1..14 {
            let x = row * stride + 1200;
            f[x+3..x+12].fill(5.58);
            f[x+6] = 5.95;
            f[x+12..x+20].fill(3.78);
            f[x+22..x+32].fill(4.62);
        }
        f[p+43..p+67].fill(4.01);
        assert_eq!(analyze(&f).strength[p], 0.0);
        for row in 1..14 {
            let x = row * stride + 1200;
            f[x+43..x+67].fill(4.01);
        }
        assert_eq!(analyze(&f).strength[p], 2.0);
        // A missing background step alone must not punch a hole.
        f[p+43..p+67].fill(4.17);
        assert_eq!(analyze(&f).strength[p], 2.0);
        f[p..p+40].fill(4.16);
        assert_eq!(analyze(&f).strength[p], 0.0);
    }

    #[test]
    fn recurrent_ringing_does_not_restore_the_raw_echo() {
        let mut f = vec![4.15; 15 * LINE];
        let p = 7 * LINE + 1200;
        for row in 1..14 {
            let x = row * LINE + 1200;
            f[x+3..x+12].fill(5.55);
            f[x+6] = 6.05;
            f[x+12..x+20].fill(3.65);
            f[x+22..x+32].fill(4.55);
        }
        assert_eq!(analyze(&f).strength[p], 0.0);
        for x in [p + 4*LINE, p + 5*LINE, p + 6*LINE] {
            f[x+10..x+26].fill(5.05);
        }
        assert_eq!(analyze(&f).strength[p], 2.0);
    }

    #[test]
    fn bridge_only_a_confirmed_fm_collapse() {
        let mut f = vec![4.15; 11 * LINE];
        let p = 5 * LINE + 1100;
        for x in [p - 2*LINE, p - LINE, p + LINE, p + 2*LINE] {
            f[x+3..x+12].fill(5.55);
            f[x+6] = 6.05;
        }
        assert_eq!(analyze(&f).strength[p], 0.0);
        f[p+3..p+11].fill(1.25);
        assert_eq!(analyze(&f).strength[p], 2.0);
    }

    #[test]
    fn narrow_tracks_need_repeated_short_pulses_on_distinct_lines() {
        let mut f = vec![4.15; 11 * LINE];
        let p = 5 * LINE + 1200;
        for (index, x) in [p, p - LINE + 5, p + LINE - 5].into_iter().enumerate() {
            f[x+3..x+12].fill(5.55);
            f[x+6] = 6.05;
            let protection = analyze(&f);
            if index < 2 {
                assert_eq!(protection.strength[p], 0.0);
            } else {
                assert_eq!(protection.strength[p], 2.0);
                assert_eq!(protection.strength[p+100], 2.0);
                assert_eq!(protection.strength[p+176], 0.0);
            }
        }
    }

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
