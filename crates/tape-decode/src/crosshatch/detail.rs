//! Edge-local protection of the PAL Extreme spatial subtraction.
use super::dsp::{index, parallel_min_len, Boundary, Shape};
use super::{valid_row, FieldMeta, Geometry};
use rayon::prelude::*;

const CORRECTION_SIGMA_Y: f64 = 1.6;
const EDGE_THRESHOLD: f32 = 450.0;
const EDGE_RAMP: f32 = 950.0;

/// Finite, normalized Gaussian FIR in the sample domain. Keep field-sized
/// scratch buffers in f32; only the scalar coefficient design uses f64.
fn gaussian_reflect(a: &[f32], s: Shape, sigma: f64, vertical: bool) -> Vec<f32> {
    assert_eq!(a.len(), s.len());
    let radius = (4.0 * sigma + 0.5) as isize;
    let weights: Vec<f64> = (-radius..=radius)
        .map(|j| (-0.5 * (j as f64 / sigma).powi(2)).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    let weights: Vec<f32> = weights.into_iter().map(|w| (w / sum) as f32).collect();
    let mut out = vec![0.0; s.len()];
    if vertical {
        out.par_chunks_mut(s.w)
            .with_min_len(parallel_min_len())
            .enumerate()
            .for_each(|(r, dst)| {
                for (j, &w) in (-radius..=radius).zip(&weights) {
                    let y = index(r as isize + j, s.h, Boundary::Reflect) * s.w;
                    for (d, &v) in dst.iter_mut().zip(&a[y..y + s.w]) {
                        *d += v * w;
                    }
                }
            });
    } else {
        let r = radius as usize;
        let left: Vec<_> = (-radius..0)
            .map(|j| index(j, s.w, Boundary::Reflect))
            .collect();
        let right: Vec<_> = (0..radius)
            .map(|j| index(s.w as isize + j, s.w, Boundary::Reflect))
            .collect();
        out.par_chunks_mut(s.w)
            .with_min_len(parallel_min_len())
            .zip(a.par_chunks(s.w).with_min_len(parallel_min_len()))
            .for_each_init(
                || vec![0.0_f32; s.w + 2 * r],
                |padded, (dst, row)| {
                    for (v, &i) in padded[..r].iter_mut().zip(&left) {
                        *v = row[i];
                    }
                    padded[r..r + s.w].copy_from_slice(row);
                    for (v, &i) in padded[r + s.w..].iter_mut().zip(&right) {
                        *v = row[i];
                    }
                    for (j, &w) in weights.iter().enumerate() {
                        for (d, &v) in dst.iter_mut().zip(&padded[j..j + s.w]) {
                            *d += v * w;
                        }
                    }
                },
            );
    }
    out
}

fn blur(a: &[f32], s: Shape, sy: f64, sx: f64) -> Vec<f32> {
    gaussian_reflect(&gaussian_reflect(a, s, sy, true), s, sx, false)
}

/// Use the already corrected picture to detect resolved vertical edges.
/// A 3x5 maximum filter extends the gate over both sides of each edge.
fn edge_gate(spatial: &[f64], s: Shape) -> Vec<f32> {
    let clean: Vec<f32> = spatial
        .par_iter()
        .with_min_len(parallel_min_len())
        .map(|&v| v as f32)
        .collect();
    let smooth_luma = blur(&clean, s, 1.4, 2.0);
    drop(clean);
    let mut horizontal_max = vec![0.0_f32; s.len()];
    horizontal_max
        .par_chunks_mut(s.w)
        .with_min_len(parallel_min_len())
        .zip(smooth_luma.par_chunks(s.w).with_min_len(parallel_min_len()))
        .for_each_init(
            || vec![0.0_f32; s.w],
            |gradient, (dst, row)| {
                for (x, v) in gradient.iter_mut().enumerate() {
                    let l = x.saturating_sub(1);
                    let h = (x + 1).min(s.w - 1);
                    *v = ((row[h] - row[l]) / (h - l).max(1) as f32).abs();
                }
                for (x, v) in dst.iter_mut().enumerate() {
                    let l = x.saturating_sub(2);
                    let h = (x + 2).min(s.w - 1);
                    *v = gradient[l..=h].iter().copied().fold(0.0, f32::max);
                }
            },
        );
    drop(smooth_luma);
    let mut gate = vec![0.0_f32; s.len()];
    gate.par_chunks_mut(s.w)
        .with_min_len(parallel_min_len())
        .enumerate()
        .for_each(|(r, dst)| {
            let l = r.saturating_sub(1);
            let h = (r + 1).min(s.h - 1);
            for y in l..=h {
                for (v, &g) in dst.iter_mut().zip(&horizontal_max[y * s.w..(y + 1) * s.w]) {
                    *v = (*v).max(g);
                }
            }
            for v in dst {
                let t = ((*v - EDGE_THRESHOLD) / EDGE_RAMP).clamp(0.0, 1.0);
                *v = t * t * (3.0 - 2.0 * t);
            }
        });
    blur(&gate, s, 0.65, 1.75)
}

/// Retain the low vertical-frequency component of the spatially removed
/// signal only at resolved luma edges. The PAL quarter- and half-cycle
/// line modes are strongly attenuated in the add-back path. Never write
/// into blanking, inactive rows or protected dropouts.
pub(super) fn protect_spatial_edges(
    base: &[f64],
    spatial: &mut [f64],
    meta: &FieldMeta,
    g: &Geometry,
) {
    let s = g.shape();
    let correction: Vec<f32> = base
        .par_iter()
        .with_min_len(parallel_min_len())
        .zip(spatial.par_iter().with_min_len(parallel_min_len()))
        .map(|(&b, &v)| (b - v) as f32)
        .collect();
    if correction.iter().all(|&v| v == 0.0) {
        return;
    }
    let low = gaussian_reflect(&correction, s, CORRECTION_SIGMA_Y, true);
    drop(correction);
    let gate = edge_gate(spatial, s);
    let (top, bottom) = g.bounds();
    spatial
        .par_chunks_mut(s.w)
        .with_min_len(parallel_min_len())
        .enumerate()
        .skip(top)
        .take(bottom - top)
        .for_each(|(r, dst)| {
            if !valid_row(meta, r) {
                return;
            }
            let start = r * s.w;
            for x in g.x0 + 1..g.x1 {
                // Do not leak a neighboring row's correction into a pixel
                // which the spatial stage left untouched.
                if base[start + x] != dst[x] {
                    dst[x] += (low[start + x] * gate[start + x]) as f64;
                }
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crosshatch::{dsp, System};

    #[test]
    fn gaussian_matches_reference() {
        let s = Shape { h: 23, w: 41 };
        let a: Vec<f32> = (0..s.len()).map(|i| (15000 + i * 31 % 45000) as f32).collect();
        let reference: Vec<f64> = a.iter().map(|&v| v as f64).collect();
        for sigma in [0.65, 1.4, 1.6, 1.75, 2.0] {
            for vertical in [true, false] {
                let actual = gaussian_reflect(&a, s, sigma, vertical);
                let expected = dsp::gaussian(&reference, s, sigma, vertical, Boundary::Reflect);
                assert!(actual.iter().zip(expected).all(|(&a, b)| (a as f64 - b).abs() < 0.02));
            }
        }
    }

    fn geometry() -> Geometry {
        Geometry { system: System::PAL, width: 1135, height: 313, sample_rate: 17_734_375.0, x0: 185, x1: 1107 }
    }

    #[test]
    fn retains_coherent_edge_without_restoring_flat_or_protected_regions() {
        let g = geometry();
        let s = g.shape();
        let clean: Vec<f64> = (0..s.len())
            .map(|i| if i % s.w < 500 { 24_000.0 } else { 42_000.0 })
            .collect();
        let mut base: Vec<f64> = clean.iter().map(|v| v + 500.0).collect();
        base[110 * s.w + 499] = clean[110 * s.w + 499];
        let mut corrected = clean.clone();
        let mut meta = FieldMeta::default();
        meta.dropouts.field_line.push(120);
        protect_spatial_edges(&base, &mut corrected, &meta, &g);
        assert!(corrected[100 * s.w + 499] - clean[100 * s.w + 499] > 400.0);
        assert_eq!(corrected[100 * s.w + 750], clean[100 * s.w + 750]);
        assert_eq!(corrected[110 * s.w + 499], clean[110 * s.w + 499]);
        for i in 0..s.len() {
            if crate::crosshatch::gate(&g, &meta, i) == 0.0 {
                assert_eq!(corrected[i], clean[i]);
            }
        }
    }

    #[test]
    fn retains_full_strength_for_pal_line_modes() {
        let g = geometry();
        let s = g.shape();
        let clean: Vec<f64> = (0..s.len())
            .map(|i| if i % s.w < 500 { 24_000.0 } else { 42_000.0 })
            .collect();
        for (mode, limit) in [(0.25, 50.0), (0.5, 2.0)] {
            let base: Vec<f64> = clean.iter().enumerate().map(|(i, v)| {
                v + 1000.0 * (std::f64::consts::TAU * mode * (i / s.w) as f64).cos()
            }).collect();
            let mut corrected = clean.clone();
            protect_spatial_edges(&base, &mut corrected, &FieldMeta::default(), &g);
            for r in 40..290 {
                assert!((corrected[r * s.w + 499] - clean[r * s.w + 499]).abs() < limit);
            }
        }
    }
}
