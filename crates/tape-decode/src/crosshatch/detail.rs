//! Edge-local protection of the PAL Extreme spatial subtraction.
use super::dsp::{index, parallel_min_len, Boundary, Shape};
use super::{valid_row, FieldMeta, Geometry};
use rayon::prelude::*;

const CORRECTION_SIGMA_Y: f64 = 1.6;
const EDGE_THRESHOLD: f32 = 450.0;
const EDGE_RAMP: f32 = 950.0;

fn scalar_convolve(src: &[f32], dst: &mut [f32], offsets: &[usize], weights: &[f32]) {
    dst.fill(0.0);
    let n=dst.len();
    for (&offset,&w) in offsets.iter().zip(weights) {
        for (d,&v) in dst.iter_mut().zip(&src[offset..offset+n]) {
            *d += v*w;
        }
    }
}

#[cfg(target_arch="x86_64")]
#[target_feature(enable="avx")]
unsafe fn avx_convolve(src: &[f32], dst: &mut [f32], offsets: &[usize], weights: &[f32]) {
    use std::arch::x86_64::*;
    let n=dst.len();
    let mut x=0;
    while n-x>=32 {
        let mut a=_mm256_setzero_ps();let mut b=a;let mut c=a;let mut d=a;
        for (&offset,&weight) in offsets.iter().zip(weights) {
            let p=src.as_ptr().add(offset+x);
            let k=_mm256_set1_ps(weight);
            a=_mm256_add_ps(a,_mm256_mul_ps(_mm256_loadu_ps(p),k));
            b=_mm256_add_ps(b,_mm256_mul_ps(_mm256_loadu_ps(p.add(8)),k));
            c=_mm256_add_ps(c,_mm256_mul_ps(_mm256_loadu_ps(p.add(16)),k));
            d=_mm256_add_ps(d,_mm256_mul_ps(_mm256_loadu_ps(p.add(24)),k));
        }
        let p=dst.as_mut_ptr().add(x);
        _mm256_storeu_ps(p,a);_mm256_storeu_ps(p.add(8),b);
        _mm256_storeu_ps(p.add(16),c);_mm256_storeu_ps(p.add(24),d);
        x+=32;
    }
    while n-x>=8 {
        let mut a=_mm256_setzero_ps();
        for (&offset,&weight) in offsets.iter().zip(weights) {
            let k=_mm256_set1_ps(weight);
            a=_mm256_add_ps(a,_mm256_mul_ps(_mm256_loadu_ps(src.as_ptr().add(offset+x)),k));
        }
        _mm256_storeu_ps(dst.as_mut_ptr().add(x),a);
        x+=8;
    }
    for i in x..n {
        let mut v=0.0;
        for (&offset,&weight) in offsets.iter().zip(weights) {v+=src[offset+i]*weight;}
        dst[i]=v;
    }
}

pub(super) fn convolve(src: &[f32], dst: &mut [f32], offsets: &[usize], weights: &[f32]) {
    assert_eq!(offsets.len(),weights.len());
    assert!(dst.len()<=src.len()&&offsets.iter().all(|&o|o<=src.len()-dst.len()));
    #[cfg(target_arch="x86_64")]
    if std::arch::is_x86_feature_detected!("avx") {
        // Bounds are checked above. Keep separate multiply/add and the same
        // tap order on every lane, including the scalar tail.
        unsafe {avx_convolve(src,dst,offsets,weights);}
        return;
    }
    scalar_convolve(src,dst,offsets,weights);
}

/// Finite, normalized Gaussian FIR in the sample domain.
fn gaussian_reflect(a: &[f32], s: Shape, sigma: f64, vertical: bool) -> Vec<f32> {
    assert_eq!(a.len(), s.len());
    let radius = (4.0 * sigma + 0.5) as isize;
    let weights: Vec<f64> = (-radius..=radius)
        .map(|j| (-0.5 * (j as f64 / sigma).powi(2)).exp())
        .collect();
    let sum: f64 = weights.iter().sum();
    let weights: Vec<f32> = weights.into_iter().map(|w| (w / sum) as f32).collect();
    let mut out = vec![0.0; s.len()];
    let rows=parallel_min_len().max(8);
    if vertical {
        out.par_chunks_mut(s.w)
            .with_min_len(rows)
            .enumerate()
            .for_each_init(||vec![0;weights.len()], |offsets,(r,dst)| {
                for (o,j) in offsets.iter_mut().zip(-radius..=radius) {
                    *o=index(r as isize+j,s.h,Boundary::Reflect)*s.w;
                }
                convolve(a,dst,offsets,&weights);
            });
    } else {
        let r = radius as usize;
        let left: Vec<_> = (-radius..0)
            .map(|j| index(j, s.w, Boundary::Reflect))
            .collect();
        let right: Vec<_> = (0..radius)
            .map(|j| index(s.w as isize + j, s.w, Boundary::Reflect))
            .collect();
        let offsets:Vec<_>=(0..weights.len()).collect();
        out.par_chunks_mut(s.w)
            .with_min_len(rows)
            .zip(a.par_chunks(s.w).with_min_len(rows))
            .for_each_init(
                || vec![0.0_f32; s.w + 2 * r],
                |padded, (dst, row)| {
                    for (v, &i) in padded[..r].iter_mut().zip(&left) {*v = row[i];}
                    padded[r..r + s.w].copy_from_slice(row);
                    for (v, &i) in padded[r + s.w..].iter_mut().zip(&right) {*v = row[i];}
                    convolve(padded,dst,&offsets,&weights);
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
        .with_min_len(parallel_min_len().max(8*s.w))
        .map(|&v| v as f32)
        .collect();
    edge_gate32(&clean,s)
}
fn edge_gate32(clean:&[f32],s:Shape)->Vec<f32>{
    let smooth_luma=blur(clean,s,1.4,2.0);
    let mut horizontal_max = vec![0.0_f32; s.len()];
    horizontal_max
        .par_chunks_mut(s.w)
        .with_min_len(parallel_min_len().max(8))
        .zip(smooth_luma.par_chunks(s.w).with_min_len(parallel_min_len().max(8)))
        .for_each_init(
            || vec![0.0_f32; s.w],
            |gradient, (dst, row)| {
                // Interior derivatives have a fixed divisor of two. Use
                // exact multiplication by 0.5 and fixed five-sample maxima.
                if s.w>=5 {
                    gradient[0]=(row[1]-row[0]).abs();
                    gradient[s.w-1]=(row[s.w-1]-row[s.w-2]).abs();
                    for (v,w) in gradient[1..s.w-1].iter_mut().zip(row.windows(3)) {
                        *v=((w[2]-w[0])*0.5).abs();
                    }
                    for (v,w) in dst[2..s.w-2].iter_mut().zip(gradient.windows(5)) {
                        *v=w[0].max(w[1]).max(w[2]).max(w[3]).max(w[4]);
                    }
                    for x in [0,1,s.w-2,s.w-1] {
                        let l=x.saturating_sub(2);let h=(x+2).min(s.w-1);
                        dst[x]=gradient[l..=h].iter().copied().fold(0.0,f32::max);
                    }
                } else {
                    for (x,v) in gradient.iter_mut().enumerate(){
                        let l=x.saturating_sub(1);let h=(x+1).min(s.w-1);
                        *v=((row[h]-row[l])/(h-l).max(1) as f32).abs();
                    }
                    for (x,v) in dst.iter_mut().enumerate(){
                        let l=x.saturating_sub(2);let h=(x+2).min(s.w-1);
                        *v=gradient[l..=h].iter().copied().fold(0.0,f32::max);
                    }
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
        .with_min_len(parallel_min_len().max(8*s.w))
        .zip(spatial.par_iter().with_min_len(parallel_min_len().max(8*s.w)))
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
        .with_min_len(parallel_min_len().max(8))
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

pub(super) fn protect_spatial_edges32(
    base: &[f32],
    spatial: &mut [f32],
    meta: &FieldMeta,
    g: &Geometry,
) {
    let s = g.shape();
    let correction: Vec<f32> = base
        .par_iter()
        .with_min_len(parallel_min_len().max(8*s.w))
        .zip(spatial.par_iter().with_min_len(parallel_min_len().max(8*s.w)))
        .map(|(&b, &v)| b - v)
        .collect();
    if correction.iter().all(|&v| v == 0.0) {
        return;
    }
    let low = gaussian_reflect(&correction, s, CORRECTION_SIGMA_Y, true);
    drop(correction);
    let gate = edge_gate32(spatial, s);
    let (top, bottom) = g.bounds();
    spatial
        .par_chunks_mut(s.w)
        .with_min_len(parallel_min_len().max(8))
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
                    dst[x] += (low[start + x] * gate[start + x]) as f32;
                }
            }
        });
}

#[cfg(test)]
mod reference {
    use super::{index,parallel_min_len,Boundary,Shape,valid_row,FieldMeta,Geometry,CORRECTION_SIGMA_Y,EDGE_THRESHOLD,EDGE_RAMP};
    use rayon::prelude::*;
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

}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crosshatch::{dsp, System};

    fn test_scene(g:&Geometry) -> (Vec<f64>,Vec<f64>,FieldMeta) {
        let s=g.shape();
        let spatial:Vec<f64>=(0..s.len()).map(|i|{
            let x=i%s.w;let r=i/s.w;
            let edge=if (x/91+r/37)%2==0{14_000.0}else{34_000.0};
            edge+(i*137%1_000) as f64
        }).collect();
        let base=spatial.iter().enumerate().map(|(i,&v)|{
            if i%17==0 {v} else {v+(i*31%6000) as f64-3000.0}
        }).collect();
        let mut m=FieldMeta::default();
        m.dropouts.field_line.extend([120,121,240]);
        (base,spatial,m)
    }

    #[test]
    fn optimized_edge_protection_matches_reference_exactly() {
        let g=geometry();let (base,spatial,m)=test_scene(&g);
        let mut expected=spatial.clone();let mut actual=spatial;
        reference::protect_spatial_edges(&base,&mut expected,&m,&g);
        protect_spatial_edges(&base,&mut actual,&m,&g);
        assert_eq!(expected,actual);
    }

    #[test]
    #[ignore = "Release-mode throughput measurement"]
    fn performance_reference_detail() {
        let g=geometry();let (base,spatial,m)=test_scene(&g);
        let pool=rayon::ThreadPoolBuilder::new().num_threads(8).build().unwrap();
        pool.install(||{
            let mut timings=Vec::new();
            for old in [true,false] {
                let mut times=Vec::new();
                for i in 0..21 {
                    let mut out=spatial.clone();
                    let t=std::time::Instant::now();
                    if old {reference::protect_spatial_edges(&base,&mut out,&m,&g);}
                    else {protect_spatial_edges(&base,&mut out,&m,&g);}
                    std::hint::black_box(out);
                    if i>0 {times.push(t.elapsed().as_secs_f64()*1000.0);}
                }
                times.sort_by(f64::total_cmp);timings.push(times[times.len()/2]);
            }
            eprintln!("Edge protection median: reference {:.3} ms, optimized {:.3} ms, {:.2}x",timings[0],timings[1],timings[0]/timings[1]);
        });
    }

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
