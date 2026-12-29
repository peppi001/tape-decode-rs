use super::{record_peak, scalar_sample, BORDER, MARGIN};
use std::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
unsafe fn angles(yf: __m128, xf: __m128) -> __m128 {
    let y = _mm256_cvtps_pd(yf);
    let x = _mm256_cvtps_pd(xf);
    let v = |value: f64| _mm256_set1_pd(value);
    // In the normal PAL carrier band x > 0 and 1/2 <= y/x <= 3/2.
    let lo = _mm256_cmp_pd::<_CMP_GE_OQ>(y, _mm256_mul_pd(x, v(0.5)));
    let hi = _mm256_cmp_pd::<_CMP_LE_OQ>(y, _mm256_mul_pd(x, v(1.5)));
    let positive = _mm256_cmp_pd::<_CMP_GT_OQ>(x, v(0.0));
    let valid = _mm256_and_pd(_mm256_and_pd(lo, hi), positive);
    if _mm256_movemask_pd(valid) == 15 {
        // Reduce the carrier angles around pi/4, so |u| <= 1/3.
        let u = _mm256_div_pd(_mm256_sub_pd(y, x), _mm256_add_pd(y, x));
        let z = _mm256_mul_pd(u, u);
        // Degree-7 Chebyshev interpolation of atan(sqrt(z))/sqrt(z)
        // at the eight Chebyshev roots mapped to [0,1/9]. From the integral
        // of 1/(1+z*t*t) over t=0..1, interpolation error <= 2/(17*36^8).
        // Evaluate independent pairs before combining them to reduce latency.
        let pair = |a,b| _mm256_fmadd_pd(v(a),z,v(b));
        let p0 = pair(-0.3333333333005421,0.9999999999999716);
        let p1 = pair(-0.14285669143542462,0.19999999377803218);
        let p2 = pair(-0.09059199563154935,0.11109494390020327);
        let p3 = pair(-0.04571243222629021,0.07342092550138098);
        let z2 = _mm256_mul_pd(z,z);
        let p = _mm256_fmadd_pd(_mm256_fmadd_pd(p3,z2,p2),
            _mm256_mul_pd(z2,z2), _mm256_fmadd_pd(p1,z2,p0));
        let angle = _mm256_fmadd_pd(p, u, v(std::f64::consts::FRAC_PI_4));
        let rounded = _mm256_cvtpd_ps(angle);
        let diff = _mm256_andnot_pd(v(-0.0), _mm256_sub_pd(angle, _mm256_cvtps_pd(rounded)));
        // Angles lie in [0.4636, 0.9828]. The half-ULP changes at 0.5.
        // Leave a margin for the series remainder and arithmetic rounding.
        let half = _mm256_blendv_pd(
            v(1.0 / 67108864.0), v(1.0 / 33554432.0),
            _mm256_cmp_pd::<_CMP_GE_OQ>(angle, v(0.5)),
        );
        let safe = _mm256_cmp_pd::<_CMP_LT_OQ>(diff, _mm256_sub_pd(half, v(2e-12)));
        if _mm256_movemask_pd(safe) == 15 {
            return rounded;
        }
        // Re-evaluate the entire group at rounding boundaries, including
        // the original scalar fallback decision used by the V5.1 path.
        if let Some(result) = unsafe { reference_angles(u,z,half) } {
            return result;
        }
    }
    // Preserve the host library's quadrant, signed-zero and exceptional cases.
    let mut ys = [0.0_f32; 4];
    let mut xs = [0.0_f32; 4];
    unsafe {
        _mm_storeu_ps(ys.as_mut_ptr(), yf);
        _mm_storeu_ps(xs.as_mut_ptr(), xf);
    }
    for i in 0..4 {
        ys[i] = ys[i].atan2(xs[i]);
    }
    unsafe { _mm_loadu_ps(ys.as_ptr()) }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn reference_angles(u: __m256d, z: __m256d, half: __m256d) -> Option<__m128> {
    let v = |x| _mm256_set1_pd(x);
    let mut p = v(-1.0 / 23.0);
    macro_rules! step {
        ($c:expr) => { p = _mm256_fmadd_pd(p, z, v($c)); };
    }
    step!(1.0 / 21.0);
    step!(-1.0 / 19.0);
    step!(1.0 / 17.0);
    step!(-1.0 / 15.0);
    step!(1.0 / 13.0);
    step!(-1.0 / 11.0);
    step!(1.0 / 9.0);
    step!(-1.0 / 7.0);
    step!(1.0 / 5.0);
    step!(-1.0 / 3.0);
    step!(1.0);
    let angle = _mm256_fmadd_pd(p, u, v(std::f64::consts::FRAC_PI_4));
    let rounded = _mm256_cvtpd_ps(angle);
    let diff = _mm256_andnot_pd(v(-0.0), _mm256_sub_pd(angle,_mm256_cvtps_pd(rounded)));
    let safe = _mm256_cmp_pd::<_CMP_LT_OQ>(diff, _mm256_sub_pd(half,v(1e-12)));
    (_mm256_movemask_pd(safe) == 15).then_some(rounded)
}

/// Requires AVX2 and FMA. Both slices must contain one complete RF block.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn frequency(re: &[f32], im: &[f32], out: &mut [f32], pad: usize) {
    assert_eq!(re.len(), im.len());
    assert_eq!(re.len(), out.len());
    assert!(re.len() > 2*pad+8);
    assert!(matches!(pad, 0 | MARGIN | BORDER));
    let mut i = pad+1;
    while i + 4 <= re.len()-pad {
        // Loads span i-1..=i+3 and stores span i..=i+3. Keep the two
        // products separately rounded just like the scalar decoder.
        unsafe {
            let a = _mm_loadu_ps(re.as_ptr().add(i));
            let b = _mm_loadu_ps(im.as_ptr().add(i));
            let c = _mm_loadu_ps(re.as_ptr().add(i - 1));
            let d = _mm_loadu_ps(im.as_ptr().add(i - 1));
            let y = _mm_sub_ps(_mm_mul_ps(b, c), _mm_mul_ps(a, d));
            let x = _mm_add_ps(_mm_mul_ps(a, c), _mm_mul_ps(b, d));
            let radians = angles(y, x);
            _mm_storeu_ps(out.as_mut_ptr().add(i), radians);
        }
        i += 4;
    }
    for j in i..re.len()-pad {
        out[j] = scalar_sample(re, im, j);
    }
}


// A single slope scan covers both polarities. For a negative slope
// reflect the previous value before testing whether its magnitude grew.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn collect(f: &[f32], bins: &mut [Vec<(f32,usize)>;2]) -> usize {
    assert!(f.len() > 400);
    let mut i = 151;
    let sign_bit = _mm256_set1_ps(-0.0);
    while i+8 <= f.len()-210 {
        // SAFETY: reads cover i-7 through i+13 within the checked slice.
        let slope = |j: usize| unsafe {
            _mm256_sub_ps(_mm256_loadu_ps(f.as_ptr().add(j+6)),
                          _mm256_loadu_ps(f.as_ptr().add(j-6)))
        };
        let v = slope(i);
        let h = _mm256_andnot_ps(sign_bit,v);
        let high = _mm256_cmp_ps::<_CMP_GE_OQ>(h,_mm256_set1_ps(0.78));
        if _mm256_movemask_ps(high) != 0 {
            let prev = _mm256_xor_ps(slope(i-1),_mm256_and_ps(sign_bit,v));
            let rise = _mm256_cmp_ps::<_CMP_GT_OQ>(h,prev);
            let mut mask = _mm256_movemask_ps(_mm256_and_ps(high,rise)) as u32;
            while mask != 0 {
                let j = i+mask.trailing_zeros() as usize;
                let x = f[j+6]-f[j-6];
                record_peak(f,x.signum(),j,x.abs(),&mut bins[(x > 0.0) as usize]);
                mask &= mask-1;
            }
        }
        i += 8;
    }
    i
}

// Some host libraries round the ratio to f32 before atan. Keep those
// on their native implementation in full-transform mode.
pub(super) fn compatible() -> bool {
    static CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *CHECK.get_or_init(|| {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
            return false;
        }
        let mut state = 0x54a71239_u32;
        let mut random = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / 16777216.0
        };
        for _ in 0..8192 {
            let x: [f32; 4] = std::array::from_fn(|_| 0.01 + random());
            let y: [f32; 4] = std::array::from_fn(|i| x[i]*(0.5+random()));
            let mut got = [0.0_f32; 4];
            // SAFETY: four lanes per array, both CPU features checked.
            unsafe {
                let v = angles(_mm_loadu_ps(y.as_ptr()), _mm_loadu_ps(x.as_ptr()));
                _mm_storeu_ps(got.as_mut_ptr(), v);
            }
            if (0..4).any(|i| got[i].to_bits() != y[i].atan2(x[i]).to_bits()) {
                return false;
            }
        }
        true
    })
}

#[target_feature(enable = "avx2")]
pub(super) unsafe fn windows(d: &[f32], u: &mut [f32], f: &mut [f32], pad: usize) -> usize {
    assert_eq!(d.len(), u.len());
    assert_eq!(d.len(), f.len());
    assert!(d.len() > 2*pad+16);
    assert!(matches!(pad, 0 | MARGIN | BORDER));
    let mut i = pad+4;
    while i+8 <= d.len()-pad-3 {
        // SAFETY: all loads and stores are within i-4..=i+10.
        unsafe {
            let read = |j| _mm256_loadu_ps(d.as_ptr().add(j));
            let v = |x| _mm256_set1_ps(x);
            let mut sum = read(i-3);
            for j in i-2..=i+3 { sum = _mm256_add_ps(sum, read(j)); }
            let x = _mm256_sub_ps(_mm256_mul_ps(sum,v(6.3662/7.0)),v(4.45));
            let clipped = _mm256_min_ps(v(1.4),_mm256_max_ps(v(-1.2),x));
            let y = _mm256_mul_ps(_mm256_add_ps(sum,read(i-4)),v(6.3662/8.0));
            _mm256_storeu_ps(u.as_mut_ptr().add(i),clipped);
            _mm256_storeu_ps(f.as_mut_ptr().add(i),y);
        }
        i += 8;
    }
    i
}

#[test]
fn vector_windows_and_checked_phase_match_scalar() {
    if !is_x86_feature_detected!("avx2") { return; }
    use super::N;
    let re: Vec<_> = (0..N).map(|i| (i as f32*0.68).cos()).collect();
    let im: Vec<_> = (0..N).map(|i| (i as f32*0.68).sin()).collect();
    let mut d = vec![0.0; N];
    for i in 1..N { d[i] = scalar_sample(&re,&im,i); }
    let mut u = vec![0.0; N];
    let mut f = vec![0.0; N];
    // SAFETY: AVX2 checked above, compatible also checks FMA.
    if compatible() {
        unsafe { frequency(&re,&im,&mut u,0) };
        assert!(d.iter().zip(&u).all(|(a,b)| a.to_bits()==b.to_bits()));
    }
    let end = unsafe { windows(&d,&mut u,&mut f,0) };
    for j in 4..end {
        let sum = d[j-3..=j+3].iter().sum::<f32>();
        assert_eq!(u[j], (sum*(6.3662/7.0)-4.45).clamp(-1.2,1.4));
        assert_eq!(f[j], (sum+d[j-4])*(6.3662/8.0));
    }
}


// Evaluate the two Taylor series independently in f64. For |x| <= 0.5
// the first omitted terms are below 5e-14. Convert to f32 before the
// original multiply/subtract sequence. Large angles use the host library.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn rotate(re: &[f32], im: &[f32], delta: &mut [f32], d: &[f32],
                           pulse: &[f32], mut i: usize, end: usize) -> usize {
    assert!([re.len(), im.len(), delta.len(), d.len(), pulse.len()].iter().all(|&n| n >= end));
    let v = |x: f64| _mm256_set1_pd(x);
    while i+4 <= end {
        // SAFETY: i..i+4 lies in each checked slice.
        unsafe {
            let a = _mm_loadu_ps(d.as_ptr().add(i));
            let small = _mm_cmple_ps(_mm_andnot_ps(_mm_set1_ps(-0.0),a), _mm_set1_ps(0.5));
            if _mm_movemask_ps(small) == 15 {
                let x = _mm256_cvtps_pd(a);
                let z = _mm256_mul_pd(x,x);
                let mut s = v(1.0/6227020800.0);
                let mut c = v(1.0/479001600.0);
                macro_rules! step {
                    ($s:expr, $c:expr) => {
                        s = _mm256_fmadd_pd(s,z,v($s));
                        c = _mm256_fmadd_pd(c,z,v($c));
                    };
                }
                step!(-1.0/39916800.0, -1.0/3628800.0);
                step!(1.0/362880.0, 1.0/40320.0);
                step!(-1.0/5040.0, -1.0/720.0);
                step!(1.0/120.0, 1.0/24.0);
                step!(-1.0/6.0, -0.5);
                step!(1.0, 1.0);
                let sin = _mm256_cvtpd_ps(_mm256_mul_pd(s,x));
                let cos = _mm_sub_ps(_mm256_cvtpd_ps(c), _mm_set1_ps(1.0));
                let r = _mm_mul_ps(_mm_loadu_ps(re.as_ptr().add(i)),cos);
                let q = _mm_mul_ps(_mm_loadu_ps(im.as_ptr().add(i)),sin);
                let p = delta.as_mut_ptr().add(i);
                _mm_storeu_ps(p, _mm_add_ps(_mm_loadu_ps(p),_mm_sub_ps(r,q)));
            } else {
                for j in i..i+4 {
                    let (s,c) = d[j].sin_cos();
                    delta[j] += re[j]*(c-1.0)-im[j]*s;
                }
            }
            let extra = _mm_loadu_ps(pulse.as_ptr().add(i));
            if _mm_movemask_ps(_mm_cmpneq_ps(extra, _mm_setzero_ps())) != 0 {
                for j in i..i+4 {
                    if pulse[j] != 0.0 {
                        let (s,c) = pulse[j].sin_cos();
                        delta[j] += re[j]*(c-1.0)-im[j]*s;
                    }
                }
            }
        }
        i += 4;
    }
    i
}

// Keep 32 accumulators in registers, avoiding 13 read/modify/write passes.
// Preserve the separately rounded products and sequential tap order.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn accumulate(u: &[f32], d: &mut [f32], mut i: usize, end: usize) -> usize {
    use super::{LINEAR, QUADRATIC};
    assert!(i >= 54 && end <= d.len() && end+6 <= u.len());
    while i+32 <= end {
        let mut sums = [_mm256_setzero_ps(); 4];
        for k in 0..13 {
            let p = _mm256_set1_ps(LINEAR[k]);
            let q = _mm256_set1_ps(QUADRATIC[k]);
            for (lane, sum) in sums.iter_mut().enumerate() {
                // SAFETY: offsets run from i-54 to i+31+6 inclusive.
                let v = unsafe { _mm256_loadu_ps(u.as_ptr().add(i+6-5*k+lane*8)) };
                let lin = _mm256_mul_ps(p,v);
                let quad = _mm256_mul_ps(q,_mm256_mul_ps(v,v));
                *sum = _mm256_add_ps(*sum,_mm256_add_ps(lin,quad));
            }
        }
        for (lane, sum) in sums.into_iter().enumerate() {
            // SAFETY: a full group of 32 outputs fits below end.
            unsafe { _mm256_storeu_ps(d.as_mut_ptr().add(i+lane*8),sum) };
        }
        i += 32;
    }
    i
}

#[test]
fn vector_taps_follow_scalar_order() {
    if !is_x86_feature_detected!("avx2") { return; }
    let u: Vec<_> = (0..4096).map(|i| (i as f32*0.57).sin()).collect();
    let mut expected = vec![0.0;4096];
    let mut actual = expected.clone();
    super::accumulate_scalar(&mut expected, &u, 0, 4096);
    let next = unsafe { accumulate(&u,&mut actual,100,3996) };
    assert_eq!(expected[..next],actual[..next]);
}

// Eight unguarded outputs at a time. Use separate mul/add operations and
// round to nearest even on the same s16 grid as the scalar tail.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn finish(x: &[f32], delta: &[f32], carrier: &[f32], level: f32,
                            slope: f32, out: &mut [f32]) -> anyhow::Result<usize> {
    let n = out.len();
    assert_eq!((x.len(),delta.len(),carrier.len()),(n,n,n));
    let v = |a| _mm256_set1_ps(a);
    let mut index = _mm256_setr_ps(0.,1.,2.,3.,4.,5.,6.,7.);
    let mut i = 0;
    let mut bad = _mm256_setzero_ps();
    while i+8 <= n {
        // SAFETY: the four non-overlapping slices all have n elements.
        unsafe {
            let a = _mm256_loadu_ps(carrier.as_ptr().add(i));
            let d = _mm256_loadu_ps(delta.as_ptr().add(i));
            let raw = _mm256_loadu_ps(x.as_ptr().add(i));
            let pos = _mm256_mul_ps(index, v(1.0/super::STEP as f32));
            let k = _mm256_add_ps(v(level), _mm256_mul_ps(v(slope), pos));
            let sample = _mm256_add_ps(raw, _mm256_add_ps(d, _mm256_mul_ps(k, a)));
            let magnitude = _mm256_andnot_ps(v(-0.0), sample);
            bad = _mm256_or_ps(bad, _mm256_cmp_ps::<_CMP_NLE_UQ>(magnitude, v(f32::MAX)));
            let scaled = _mm256_mul_ps(sample,v(32768.0));
            let rounded = _mm256_round_ps::<{_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC}>(scaled);
            let clipped = _mm256_max_ps(v(-32768.0),_mm256_min_ps(v(32767.0),rounded));
            _mm256_storeu_ps(out.as_mut_ptr().add(i),_mm256_mul_ps(clipped,v(1.0/32768.0)));
        }
        index = _mm256_add_ps(index,v(8.0));
        i += 8;
    }
    anyhow::ensure!(_mm256_movemask_ps(bad) == 0, "Non-finite RF sample");
    Ok(i)
}

#[test]
fn vector_finish_preserves_ties_and_clipping() {
    if !is_x86_feature_detected!("avx2") { return; }
    let x = [-2.0,-1.0,-1.5/32768.0,-0.5/32768.0,0.5/32768.0,1.5/32768.0,1.0,1.5];
    let mut out = [0.0;8];
    unsafe { finish(&x,&[0.0;8],&[0.0;8],0.,0.,&mut out).unwrap(); }
    assert_eq!(out,x.map(|v| (v*32768.0).round_ties_even().clamp(-32768.0,32767.0)/32768.0));
}

// Fold multiplication and real inverse packing into one pass. For a real
// 8192-sample tile, one 4096-point complex inverse yields the even and odd
// samples in adjacent lanes. The full-transform path stays with realfft.
use super::{C, SMALL};
const HALF: usize = SMALL/2;
pub(super) struct PackedFft {
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
    analysis: std::sync::Arc<dyn rustfft::Fft<f32>>,
    factors: Vec<C>,
}

impl PackedFft {
    pub(super) fn checked(forward: &dyn realfft::RealToComplex<f32>, reference: &dyn realfft::ComplexToReal<f32>) -> Option<Self> {
        if !is_x86_feature_detected!("avx2") { return None; }
        let fft = rustfft::FftPlanner::<f32>::new().plan_fft_inverse(HALF);
        if fft.get_outofplace_scratch_len() > reference.get_scratch_len() {
            return None;
        }
        let factors = (0..HALF/2).map(|k| {
            let angle = k as f64 * (std::f64::consts::TAU / SMALL as f64);
            C::new(angle.cos() as f32,angle.sin() as f32)
        }).collect();
        let analysis = rustfft::FftPlanner::<f32>::new().plan_fft_forward(HALF);
        if analysis.get_outofplace_scratch_len() > forward.get_scratch_len() { return None; }
        let plan = Self { fft, analysis, factors };
        // Require the same output on the installed FFT backend before use.
        let mut seed = 41_u32;
        let mut random = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed as i32 as f32) / 2147483648.0
        };
        let mut raw = (0..SMALL).map(|_| random()).collect::<Vec<_>>();
        let mut expected_bins = forward.make_output_vec();
        let mut got_bins = forward.make_output_vec();
        forward.process(&mut raw.clone(),&mut expected_bins).ok()?;
        // SAFETY: both lengths come from the same checked transform size.
        unsafe { plan.forward(&mut raw,&mut got_bins,&mut forward.make_scratch_vec()) };
        if !expected_bins.iter().zip(got_bins).all(|(a,b)|
            a.re.to_bits()==b.re.to_bits() && a.im.to_bits()==b.im.to_bits()) {
            return None;
        }
        let mut bins = || (0..=HALF).map(|i| {
            C::new(random(),if i == 0 || i == HALF { 0.0 } else { random() })
        }).collect::<Vec<_>>();
        let x = bins();
        let k = bins();
        let mut p: Vec<C> = x.iter().zip(&k).map(|(&a,&b)| a*b).collect();
        let mut expected = vec![0.0; SMALL];
        reference.process(&mut p, &mut expected).ok()?;
        let mut got = vec![0.0; SMALL];
        let mut scratch = reference.make_scratch_vec();
        // SAFETY: AVX2 and transform sizes checked above.
        unsafe { plan.apply(&x,&k,&mut p,&mut got,&mut scratch) };
        expected.iter().zip(got).all(|(a,b)| a.to_bits()==b.to_bits()).then_some(plan)
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn forward(&self, x: &mut [f32], bins: &mut [C], scratch: &mut [C]) {
        assert_eq!((x.len(),bins.len()), (SMALL,HALF+1));
        // SAFETY: each adjacent f32 pair is a single repr(C) Complex32.
        let pairs = unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr().cast::<C>(),HALF) };
        self.analysis.process_outofplace_with_scratch(pairs,&mut bins[..HALF],scratch);
        let dc = bins[0];
        bins[0] = C::new(dc.re+dc.im,0.0);
        bins[HALF] = C::new(dc.re-dc.im,0.0);
        bins[HALF/2].im = -bins[HALF/2].im;
        let reverse = |v| _mm256_castpd_ps(_mm256_permute4x64_pd::<0x1b>(_mm256_castps_pd(v)));
        let flip = _mm256_setr_ps(0.,-0.,0.,-0.,0.,-0.,0.,-0.);
        let half = _mm256_set1_ps(0.5);
        let mut i = 1;
        while i+4 <= HALF/2 {
            let j = HALF-i-3;
            // SAFETY: the two four-bin ranges are disjoint, excluding
            // DC, the middle bin, and Nyquist. Each factor is one pair.
            unsafe {
                let lo = bins.as_mut_ptr().add(i).cast::<f32>();
                let hi = bins.as_mut_ptr().add(j).cast::<f32>();
                let a = _mm256_loadu_ps(lo);
                let b = reverse(_mm256_loadu_ps(hi));
                let sum = _mm256_add_ps(a,b);
                let dif = _mm256_sub_ps(a,b);
                let base = _mm256_mul_ps(_mm256_blend_ps::<0xaa>(sum,dif),half);
                let side = _mm256_blend_ps::<0xaa>(dif,sum);
                let w = _mm256_mul_ps(_mm256_loadu_ps(self.factors.as_ptr().add(i).cast()),half);
                let rot = _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_permute_ps::<0xb1>(side),
                                  _mm256_xor_ps(_mm256_moveldup_ps(w),flip)),
                    _mm256_mul_ps(side,_mm256_movehdup_ps(w)));
                _mm256_storeu_ps(lo,_mm256_add_ps(base,rot));
                _mm256_storeu_ps(hi,reverse(_mm256_xor_ps(_mm256_sub_ps(base,rot),flip)));
            }
            i += 4;
        }
        while i < HALF/2 {
            let j = HALF-i;
            let s = bins[i]+bins[j];
            let d = bins[i]-bins[j];
            let w = self.factors[i]*0.5;
            let u = s.im*w.re-d.re*w.im;
            let v = -s.im*w.im-d.re*w.re;
            bins[i] = C::new(s.re*0.5+u,d.im*0.5+v);
            bins[j] = C::new(s.re*0.5-u,v-d.im*0.5);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn prepare(&self, x: &[C], k: &[C], p: &mut [C]) {
        assert_eq!((x.len(),k.len(),p.len()),(HALF+1,HALF+1,HALF+1));
        let dc = x[0].re*k[0].re;
        let ny = x[HALF].re*k[HALF].re;
        p[0] = C::new(dc+ny,dc-ny);
        let mid = x[HALF/2]*k[HALF/2];
        p[HALF/2] = (mid+mid).conj();
        let flip = _mm256_setr_ps(0.,-0.,0.,-0.,0.,-0.,0.,-0.);
        let reverse = |v| _mm256_castpd_ps(_mm256_permute4x64_pd::<0x1b>(_mm256_castps_pd(v)));
        // Each vector has four adjacent complex bins. Corresponding upper
        // bins run in reverse order. Multiplication stays separately rounded.
        let product = |j| unsafe {
            let a = _mm256_loadu_ps(x.as_ptr().add(j).cast());
            let b = _mm256_loadu_ps(k.as_ptr().add(j).cast());
            _mm256_addsub_ps(_mm256_mul_ps(_mm256_moveldup_ps(a),b),
                _mm256_mul_ps(_mm256_movehdup_ps(a),_mm256_permute_ps::<0xb1>(b)))
        };
        let mut i = 1;
        while i+4 <= HALF/2 {
            let j = HALF-i-3;
            // SAFETY: both ranges have four bins, lie strictly between
            // DC and Nyquist, and exclude the separately handled middle bin.
            unsafe {
                let a = product(i);
                let b = reverse(product(j));
                let sum = _mm256_add_ps(a,b);
                let dif = _mm256_sub_ps(a,b);
                let base = _mm256_blend_ps::<0xaa>(sum,dif);
                let side = _mm256_blend_ps::<0xaa>(dif,sum);
                let w = _mm256_loadu_ps(self.factors.as_ptr().add(i).cast());
                // side = [difference.re, sum.im]. Scale both lanes by
                // sine and add [sum.im, -difference.re] times cosine.
                let rot = _mm256_add_ps(
                    _mm256_mul_ps(_mm256_permute_ps::<0xb1>(side),
                                  _mm256_xor_ps(_mm256_moveldup_ps(w),flip)),
                    _mm256_mul_ps(side,_mm256_movehdup_ps(w)));
                _mm256_storeu_ps(p.as_mut_ptr().add(i).cast(), _mm256_sub_ps(base,rot));
                let mirror = _mm256_xor_ps(_mm256_add_ps(base,rot),flip);
                _mm256_storeu_ps(p.as_mut_ptr().add(j).cast(),reverse(mirror));
            }
            i += 4;
        }
        while i < HALF/2 {
            let j = HALF-i;
            let a = x[i]*k[i];
            let b = x[j]*k[j];
            let w = self.factors[i];
            let s = a+b;
            let d = a-b;
            let u = s.im*w.re + d.re*w.im;
            let v = s.im*w.im - d.re*w.re;
            p[i] = C::new(s.re-u,d.im-v);
            p[j] = C::new(s.re+u,-d.im-v);
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn apply(&self, x: &[C], k: &[C], p: &mut [C],
                               dst: &mut [f32], scratch: &mut [C]) {
        assert_eq!(dst.len(),SMALL);
        // SAFETY: Complex32 is a repr(C) pair of f32 values, and we borrow
        // the exclusive output slice for exactly HALF complex samples.
        unsafe {
            self.prepare(x,k,p);
            let out = std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<C>(),HALF);
            self.fft.process_outofplace_with_scratch(&mut p[..HALF],out,scratch);
        }
    }
}

#[test]
fn packed_transforms_match_real_fft() {
    if !is_x86_feature_detected!("avx2") { return; }
    let reference = realfft::RealFftPlanner::<f32>::new().plan_fft_inverse(SMALL);
    let forward = realfft::RealFftPlanner::<f32>::new().plan_fft_forward(SMALL);
    assert!(PackedFft::checked(&*forward,&*reference).is_some());
}

#[test]
fn carrier_angles_preserve_reference_rounding() {
    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") { return; }
    // Sweep the normal band including the exponent transition at 0.5 rad.
    for i in 0..65536 {
        let y: [f32;4] = std::array::from_fn(|j| 0.5 + (4*i+j) as f32 / 262144.0);
        let mut got = [0.0;4];
        // SAFETY: four lanes per array, both instruction sets checked above.
        unsafe {
            let b = _mm_loadu_ps(y.as_ptr());
            let x = _mm_set1_ps(1.0);
            _mm_storeu_ps(got.as_mut_ptr(), angles(b,x));
            let u = _mm256_div_pd(_mm256_cvtps_pd(_mm_sub_ps(b,x)),
                _mm256_add_pd(_mm256_cvtps_pd(b),_mm256_set1_pd(1.0)));
            let halves = y.map(|v| if (v as f64).atan() >= 0.5 { 1.0_f64/33554432.0 } else { 1.0_f64/67108864.0 });
            let expected = reference_angles(u,_mm256_mul_pd(u,u),_mm256_loadu_pd(halves.as_ptr()));
            let mut reference = [0.0;4];
            if let Some(value) = expected {
                _mm_storeu_ps(reference.as_mut_ptr(),value);
            } else {
                reference = y.map(|v| v.atan2(1.0));
            }
            assert_eq!(got, reference);
        }
    }
}

#[test]
fn combined_peaks_match_separate_scans() {
    if !is_x86_feature_detected!("avx2") { return; }
    let f: Vec<f32> = (0..2050).map(|i| ((i*37%97)/16) as f32 * 0.4).collect();
    let mut bins = [Vec::new(),Vec::new()];
    // SAFETY: AVX2 checked above, input exceeds the minimum length.
    let end = unsafe { collect(&f,&mut bins) };
    for (slot,sign) in [-1.0f32,1.0].into_iter().enumerate() {
        let mut expected = Vec::new();
        for i in 151..end {
            let h = sign*(f[i+6]-f[i-6]);
            if h >= 0.78 && h > sign*(f[i+5]-f[i-7]) {
                record_peak(&f,sign,i,h,&mut expected);
            }
        }
        assert!(!expected.is_empty());
        assert_eq!(bins[slot],expected);
    }
}
