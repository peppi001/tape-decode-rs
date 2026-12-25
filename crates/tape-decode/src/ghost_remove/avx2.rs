//! Four phase differences per vector, keeping the scalar f32 cross/dot
//! operations and final MHz conversion. Only the angle uses f64 internally.
use super::{scalar_sample, Signal, N, SCALE};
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
        // atan(y/x) = pi/4 + atan(u), |u| <= 1/3. The alternating
        // series through degree 23 has remainder <= (1/3)^25/25.
        let u = _mm256_div_pd(_mm256_sub_pd(y, x), _mm256_add_pd(y, x));
        let z = _mm256_mul_pd(u, u);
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
        let diff = _mm256_andnot_pd(v(-0.0), _mm256_sub_pd(angle, _mm256_cvtps_pd(rounded)));
        // Angles lie in [0.4636, 0.9828]. The half-ULP changes at 0.5.
        // Leave a margin for the series remainder and arithmetic rounding.
        let half = _mm256_blendv_pd(
            v(1.0 / 67108864.0), v(1.0 / 33554432.0),
            _mm256_cmp_pd::<_CMP_GE_OQ>(angle, v(0.5)),
        );
        let safe = _mm256_cmp_pd::<_CMP_LT_OQ>(diff, _mm256_sub_pd(half, v(1e-12)));
        if _mm256_movemask_pd(safe) == 15 {
            return rounded;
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

/// Requires AVX2 and FMA. Both slices must contain one complete RF block.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn frequency(re: &[f32], im: &[f32]) -> Signal {
    assert_eq!(re.len(), N);
    assert_eq!(im.len(), N);
    let mut out = Signal::acquire();
    out[0] = scalar_sample(re, im, 0);
    let mut i = 1;
    while i + 4 <= N {
        // Loads span i-1..=i+3 and stores span i..=i+3. Keep the two
        // products separately rounded just like the scalar decoder.
        unsafe {
            let a = _mm_loadu_ps(re.as_ptr().add(i));
            let b = _mm_loadu_ps(im.as_ptr().add(i));
            let c = _mm_loadu_ps(re.as_ptr().add(i - 1));
            let d = _mm_loadu_ps(im.as_ptr().add(i - 1));
            let y = _mm_sub_ps(_mm_mul_ps(b, c), _mm_mul_ps(a, d));
            let x = _mm_add_ps(_mm_mul_ps(a, c), _mm_mul_ps(b, d));
            let mhz = _mm_mul_ps(angles(y, x), _mm_set1_ps(SCALE));
            _mm_storeu_ps(out.as_mut_ptr().add(i), mhz);
        }
        i += 4;
    }
    for j in i..N {
        out[j] = scalar_sample(re, im, j);
    }
    out
}

// Keep the running f64 sum strictly sequential. Four consecutive sums
// share a packed division and conversion, without a reciprocal estimate.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn mean(x: &[f32], width: usize) -> Signal {
    let x: &[f32; N] = x.try_into().unwrap();
    assert!((1..=N).contains(&width));
    let mut out = Signal::acquire();
    let left = width / 2;
    let right = width - left;
    let mut sum = (0..width)
        .map(|j| x[(N + j - left) & (N - 1)] as f64)
        .sum::<f64>();
    let divisor = _mm256_set1_pd(width as f64);
    for i in 0..left {
        out[i] = (sum / width as f64) as f32;
        sum += x[i + right] as f64 - x[N + i - left] as f64;
    }
    let mut i = left;
    while i + 4 <= N - right {
        let delta = |j: usize| x[j + right] as f64 - x[j - left] as f64;
        let s1 = sum + delta(i);
        let s2 = s1 + delta(i + 1);
        let s3 = s2 + delta(i + 2);
        let sums = _mm256_setr_pd(sum, s1, s2, s3);
        sum = s3 + delta(i + 3);
        let values = _mm256_cvtpd_ps(_mm256_div_pd(sums, divisor));
        // SAFETY: Signal always holds N samples, and i + 4 <= N.
        unsafe { _mm_storeu_ps(out.as_mut_ptr().add(i), values) };
        i += 4;
    }
    for j in i..N {
        out[j] = (sum / width as f64) as f32;
        sum += x[(j + right) & (N - 1)] as f64 - x[j - left] as f64;
    }
    out
}
