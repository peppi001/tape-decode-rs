use super::{record_peak, scalar_sample, N, MARGIN};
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
pub(super) unsafe fn frequency(re: &[f32], im: &[f32], out: &mut [f32]) {
    assert_eq!(re.len(), N);
    assert_eq!(im.len(), N);
    assert_eq!(out.len(), N);
    let mut i = MARGIN+1;
    while i + 4 <= N-MARGIN {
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
    for j in i..N-MARGIN {
        out[j] = scalar_sample(re, im, j);
    }
}


// Test eight possible rising slopes at once. Set bits are visited in order.
// A flat maximum is resolved by the same scalar routine as the fallback.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn collect(f: &[f32], sign: f32, peaks: &mut Vec<(f32, usize)>) -> usize {
    assert_eq!(f.len(), N);
    let mut i = 151;
    let polarity = _mm256_set1_ps(sign);
    while i+8 <= N-210 {
        // SAFETY: reads cover i-7 through i+13 within a checked N-sample slice.
        let slope = |j: usize| unsafe {
            let a = _mm256_loadu_ps(f.as_ptr().add(j+6));
            let b = _mm256_loadu_ps(f.as_ptr().add(j-6));
            _mm256_mul_ps(_mm256_sub_ps(a,b), polarity)
        };
        let h = slope(i);
        let high = _mm256_cmp_ps::<_CMP_GE_OQ>(h, _mm256_set1_ps(0.78));
        let rising = _mm256_cmp_ps::<_CMP_GT_OQ>(h, slope(i-1));
        let mut bits = _mm256_movemask_ps(_mm256_and_ps(high, rising)) as u32;
        while bits != 0 {
            let j = i + bits.trailing_zeros() as usize;
            record_peak(f, sign, j, sign*(f[j+6]-f[j-6]), peaks);
            bits &= bits-1;
        }
        i += 8;
    }
    i
}
