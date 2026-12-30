//! Adjacent-output SIMD for the current-input interior of the static FIR.
//!
//! Each lane is a separate output sample, initialized with the preceding
//! sources' accumulated output. Tap order and gain/multiply/add rounding stay
//! identical to the scalar loop. History, prefix, and remainder stay scalar.

pub(crate) fn accumulate_contiguous_f32(
    left_taps: &[f32],
    right_taps: &[f32],
    padded_input: &[f32],
    out_left: &mut [f32],
    out_right: &mut [f32],
) {
    let tap_count = left_taps.len();
    let count = out_left.len();
    if tap_count == 0 || count == 0 {
        return;
    }
    assert_eq!(tap_count, right_taps.len());
    assert_eq!(count, out_right.len());
    let base_shift = tap_count - 1;
    assert!(padded_input.len() >= base_shift + count);

    if padded_input[..base_shift + count].iter().all(|&v| v == 0.0) {
        return;
    }

    let mut offset = 0usize;

    #[cfg(target_arch = "aarch64")]
    if count >= 4 {
        #[allow(unsafe_code)]
        {
            offset = unsafe {
                accumulate_aarch64_neon_f32(
                    left_taps,
                    right_taps,
                    padded_input,
                    out_left,
                    out_right,
                )
            };
        }
    }

    #[cfg(target_arch = "x86_64")]
    if count >= 8 {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            #[allow(unsafe_code)]
            {
                offset = unsafe {
                    accumulate_x86_avx2_fma_f32(
                        left_taps,
                        right_taps,
                        padded_input,
                        out_left,
                        out_right,
                    )
                };
            }
        } else if std::is_x86_feature_detected!("avx") {
            #[allow(unsafe_code)]
            {
                offset = unsafe {
                    accumulate_x86_avx_f32(
                        left_taps,
                        right_taps,
                        padded_input,
                        out_left,
                        out_right,
                    )
                };
            }
        }
    }

    for i in offset..count {
        let mut l = out_left[i];
        let mut r = out_right[i];
        let base = base_shift + i;
        for tap in 0..tap_count {
            let s = padded_input[base - tap];
            l += s * left_taps[tap];
            r += s * right_taps[tap];
        }
        out_left[i] = l;
        out_right[i] = r;
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code, unused_unsafe)]
#[inline(never)]
unsafe fn accumulate_aarch64_neon_f32(
    left_taps: &[f32],
    right_taps: &[f32],
    padded_input: &[f32],
    out_left: &mut [f32],
    out_right: &mut [f32],
) -> usize {
    use std::arch::aarch64::{vdupq_n_f32, vfmaq_f32, vld1q_f32, vst1q_f32};

    let tap_count = left_taps.len();
    let count = out_left.len();
    let base_shift = tap_count - 1;
    let input_ptr = padded_input.as_ptr();
    let lt_ptr = left_taps.as_ptr();
    let rt_ptr = right_taps.as_ptr();
    let mut offset = 0usize;

    while count - offset >= 16 {
        unsafe {
            let lp = out_left.as_mut_ptr().add(offset);
            let rp = out_right.as_mut_ptr().add(offset);
            let mut l0 = vld1q_f32(lp);
            let mut l1 = vld1q_f32(lp.add(4));
            let mut l2 = vld1q_f32(lp.add(8));
            let mut l3 = vld1q_f32(lp.add(12));
            let mut r0 = vld1q_f32(rp);
            let mut r1 = vld1q_f32(rp.add(4));
            let mut r2 = vld1q_f32(rp.add(8));
            let mut r3 = vld1q_f32(rp.add(12));

            let start = base_shift + offset;
            for tap in 0..tap_count {
                let base = input_ptr.add(start - tap);
                let lt = vdupq_n_f32(*lt_ptr.add(tap));
                let rt = vdupq_n_f32(*rt_ptr.add(tap));
                let in0 = vld1q_f32(base);
                let in1 = vld1q_f32(base.add(4));
                let in2 = vld1q_f32(base.add(8));
                let in3 = vld1q_f32(base.add(12));

                l0 = vfmaq_f32(l0, in0, lt);
                r0 = vfmaq_f32(r0, in0, rt);
                l1 = vfmaq_f32(l1, in1, lt);
                r1 = vfmaq_f32(r1, in1, rt);
                l2 = vfmaq_f32(l2, in2, lt);
                r2 = vfmaq_f32(r2, in2, rt);
                l3 = vfmaq_f32(l3, in3, lt);
                r3 = vfmaq_f32(r3, in3, rt);
            }

            vst1q_f32(lp, l0);
            vst1q_f32(lp.add(4), l1);
            vst1q_f32(lp.add(8), l2);
            vst1q_f32(lp.add(12), l3);
            vst1q_f32(rp, r0);
            vst1q_f32(rp.add(4), r1);
            vst1q_f32(rp.add(8), r2);
            vst1q_f32(rp.add(12), r3);
        }
        offset += 16;
    }

    while count - offset >= 4 {
        unsafe {
            let lp = out_left.as_mut_ptr().add(offset);
            let rp = out_right.as_mut_ptr().add(offset);
            let mut l0 = vld1q_f32(lp);
            let mut r0 = vld1q_f32(rp);

            let start = base_shift + offset;
            for tap in 0..tap_count {
                let base = input_ptr.add(start - tap);
                let lt = vdupq_n_f32(*lt_ptr.add(tap));
                let rt = vdupq_n_f32(*rt_ptr.add(tap));
                let in0 = vld1q_f32(base);
                l0 = vfmaq_f32(l0, in0, lt);
                r0 = vfmaq_f32(r0, in0, rt);
            }

            vst1q_f32(lp, l0);
            vst1q_f32(rp, r0);
        }
        offset += 4;
    }

    offset
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, unused_unsafe)]
#[target_feature(enable = "avx2,fma")]
unsafe fn accumulate_x86_avx2_fma_f32(
    left_taps: &[f32],
    right_taps: &[f32],
    padded_input: &[f32],
    out_left: &mut [f32],
    out_right: &mut [f32],
) -> usize {
    use std::arch::x86_64::{_mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};

    let tap_count = left_taps.len();
    let count = out_left.len();
    let base_shift = tap_count - 1;
    let input_ptr = padded_input.as_ptr();
    let lt_ptr = left_taps.as_ptr();
    let rt_ptr = right_taps.as_ptr();
    let mut offset = 0usize;

    while count - offset >= 16 {
        unsafe {
            let lp = out_left.as_mut_ptr().add(offset);
            let rp = out_right.as_mut_ptr().add(offset);
            let mut l0 = _mm256_loadu_ps(lp);
            let mut l1 = _mm256_loadu_ps(lp.add(8));
            let mut r0 = _mm256_loadu_ps(rp);
            let mut r1 = _mm256_loadu_ps(rp.add(8));

            let start = base_shift + offset;
            for tap in 0..tap_count {
                let base = input_ptr.add(start - tap);
                let lt = _mm256_set1_ps(*lt_ptr.add(tap));
                let rt = _mm256_set1_ps(*rt_ptr.add(tap));
                let in0 = _mm256_loadu_ps(base);
                let in1 = _mm256_loadu_ps(base.add(8));

                l0 = _mm256_fmadd_ps(in0, lt, l0);
                r0 = _mm256_fmadd_ps(in0, rt, r0);
                l1 = _mm256_fmadd_ps(in1, lt, l1);
                r1 = _mm256_fmadd_ps(in1, rt, r1);
            }

            _mm256_storeu_ps(lp, l0);
            _mm256_storeu_ps(lp.add(8), l1);
            _mm256_storeu_ps(rp, r0);
            _mm256_storeu_ps(rp.add(8), r1);
        }
        offset += 16;
    }

    while count - offset >= 8 {
        unsafe {
            let lp = out_left.as_mut_ptr().add(offset);
            let rp = out_right.as_mut_ptr().add(offset);
            let mut l0 = _mm256_loadu_ps(lp);
            let mut r0 = _mm256_loadu_ps(rp);

            let start = base_shift + offset;
            for tap in 0..tap_count {
                let base = input_ptr.add(start - tap);
                let lt = _mm256_set1_ps(*lt_ptr.add(tap));
                let rt = _mm256_set1_ps(*rt_ptr.add(tap));
                let in0 = _mm256_loadu_ps(base);
                l0 = _mm256_fmadd_ps(in0, lt, l0);
                r0 = _mm256_fmadd_ps(in0, rt, r0);
            }

            _mm256_storeu_ps(lp, l0);
            _mm256_storeu_ps(rp, r0);
        }
        offset += 8;
    }

    offset
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code, unused_unsafe)]
#[target_feature(enable = "avx")]
unsafe fn accumulate_x86_avx_f32(
    left_taps: &[f32],
    right_taps: &[f32],
    padded_input: &[f32],
    out_left: &mut [f32],
    out_right: &mut [f32],
) -> usize {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps,
    };

    let tap_count = left_taps.len();
    let count = out_left.len();
    let base_shift = tap_count - 1;
    let input_ptr = padded_input.as_ptr();
    let lt_ptr = left_taps.as_ptr();
    let rt_ptr = right_taps.as_ptr();
    let mut offset = 0usize;

    while count - offset >= 8 {
        unsafe {
            let lp = out_left.as_mut_ptr().add(offset);
            let rp = out_right.as_mut_ptr().add(offset);
            let mut l0 = _mm256_loadu_ps(lp);
            let mut r0 = _mm256_loadu_ps(rp);

            let start = base_shift + offset;
            for tap in 0..tap_count {
                let base = input_ptr.add(start - tap);
                let lt = _mm256_set1_ps(*lt_ptr.add(tap));
                let rt = _mm256_set1_ps(*rt_ptr.add(tap));
                let in0 = _mm256_loadu_ps(base);
                l0 = _mm256_add_ps(l0, _mm256_mul_ps(in0, lt));
                r0 = _mm256_add_ps(r0, _mm256_mul_ps(in0, rt));
            }

            _mm256_storeu_ps(lp, l0);
            _mm256_storeu_ps(rp, r0);
        }
        offset += 8;
    }

    offset
}
