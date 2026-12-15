//! Adjacent-output SIMD for the current-input interior of the static FIR.
//!
//! Each lane is a separate output sample, initialized with the preceding
//! sources' accumulated output. Tap order and gain/multiply/add rounding stay
//! identical to the scalar loop. History, prefix, and remainder stay scalar.

use crate::OutputChannel;

pub(crate) fn accumulate_interior(
    left_taps: &[f64],
    right_taps: &[f64],
    gain: f64,
    samples: &[f64],
    left: &mut [f64],
    right: &mut [f64],
    offset: usize,
) -> Result<usize, (OutputChannel, usize)> {
    #[cfg(target_arch = "aarch64")]
    if samples.len() - offset >= 4 {
        #[allow(unsafe_code)]
        return unsafe {
            accumulate_aarch64_neon(left_taps, right_taps, gain, samples, left, right, offset)
        };
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if samples.len() - offset >= 4 && std::is_x86_feature_detected!("avx") {
        #[allow(unsafe_code)]
        return unsafe {
            accumulate_avx(left_taps, right_taps, gain, samples, left, right, offset)
        };
    }
    let _ = (left_taps, right_taps, gain, samples, left, right);
    Ok(offset)
}

#[cfg(target_arch = "aarch64")]
#[allow(unsafe_code, unused_unsafe)]
#[inline(never)]
unsafe fn accumulate_aarch64_neon(
    left_taps: &[f64],
    right_taps: &[f64],
    gain: f64,
    samples: &[f64],
    left: &mut [f64],
    right: &mut [f64],
    mut offset: usize,
) -> Result<usize, (OutputChannel, usize)> {
    use std::arch::aarch64::{vaddq_f64, vdupq_n_f64, vld1q_f64, vmulq_f64, vst1q_f64};

    let tap_count = left_taps.len();
    assert!(tap_count > 0);
    assert_eq!(tap_count, right_taps.len());
    assert_eq!(samples.len(), left.len());
    assert_eq!(samples.len(), right.len());
    assert!(offset >= tap_count - 1 && offset <= samples.len());

    let unity_gain = gain == 1.0;
    let gain_v = unsafe { vdupq_n_f64(gain) };
    let samples_ptr = samples.as_ptr();
    let lt_ptr = left_taps.as_ptr();
    let rt_ptr = right_taps.as_ptr();

    while samples.len() - offset >= 8 {
        unsafe {
            let lp = left.as_mut_ptr().add(offset);
            let rp = right.as_mut_ptr().add(offset);
            let mut l0 = vld1q_f64(lp);
            let mut l1 = vld1q_f64(lp.add(2));
            let mut l2 = vld1q_f64(lp.add(4));
            let mut l3 = vld1q_f64(lp.add(6));
            let mut r0 = vld1q_f64(rp);
            let mut r1 = vld1q_f64(rp.add(2));
            let mut r2 = vld1q_f64(rp.add(4));
            let mut r3 = vld1q_f64(rp.add(6));

            if unity_gain {
                for tap_index in 0..tap_count {
                    let base = samples_ptr.add(offset - tap_index);
                    let lt = vdupq_n_f64(*lt_ptr.add(tap_index));
                    let rt = vdupq_n_f64(*rt_ptr.add(tap_index));
                    let in0 = vld1q_f64(base);
                    let in1 = vld1q_f64(base.add(2));
                    let in2 = vld1q_f64(base.add(4));
                    let in3 = vld1q_f64(base.add(6));

                    l0 = vaddq_f64(l0, vmulq_f64(in0, lt));
                    r0 = vaddq_f64(r0, vmulq_f64(in0, rt));
                    l1 = vaddq_f64(l1, vmulq_f64(in1, lt));
                    r1 = vaddq_f64(r1, vmulq_f64(in1, rt));
                    l2 = vaddq_f64(l2, vmulq_f64(in2, lt));
                    r2 = vaddq_f64(r2, vmulq_f64(in2, rt));
                    l3 = vaddq_f64(l3, vmulq_f64(in3, lt));
                    r3 = vaddq_f64(r3, vmulq_f64(in3, rt));
                }
            } else {
                for tap_index in 0..tap_count {
                    let base = samples_ptr.add(offset - tap_index);
                    let lt = vdupq_n_f64(*lt_ptr.add(tap_index));
                    let rt = vdupq_n_f64(*rt_ptr.add(tap_index));
                    let in0 = vmulq_f64(vld1q_f64(base), gain_v);
                    let in1 = vmulq_f64(vld1q_f64(base.add(2)), gain_v);
                    let in2 = vmulq_f64(vld1q_f64(base.add(4)), gain_v);
                    let in3 = vmulq_f64(vld1q_f64(base.add(6)), gain_v);

                    l0 = vaddq_f64(l0, vmulq_f64(in0, lt));
                    r0 = vaddq_f64(r0, vmulq_f64(in0, rt));
                    l1 = vaddq_f64(l1, vmulq_f64(in1, lt));
                    r1 = vaddq_f64(r1, vmulq_f64(in1, rt));
                    l2 = vaddq_f64(l2, vmulq_f64(in2, lt));
                    r2 = vaddq_f64(r2, vmulq_f64(in2, rt));
                    l3 = vaddq_f64(l3, vmulq_f64(in3, lt));
                    r3 = vaddq_f64(r3, vmulq_f64(in3, rt));
                }
            }

            vst1q_f64(lp, l0);
            vst1q_f64(lp.add(2), l1);
            vst1q_f64(lp.add(4), l2);
            vst1q_f64(lp.add(6), l3);
            vst1q_f64(rp, r0);
            vst1q_f64(rp.add(2), r1);
            vst1q_f64(rp.add(4), r2);
            vst1q_f64(rp.add(6), r3);
        }

        for lane in 0..8 {
            if !left[offset + lane].is_finite() {
                return Err((OutputChannel::Left, offset + lane));
            }
            if !right[offset + lane].is_finite() {
                return Err((OutputChannel::Right, offset + lane));
            }
        }
        offset += 8;
    }

    while samples.len() - offset >= 4 {
        unsafe {
            let lp = left.as_mut_ptr().add(offset);
            let rp = right.as_mut_ptr().add(offset);
            let mut l0 = vld1q_f64(lp);
            let mut l1 = vld1q_f64(lp.add(2));
            let mut r0 = vld1q_f64(rp);
            let mut r1 = vld1q_f64(rp.add(2));

            if unity_gain {
                for tap_index in 0..tap_count {
                    let base = samples_ptr.add(offset - tap_index);
                    let lt = vdupq_n_f64(*lt_ptr.add(tap_index));
                    let rt = vdupq_n_f64(*rt_ptr.add(tap_index));
                    let in0 = vld1q_f64(base);
                    let in1 = vld1q_f64(base.add(2));

                    l0 = vaddq_f64(l0, vmulq_f64(in0, lt));
                    r0 = vaddq_f64(r0, vmulq_f64(in0, rt));
                    l1 = vaddq_f64(l1, vmulq_f64(in1, lt));
                    r1 = vaddq_f64(r1, vmulq_f64(in1, rt));
                }
            } else {
                for tap_index in 0..tap_count {
                    let base = samples_ptr.add(offset - tap_index);
                    let lt = vdupq_n_f64(*lt_ptr.add(tap_index));
                    let rt = vdupq_n_f64(*rt_ptr.add(tap_index));
                    let in0 = vmulq_f64(vld1q_f64(base), gain_v);
                    let in1 = vmulq_f64(vld1q_f64(base.add(2)), gain_v);

                    l0 = vaddq_f64(l0, vmulq_f64(in0, lt));
                    r0 = vaddq_f64(r0, vmulq_f64(in0, rt));
                    l1 = vaddq_f64(l1, vmulq_f64(in1, lt));
                    r1 = vaddq_f64(r1, vmulq_f64(in1, rt));
                }
            }

            vst1q_f64(lp, l0);
            vst1q_f64(lp.add(2), l1);
            vst1q_f64(rp, r0);
            vst1q_f64(rp.add(2), r1);
        }

        for lane in 0..4 {
            if !left[offset + lane].is_finite() {
                return Err((OutputChannel::Left, offset + lane));
            }
            if !right[offset + lane].is_finite() {
                return Err((OutputChannel::Right, offset + lane));
            }
        }
        offset += 4;
    }

    Ok(offset)
}

// This is the only unsafe DSP boundary. No global CPU target flags, FMA,
// horizontal reductions, alignment assumptions, or floating-point mode changes.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(unsafe_code)]
#[target_feature(enable = "avx")]
unsafe fn accumulate_avx(
    left_taps: &[f64],
    right_taps: &[f64],
    gain: f64,
    samples: &[f64],
    left: &mut [f64],
    right: &mut [f64],
    mut offset: usize,
) -> Result<usize, (OutputChannel, usize)> {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd,
    };
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::{
        _mm256_add_pd, _mm256_loadu_pd, _mm256_mul_pd, _mm256_set1_pd, _mm256_storeu_pd,
    };

    let tap_count = left_taps.len();
    assert!(tap_count > 0);
    assert_eq!(tap_count, right_taps.len());
    assert_eq!(samples.len(), left.len());
    assert_eq!(samples.len(), right.len());
    assert!(offset >= tap_count - 1 && offset <= samples.len());
    let gain_v = _mm256_set1_pd(gain);
    while samples.len() - offset >= 4 {
        let (mut left_acc, mut right_acc) = unsafe {
            (
                _mm256_loadu_pd(left.as_ptr().add(offset)),
                _mm256_loadu_pd(right.as_ptr().add(offset)),
            )
        };
        for tap_index in 0..tap_count {
            let input = unsafe { _mm256_loadu_pd(samples.as_ptr().add(offset - tap_index)) };
            let input = _mm256_mul_pd(input, gain_v);
            left_acc = _mm256_add_pd(
                left_acc,
                _mm256_mul_pd(input, _mm256_set1_pd(left_taps[tap_index])),
            );
            right_acc = _mm256_add_pd(
                right_acc,
                _mm256_mul_pd(input, _mm256_set1_pd(right_taps[tap_index])),
            );
        }
        // SAFETY: the same four in-bounds output elements loaded above.
        unsafe {
            _mm256_storeu_pd(left.as_mut_ptr().add(offset), left_acc);
            _mm256_storeu_pd(right.as_mut_ptr().add(offset), right_acc);
        }
        // Computing later lanes ahead is unobservable: public numeric failure
        // clears both output slices, leaves histories intact, and requires reset.
        for lane in 0..4 {
            if !left[offset + lane].is_finite() {
                return Err((OutputChannel::Left, offset + lane));
            }
            if !right[offset + lane].is_finite() {
                return Err((OutputChannel::Right, offset + lane));
            }
        }
        offset += 4;
    }
    Ok(offset)
}
