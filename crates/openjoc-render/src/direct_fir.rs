//! Adjacent-output SIMD for the current-input interior of the static FIR.
//!
//! Each lane is a separate output sample, initialized with the preceding
//! sources' accumulated output. Tap order and gain/multiply/add rounding stay
//! identical to the scalar loop. History, prefix, and remainder stay scalar.

#[inline]
pub(crate) fn slice_all_zero_f32(slice: &[f32]) -> bool {
    let n = slice.len();
    let mut i = 0usize;
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    unsafe {
        use std::arch::aarch64::{
            vabsq_f32, vdupq_n_u32, vld1q_f32, vmaxvq_u32, vorrq_u32, vreinterpretq_u32_f32,
        };
        let p = slice.as_ptr();
        let mut acc0 = vdupq_n_u32(0);
        let mut acc1 = vdupq_n_u32(0);
        while i + 16 <= n {
            let a0 = vreinterpretq_u32_f32(vabsq_f32(vld1q_f32(p.add(i))));
            let a1 = vreinterpretq_u32_f32(vabsq_f32(vld1q_f32(p.add(i + 4))));
            let a2 = vreinterpretq_u32_f32(vabsq_f32(vld1q_f32(p.add(i + 8))));
            let a3 = vreinterpretq_u32_f32(vabsq_f32(vld1q_f32(p.add(i + 12))));
            acc0 = vorrq_u32(acc0, vorrq_u32(a0, a1));
            acc1 = vorrq_u32(acc1, vorrq_u32(a2, a3));
            i += 16;
        }
        while i + 4 <= n {
            let a0 = vreinterpretq_u32_f32(vabsq_f32(vld1q_f32(p.add(i))));
            acc0 = vorrq_u32(acc0, a0);
            i += 4;
        }
        if vmaxvq_u32(vorrq_u32(acc0, acc1)) != 0 {
            return false;
        }
    }
    while i < n {
        if slice[i] != 0.0 {
            return false;
        }
        i += 1;
    }
    true
}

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

    if slice_all_zero_f32(&padded_input[..base_shift + count]) {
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
    use std::arch::aarch64::{
        vdupq_n_f32, vextq_f32, vfmaq_f32, vfmaq_laneq_f32, vld1q_f32, vst1q_f32,
    };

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
            {
                let base = input_ptr.add(start);
                let lt = vdupq_n_f32(*lt_ptr);
                let rt = vdupq_n_f32(*rt_ptr);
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

            let mut tap = 1usize;
            while tap + 4 <= tap_count {
                let p = input_ptr.add(start - (tap + 3));
                let v0 = vld1q_f32(p);
                let v1 = vld1q_f32(p.add(4));
                let v2 = vld1q_f32(p.add(8));
                let v3 = vld1q_f32(p.add(12));
                let v4 = vld1q_f32(p.add(16));
                let ltv = vld1q_f32(lt_ptr.add(tap));
                let rtv = vld1q_f32(rt_ptr.add(tap));

                let a0 = vextq_f32::<3>(v0, v1);
                let a1 = vextq_f32::<3>(v1, v2);
                let a2 = vextq_f32::<3>(v2, v3);
                let a3 = vextq_f32::<3>(v3, v4);
                l0 = vfmaq_laneq_f32::<0>(l0, a0, ltv);
                r0 = vfmaq_laneq_f32::<0>(r0, a0, rtv);
                l1 = vfmaq_laneq_f32::<0>(l1, a1, ltv);
                r1 = vfmaq_laneq_f32::<0>(r1, a1, rtv);
                l2 = vfmaq_laneq_f32::<0>(l2, a2, ltv);
                r2 = vfmaq_laneq_f32::<0>(r2, a2, rtv);
                l3 = vfmaq_laneq_f32::<0>(l3, a3, ltv);
                r3 = vfmaq_laneq_f32::<0>(r3, a3, rtv);

                let b0 = vextq_f32::<2>(v0, v1);
                let b1 = vextq_f32::<2>(v1, v2);
                let b2 = vextq_f32::<2>(v2, v3);
                let b3 = vextq_f32::<2>(v3, v4);
                l0 = vfmaq_laneq_f32::<1>(l0, b0, ltv);
                r0 = vfmaq_laneq_f32::<1>(r0, b0, rtv);
                l1 = vfmaq_laneq_f32::<1>(l1, b1, ltv);
                r1 = vfmaq_laneq_f32::<1>(r1, b1, rtv);
                l2 = vfmaq_laneq_f32::<1>(l2, b2, ltv);
                r2 = vfmaq_laneq_f32::<1>(r2, b2, rtv);
                l3 = vfmaq_laneq_f32::<1>(l3, b3, ltv);
                r3 = vfmaq_laneq_f32::<1>(r3, b3, rtv);

                let c0 = vextq_f32::<1>(v0, v1);
                let c1 = vextq_f32::<1>(v1, v2);
                let c2 = vextq_f32::<1>(v2, v3);
                let c3 = vextq_f32::<1>(v3, v4);
                l0 = vfmaq_laneq_f32::<2>(l0, c0, ltv);
                r0 = vfmaq_laneq_f32::<2>(r0, c0, rtv);
                l1 = vfmaq_laneq_f32::<2>(l1, c1, ltv);
                r1 = vfmaq_laneq_f32::<2>(r1, c1, rtv);
                l2 = vfmaq_laneq_f32::<2>(l2, c2, ltv);
                r2 = vfmaq_laneq_f32::<2>(r2, c2, rtv);
                l3 = vfmaq_laneq_f32::<2>(l3, c3, ltv);
                r3 = vfmaq_laneq_f32::<2>(r3, c3, rtv);

                l0 = vfmaq_laneq_f32::<3>(l0, v0, ltv);
                r0 = vfmaq_laneq_f32::<3>(r0, v0, rtv);
                l1 = vfmaq_laneq_f32::<3>(l1, v1, ltv);
                r1 = vfmaq_laneq_f32::<3>(r1, v1, rtv);
                l2 = vfmaq_laneq_f32::<3>(l2, v2, ltv);
                r2 = vfmaq_laneq_f32::<3>(r2, v2, rtv);
                l3 = vfmaq_laneq_f32::<3>(l3, v3, ltv);
                r3 = vfmaq_laneq_f32::<3>(r3, v3, rtv);

                tap += 4;
            }

            while tap < tap_count {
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
                tap += 1;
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

#[derive(Clone, Debug)]
pub(crate) struct RealFftPlan {
    fft_size: usize,
    half: usize,
    bit_rev: Vec<usize>,
    stage_offsets: Vec<usize>,
    stage_tw_re: Vec<f32>,
    stage_tw_im: Vec<f32>,
    r_tw_re: Vec<f32>,
    r_tw_im: Vec<f32>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct FftKernelPair {
    pub(crate) left_re: Vec<f32>,
    pub(crate) left_im: Vec<f32>,
    pub(crate) left_nyq: f32,
    pub(crate) right_re: Vec<f32>,
    pub(crate) right_im: Vec<f32>,
    pub(crate) right_nyq: f32,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct FftOverlapSaveWorkspace {
    pub(crate) time_buf: Vec<f32>,
    pub(crate) tmp_re: Vec<f32>,
    pub(crate) tmp_im: Vec<f32>,
    pub(crate) src_re: Vec<f32>,
    pub(crate) src_im: Vec<f32>,
    pub(crate) acc_cur_l_re: Vec<f32>,
    pub(crate) acc_cur_l_im: Vec<f32>,
    pub(crate) acc_cur_r_re: Vec<f32>,
    pub(crate) acc_cur_r_im: Vec<f32>,
    pub(crate) acc_tgt_l_re: Vec<f32>,
    pub(crate) acc_tgt_l_im: Vec<f32>,
    pub(crate) acc_tgt_r_re: Vec<f32>,
    pub(crate) acc_tgt_r_im: Vec<f32>,
}

impl FftOverlapSaveWorkspace {
    pub(crate) fn new(fft_size: usize) -> Self {
        let half = fft_size / 2;
        Self {
            time_buf: vec![0.0; fft_size],
            tmp_re: vec![0.0; half],
            tmp_im: vec![0.0; half],
            src_re: vec![0.0; half],
            src_im: vec![0.0; half],
            acc_cur_l_re: vec![0.0; half],
            acc_cur_l_im: vec![0.0; half],
            acc_cur_r_re: vec![0.0; half],
            acc_cur_r_im: vec![0.0; half],
            acc_tgt_l_re: vec![0.0; half],
            acc_tgt_l_im: vec![0.0; half],
            acc_tgt_r_re: vec![0.0; half],
            acc_tgt_r_im: vec![0.0; half],
        }
    }
}

impl RealFftPlan {
    pub(crate) fn new(fft_size: usize) -> Self {
        assert!(fft_size >= 16 && fft_size.is_power_of_two());
        let half = fft_size / 2;
        let bits = half.trailing_zeros();
        let mut bit_rev = vec![0usize; half];
        for (i, dst) in bit_rev.iter_mut().enumerate() {
            let mut r = 0usize;
            let mut x = i;
            for _ in 0..bits {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            *dst = r;
        }
        let mut stage_offsets = Vec::new();
        let mut stage_tw_re = Vec::new();
        let mut stage_tw_im = Vec::new();
        let mut length = 8usize;
        while length <= half {
            let h = length / 2;
            stage_offsets.push(stage_tw_re.len());
            for k in 0..h {
                let ang = -2.0 * std::f64::consts::PI * (k as f64) / (length as f64);
                let (s, c) = ang.sin_cos();
                stage_tw_re.push(c as f32);
                stage_tw_im.push(s as f32);
            }
            length <<= 1;
        }
        let mut r_tw_re = vec![0.0f32; half / 2];
        let mut r_tw_im = vec![0.0f32; half / 2];
        for k in 0..half / 2 {
            let ang = -2.0 * std::f64::consts::PI * (k as f64) / (fft_size as f64);
            let (s, c) = ang.sin_cos();
            r_tw_re[k] = c as f32;
            r_tw_im[k] = s as f32;
        }
        Self {
            fft_size,
            half,
            bit_rev,
            stage_offsets,
            stage_tw_re,
            stage_tw_im,
            r_tw_re,
            r_tw_im,
        }
    }

    #[inline]
    pub(crate) fn fft_size(&self) -> usize {
        self.fft_size
    }

    #[inline]
    pub(crate) fn half(&self) -> usize {
        self.half
    }

    fn cfft_fwd_inplace(&self, re: &mut [f32], im: &mut [f32]) {
        let m = self.half;
        let mut base = 0usize;
        while base < m {
            let a0r = re[base];
            let a0i = im[base];
            let a1r = re[base + 1];
            let a1i = im[base + 1];
            let a2r = re[base + 2];
            let a2i = im[base + 2];
            let a3r = re[base + 3];
            let a3i = im[base + 3];

            let s0r = a0r + a1r;
            let s0i = a0i + a1i;
            let s1r = a0r - a1r;
            let s1i = a0i - a1i;
            let s2r = a2r + a3r;
            let s2i = a2i + a3i;
            let s3r = a2r - a3r;
            let s3i = a2i - a3i;

            re[base] = s0r + s2r;
            im[base] = s0i + s2i;
            re[base + 1] = s1r + s3i;
            im[base + 1] = s1i - s3r;
            re[base + 2] = s0r - s2r;
            im[base + 2] = s0i - s2i;
            re[base + 3] = s1r - s3i;
            im[base + 3] = s1i + s3r;
            base += 4;
        }

        let mut length = 8usize;
        let mut stage_idx = 0usize;
        while length <= m {
            let h = length >> 1;
            let tw_off = self.stage_offsets[stage_idx];
            let wr_slice = &self.stage_tw_re[tw_off..tw_off + h];
            let wi_slice = &self.stage_tw_im[tw_off..tw_off + h];

            #[cfg(target_arch = "aarch64")]
            #[allow(unsafe_code)]
            unsafe {
                use std::arch::aarch64::{
                    vaddq_f32, vfmaq_f32, vfmsq_f32, vld1q_f32, vmulq_f32, vst1q_f32, vsubq_f32,
                };
                let rp = re.as_mut_ptr();
                let ip = im.as_mut_ptr();
                let wrp = wr_slice.as_ptr();
                let wip = wi_slice.as_ptr();
                let mut b = 0usize;
                while b < m {
                    let mut k = 0usize;
                    while k < h {
                        let er = vld1q_f32(rp.add(b + k));
                        let ei = vld1q_f32(ip.add(b + k));
                        let or = vld1q_f32(rp.add(b + h + k));
                        let oi = vld1q_f32(ip.add(b + h + k));
                        let wr = vld1q_f32(wrp.add(k));
                        let wi = vld1q_f32(wip.add(k));
                        let tr = vfmsq_f32(vmulq_f32(or, wr), oi, wi);
                        let ti = vfmaq_f32(vmulq_f32(or, wi), oi, wr);
                        vst1q_f32(rp.add(b + k), vaddq_f32(er, tr));
                        vst1q_f32(ip.add(b + k), vaddq_f32(ei, ti));
                        vst1q_f32(rp.add(b + h + k), vsubq_f32(er, tr));
                        vst1q_f32(ip.add(b + h + k), vsubq_f32(ei, ti));
                        k += 4;
                    }
                    b += length;
                }
            }

            #[cfg(not(target_arch = "aarch64"))]
            {
                let mut b = 0usize;
                while b < m {
                    for k in 0..h {
                        let er = re[b + k];
                        let ei = im[b + k];
                        let or = re[b + h + k];
                        let oi = im[b + h + k];
                        let wr = wr_slice[k];
                        let wi = wi_slice[k];
                        let tr = or * wr - oi * wi;
                        let ti = or * wi + oi * wr;
                        re[b + k] = er + tr;
                        im[b + k] = ei + ti;
                        re[b + h + k] = er - tr;
                        im[b + h + k] = ei - ti;
                    }
                    b += length;
                }
            }

            length <<= 1;
            stage_idx += 1;
        }
    }

    pub(crate) fn rfft(
        &self,
        input: &[f32],
        tmp_re: &mut [f32],
        tmp_im: &mut [f32],
        out_re: &mut [f32],
        out_im: &mut [f32],
    ) -> f32 {
        let m = self.half;
        let rev = &self.bit_rev;
        for i in 0..m {
            let src = rev[i] * 2;
            tmp_re[i] = input[src];
            tmp_im[i] = input[src + 1];
        }
        self.cfft_fwd_inplace(tmp_re, tmp_im);

        let z0r = tmp_re[0];
        let z0i = tmp_im[0];
        out_re[0] = z0r + z0i;
        out_im[0] = 0.0;
        let nyq = z0r - z0i;

        let quarter = m >> 1;
        out_re[quarter] = tmp_re[quarter];
        out_im[quarter] = -tmp_im[quarter];

        for k in 1..quarter {
            let mk = m - k;
            let z1r = tmp_re[k];
            let z1i = tmp_im[k];
            let z2r = tmp_re[mk];
            let z2i = tmp_im[mk];
            let er = 0.5 * (z1r + z2r);
            let ei = 0.5 * (z1i - z2i);
            let or = 0.5 * (z1i + z2i);
            let oi = 0.5 * (z2r - z1r);
            let wr = self.r_tw_re[k];
            let wi = self.r_tw_im[k];
            let tr = or * wr - oi * wi;
            let ti = or * wi + oi * wr;
            out_re[k] = er + tr;
            out_im[k] = ei + ti;
            out_re[mk] = er - tr;
            out_im[mk] = ti - ei;
        }
        nyq
    }

    pub(crate) fn irfft_unscaled(
        &self,
        in_re: &[f32],
        in_im: &[f32],
        in_nyq: f32,
        tmp_re: &mut [f32],
        tmp_im: &mut [f32],
        pack_re: &mut [f32],
        pack_im: &mut [f32],
        out: &mut [f32],
    ) {
        let m = self.half;
        let quarter = m >> 1;
        pack_re[0] = 0.5 * (in_re[0] + in_nyq);
        pack_im[0] = -0.5 * (in_re[0] - in_nyq);
        pack_re[quarter] = in_re[quarter];
        pack_im[quarter] = in_im[quarter];

        for k in 1..quarter {
            let mk = m - k;
            let x1r = in_re[k];
            let x1i = in_im[k];
            let x2r = in_re[mk];
            let x2i = in_im[mk];
            let er = 0.5 * (x1r + x2r);
            let ei = 0.5 * (x1i - x2i);
            let dr = 0.5 * (x1r - x2r);
            let di = 0.5 * (x1i + x2i);
            let wr = self.r_tw_re[k];
            let wi = self.r_tw_im[k];
            let tr = dr * wi - di * wr;
            let ti = dr * wr + di * wi;
            pack_re[k] = er + tr;
            pack_im[k] = -(ei + ti);
            pack_re[mk] = er - tr;
            pack_im[mk] = -(ti - ei);
        }

        let rev = &self.bit_rev;
        for i in 0..m {
            let s = rev[i];
            tmp_re[i] = pack_re[s];
            tmp_im[i] = pack_im[s];
        }
        self.cfft_fwd_inplace(tmp_re, tmp_im);

        #[cfg(target_arch = "aarch64")]
        #[allow(unsafe_code)]
        unsafe {
            use std::arch::aarch64::{float32x4x2_t, vld1q_f32, vnegq_f32, vst2q_f32};
            let rp = tmp_re.as_ptr();
            let ip = tmp_im.as_ptr();
            let op = out.as_mut_ptr();
            let mut k = 0usize;
            while k < m {
                let ev = vld1q_f32(rp.add(k));
                let od = vnegq_f32(vld1q_f32(ip.add(k)));
                vst2q_f32(op.add(k * 2), float32x4x2_t(ev, od));
                k += 4;
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        for k in 0..m {
            out[k * 2] = tmp_re[k];
            out[k * 2 + 1] = -tmp_im[k];
        }
    }

    pub(crate) fn prepare_kernel_pair(
        &self,
        left_taps: &[f32],
        right_taps: &[f32],
        ws: &mut FftOverlapSaveWorkspace,
        out: &mut FftKernelPair,
    ) {
        let n = self.fft_size;
        let m = self.half;
        let inv_m = 1.0 / (m as f32);
        if out.left_re.len() != m {
            out.left_re.resize(m, 0.0);
            out.left_im.resize(m, 0.0);
            out.right_re.resize(m, 0.0);
            out.right_im.resize(m, 0.0);
        }
        ws.time_buf.fill(0.0);
        for (dst, &v) in ws.time_buf.iter_mut().zip(left_taps) {
            *dst = v * inv_m;
        }
        out.left_nyq = self.rfft(
            &ws.time_buf[..n],
            &mut ws.tmp_re,
            &mut ws.tmp_im,
            &mut out.left_re,
            &mut out.left_im,
        );
        ws.time_buf.fill(0.0);
        for (dst, &v) in ws.time_buf.iter_mut().zip(right_taps) {
            *dst = v * inv_m;
        }
        out.right_nyq = self.rfft(
            &ws.time_buf[..n],
            &mut ws.tmp_re,
            &mut ws.tmp_im,
            &mut out.right_re,
            &mut out.right_im,
        );
    }
}

#[inline]
pub(crate) fn complex_mac_f32(
    acc_re: &mut [f32],
    acc_im: &mut [f32],
    x_re: &[f32],
    x_im: &[f32],
    h_re: &[f32],
    h_im: &[f32],
) {
    let n = acc_re.len();
    #[cfg(target_arch = "aarch64")]
    #[allow(unsafe_code)]
    unsafe {
        use std::arch::aarch64::{vfmaq_f32, vfmsq_f32, vld1q_f32, vst1q_f32};
        let arp = acc_re.as_mut_ptr();
        let aip = acc_im.as_mut_ptr();
        let xrp = x_re.as_ptr();
        let xip = x_im.as_ptr();
        let hrp = h_re.as_ptr();
        let hip = h_im.as_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let xr0 = vld1q_f32(xrp.add(i));
            let xi0 = vld1q_f32(xip.add(i));
            let hr0 = vld1q_f32(hrp.add(i));
            let hi0 = vld1q_f32(hip.add(i));
            let ar0 = vfmsq_f32(vfmaq_f32(vld1q_f32(arp.add(i)), xr0, hr0), xi0, hi0);
            let ai0 = vfmaq_f32(vfmaq_f32(vld1q_f32(aip.add(i)), xr0, hi0), xi0, hr0);
            vst1q_f32(arp.add(i), ar0);
            vst1q_f32(aip.add(i), ai0);

            let xr1 = vld1q_f32(xrp.add(i + 4));
            let xi1 = vld1q_f32(xip.add(i + 4));
            let hr1 = vld1q_f32(hrp.add(i + 4));
            let hi1 = vld1q_f32(hip.add(i + 4));
            let ar1 = vfmsq_f32(vfmaq_f32(vld1q_f32(arp.add(i + 4)), xr1, hr1), xi1, hi1);
            let ai1 = vfmaq_f32(vfmaq_f32(vld1q_f32(aip.add(i + 4)), xr1, hi1), xi1, hr1);
            vst1q_f32(arp.add(i + 4), ar1);
            vst1q_f32(aip.add(i + 4), ai1);
            i += 8;
        }
        while i + 4 <= n {
            let xr0 = vld1q_f32(xrp.add(i));
            let xi0 = vld1q_f32(xip.add(i));
            let hr0 = vld1q_f32(hrp.add(i));
            let hi0 = vld1q_f32(hip.add(i));
            let ar0 = vfmsq_f32(vfmaq_f32(vld1q_f32(arp.add(i)), xr0, hr0), xi0, hi0);
            let ai0 = vfmaq_f32(vfmaq_f32(vld1q_f32(aip.add(i)), xr0, hi0), xi0, hr0);
            vst1q_f32(arp.add(i), ar0);
            vst1q_f32(aip.add(i), ai0);
            i += 4;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..n {
        let xr = x_re[i];
        let xi = x_im[i];
        let hr = h_re[i];
        let hi = h_im[i];
        acc_re[i] += xr * hr - xi * hi;
        acc_im[i] += xr * hi + xi * hr;
    }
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
