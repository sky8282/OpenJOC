// pattern: Functional Core

//! Complex QMF analysis and synthesis from ETSI TS 103 420 clause 7.

use num_complex::Complex64;
use std::f64::consts::PI;
use std::sync::OnceLock;

mod radix_four;

pub use radix_four::SinglePrecisionQmf64;

/// Number of complex QMF subbands mandated by clause 7.4.
pub const QMF_BANDS: usize = 64;
/// Fixed causal latency of the normative analysis/synthesis identity path.
pub const QMF_ROUNDTRIP_LATENCY_SAMPLES: usize = 577;
/// Length of the normative prototype and analysis state.
pub const QMF_LENGTH: usize = 640;
const RING_SLOTS: usize = QMF_LENGTH / QMF_BANDS;

#[allow(dead_code)]
mod generated {
    include!("generated_etsi_tables.rs");
}

fn prototype_f64() -> &'static [f64; QMF_LENGTH] {
    static PROTOTYPE: OnceLock<[f64; QMF_LENGTH]> = OnceLock::new();
    PROTOTYPE.get_or_init(|| std::array::from_fn(|i| f64::from(generated::PROT64[i])))
}

struct FftTables {
    twiddles: [Complex64; QMF_BANDS],
    analysis_pre: [Complex64; QMF_BANDS],
    analysis_post_even: [Complex64; QMF_BANDS / 2],
    analysis_post_odd: [Complex64; QMF_BANDS / 2],
    synthesis_pre_even: [Complex64; QMF_BANDS / 2],
    synthesis_pre_odd: [Complex64; QMF_BANDS / 2],
    synthesis_post: [Complex64; QMF_BANDS],
}

fn fft_tables() -> &'static FftTables {
    static TABLES: OnceLock<FftTables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let twiddles = std::array::from_fn(|k| match k {
            0 => Complex64::new(1.0, 0.0),
            16 => Complex64::new(0.0, 1.0),
            32 => Complex64::new(-1.0, 0.0),
            48 => Complex64::new(0.0, -1.0),
            _ => Complex64::from_polar(1.0, 2.0 * PI * k as f64 / QMF_BANDS as f64),
        });
        let analysis_pre = std::array::from_fn(|m| {
            Complex64::from_polar(1.0, PI * (m as f64 - 0.5) / (2 * QMF_BANDS) as f64)
        });
        let analysis_post_even = std::array::from_fn(|k| {
            Complex64::from_polar(1.0, -PI * k as f64 / QMF_BANDS as f64)
        });
        let analysis_post_odd = std::array::from_fn(|k| {
            Complex64::from_polar(1.0, -PI * (k + 1) as f64 / QMF_BANDS as f64)
        });
        let synthesis_pre_even = std::array::from_fn(|k| {
            Complex64::from_polar(1.0, PI * k as f64 / QMF_BANDS as f64)
        });
        let synthesis_pre_odd = std::array::from_fn(|k| {
            Complex64::from_polar(1.0, -PI * (k + 1) as f64 / QMF_BANDS as f64)
        });
        let synthesis_post = std::array::from_fn(|m| {
            Complex64::from_polar(1.0, PI * (2.0 * m as f64 - 255.0) / 256.0)
        });
        FftTables {
            twiddles,
            analysis_pre,
            analysis_post_even,
            analysis_post_odd,
            synthesis_pre_even,
            synthesis_pre_odd,
            synthesis_post,
        }
    })
}

#[inline(always)]
fn idft4(a: Complex64, b: Complex64, c: Complex64, d: Complex64) -> [Complex64; 4] {
    let even_sum = a + c;
    let odd_sum = b + d;
    let even_diff = a - c;
    let odd_diff = b - d;
    [
        even_sum + odd_sum,
        Complex64::new(even_diff.re - odd_diff.im, even_diff.im + odd_diff.re),
        even_sum - odd_sum,
        Complex64::new(even_diff.re + odd_diff.im, even_diff.im - odd_diff.re),
    ]
}

#[inline(always)]
fn idft64(input: &[Complex64; QMF_BANDS], tw: &[Complex64; QMF_BANDS]) -> [Complex64; QMF_BANDS] {
    let mut s1 = [Complex64::ZERO; QMF_BANDS];
    for col in 0..16 {
        let y = idft4(input[col], input[col + 16], input[col + 32], input[col + 48]);
        s1[col] = y[0];
        s1[16 + col] = y[1];
        s1[32 + col] = y[2];
        s1[48 + col] = y[3];
    }
    let mut s2 = [Complex64::ZERO; QMF_BANDS];
    for n0 in 0..4 {
        let t1 = tw[4 * n0];
        let t2 = tw[8 * n0];
        let t3 = tw[12 * n0];
        for m0 in 0..4 {
            let base = n0 * 16 + m0;
            let a = s1[base];
            let (b, c, d) = if n0 == 0 {
                (s1[base + 4], s1[base + 8], s1[base + 12])
            } else {
                (s1[base + 4] * t1, s1[base + 8] * t2, s1[base + 12] * t3)
            };
            let y = idft4(a, b, c, d);
            s2[n0 * 4 + m0] = y[0];
            s2[(n0 + 4) * 4 + m0] = y[1];
            s2[(n0 + 8) * 4 + m0] = y[2];
            s2[(n0 + 12) * 4 + m0] = y[3];
        }
    }
    let mut out = [Complex64::ZERO; QMF_BANDS];
    for k in 0..16 {
        let base = k * 4;
        let a = s2[base];
        let (b, c, d) = if k == 0 {
            (s2[base + 1], s2[base + 2], s2[base + 3])
        } else {
            (
                s2[base + 1] * tw[k],
                s2[base + 2] * tw[2 * k],
                s2[base + 3] * tw[3 * k],
            )
        };
        let y = idft4(a, b, c, d);
        out[k] = y[0];
        out[k + 16] = y[1];
        out[k + 32] = y[2];
        out[k + 48] = y[3];
    }
    out
}

fn synthesize_samples(subbands: &[Complex64; QMF_BANDS], output: &mut [f64; 2 * QMF_BANDS]) {
    if subbands.iter().all(|value| *value == Complex64::ZERO) {
        output.fill(0.0);
        return;
    }
    let tables = fft_tables();
    let mut input = [Complex64::ZERO; QMF_BANDS];
    for k in 0..32 {
        input[k] = subbands[2 * k] * tables.synthesis_pre_even[k];
        input[63 - k] = subbands[2 * k + 1].conj() * tables.synthesis_pre_odd[k];
    }
    let transformed = idft64(&input, &tables.twiddles);
    const INV_64: f64 = 1.0 / 64.0;
    for m in 0..QMF_BANDS {
        let w = transformed[m] * tables.synthesis_post[m];
        output[m] = w.re * INV_64;
        output[m + QMF_BANDS] = -w.im * INV_64;
    }
}

#[derive(Clone, Debug)]
pub struct ReferenceQmf64F64 {
    analysis_ring: [[f64; QMF_BANDS]; RING_SLOTS],
    analysis_head: usize,
    synthesis_ring: [[f64; 2 * QMF_BANDS]; RING_SLOTS],
    synthesis_head: usize,
}

impl ReferenceQmf64F64 {
    #[must_use]
    pub fn new() -> Self {
        Self {
            analysis_ring: [[0.0; QMF_BANDS]; RING_SLOTS],
            analysis_head: 0,
            synthesis_ring: [[0.0; 2 * QMF_BANDS]; RING_SLOTS],
            synthesis_head: 0,
        }
    }

    pub fn reset(&mut self) {
        self.analysis_ring = [[0.0; QMF_BANDS]; RING_SLOTS];
        self.analysis_head = 0;
        self.synthesis_ring = [[0.0; 2 * QMF_BANDS]; RING_SLOTS];
        self.synthesis_head = 0;
    }

    #[must_use]
    pub fn analyze(&mut self, pcm: &[f64; QMF_BANDS]) -> [Complex64; QMF_BANDS] {
        self.analysis_head = if self.analysis_head == 0 {
            RING_SLOTS - 1
        } else {
            self.analysis_head - 1
        };
        let dst = &mut self.analysis_ring[self.analysis_head];
        for i in 0..QMF_BANDS {
            dst[i] = pcm[QMF_BANDS - 1 - i];
        }

        let prot = prototype_f64();
        let mut even_fold = [0.0; QMF_BANDS];
        let mut odd_fold = [0.0; QMF_BANDS];
        for k in 0..5 {
            let even_idx = (self.analysis_head + 2 * k) % RING_SLOTS;
            let odd_idx = (self.analysis_head + 2 * k + 1) % RING_SLOTS;
            let even_src = &self.analysis_ring[even_idx];
            let odd_src = &self.analysis_ring[odd_idx];
            let even_win = &prot[k * 128..k * 128 + QMF_BANDS];
            let odd_win = &prot[k * 128 + QMF_BANDS..(k + 1) * 128];
            for m in 0..QMF_BANDS {
                even_fold[m] += even_src[m] * even_win[m];
                odd_fold[m] += odd_src[m] * odd_win[m];
            }
        }

        let mut all_zero = true;
        for m in 0..QMF_BANDS {
            if even_fold[m] != 0.0 || odd_fold[m] != 0.0 {
                all_zero = false;
                break;
            }
        }
        if all_zero {
            return [Complex64::ZERO; QMF_BANDS];
        }

        let tables = fft_tables();
        let mut input = [Complex64::ZERO; QMF_BANDS];
        for m in 0..QMF_BANDS {
            input[m] = Complex64::new(even_fold[m], odd_fold[m]) * tables.analysis_pre[m];
        }
        let transformed = idft64(&input, &tables.twiddles);
        let mut subbands = [Complex64::ZERO; QMF_BANDS];
        for k in 0..32 {
            subbands[2 * k] = transformed[k] * tables.analysis_post_even[k];
            subbands[2 * k + 1] = transformed[63 - k].conj() * tables.analysis_post_odd[k];
        }
        subbands
    }

    #[must_use]
    pub fn synthesize(&mut self, subbands: &[Complex64; QMF_BANDS]) -> [f64; QMF_BANDS] {
        self.synthesis_head = if self.synthesis_head == 0 {
            RING_SLOTS - 1
        } else {
            self.synthesis_head - 1
        };
        synthesize_samples(subbands, &mut self.synthesis_ring[self.synthesis_head]);

        let mut pcm = [0.0; QMF_BANDS];
        let prot = prototype_f64();
        for k in 0..5 {
            let even_idx = (self.synthesis_head + 2 * k) % RING_SLOTS;
            let odd_idx = (self.synthesis_head + 2 * k + 1) % RING_SLOTS;
            let even_src = &self.synthesis_ring[even_idx][..QMF_BANDS];
            let odd_src = &self.synthesis_ring[odd_idx][QMF_BANDS..];
            let even_win = &prot[k * 128..k * 128 + QMF_BANDS];
            let odd_win = &prot[k * 128 + QMF_BANDS..(k + 1) * 128];
            for t in 0..QMF_BANDS {
                pcm[t] += even_src[t] * even_win[t] + odd_src[t] * odd_win[t];
            }
        }
        pcm
    }
}

impl Default for ReferenceQmf64F64 {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IMPULSE_POSITIONS: [usize; 5] = [0, 1, 31, 32, 63];

    fn analysis_phase(subband: usize, folded_index: usize) -> Complex64 {
        let angle = PI * (subband as f64 + 0.5) * (folded_index as f64 - 0.5) / QMF_BANDS as f64;
        Complex64::from_polar(1.0, angle)
    }

    fn synthesis_phase(sample_index: usize, subband: usize) -> Complex64 {
        let angle = PI / 256.0 * (2 * subband + 1) as f64 * (2.0 * sample_index as f64 - 255.0);
        Complex64::from_polar(1.0, angle)
    }

    struct RefAnalysisState {
        analysis_state: [f64; QMF_LENGTH],
    }

    impl RefAnalysisState {
        fn new() -> Self {
            Self {
                analysis_state: [0.0; QMF_LENGTH],
            }
        }

        fn reset(&mut self) {
            self.analysis_state.fill(0.0);
        }

        fn analyze(&mut self, pcm: &[f64; QMF_BANDS]) -> [Complex64; QMF_BANDS] {
            self.analysis_state
                .copy_within(0..QMF_LENGTH - QMF_BANDS, QMF_BANDS);
            for (destination, sample) in self.analysis_state[..QMF_BANDS]
                .iter_mut()
                .zip(pcm.iter().rev())
            {
                *destination = *sample;
            }
            let mut folded = [0.0; 2 * QMF_BANDS];
            let prototype = prototype_f64();
            for (index, value) in folded.iter_mut().enumerate() {
                for fold in 0..QMF_LENGTH / (2 * QMF_BANDS) {
                    let window_index = index + fold * 2 * QMF_BANDS;
                    *value += self.analysis_state[window_index] * prototype[window_index];
                }
            }
            let mut subbands = [Complex64::ZERO; QMF_BANDS];
            for (subband, output) in subbands.iter_mut().enumerate() {
                for (index, sample) in folded.iter().copied().enumerate() {
                    let phase = analysis_phase(subband, index);
                    *output += Complex64::new(sample * phase.re, sample * phase.im);
                }
            }
            subbands
        }
    }

    fn deterministic_block(block_index: usize) -> [f64; QMF_BANDS] {
        std::array::from_fn(|sample_index| {
            let residue = (block_index * 73 + sample_index * 19) % 503;
            let value = (residue as f64 - 251.0) / 256.0;
            if (block_index + sample_index) % 2 == 0 {
                value
            } else {
                -value
            }
        })
    }

    fn compare_block(
        candidate: &mut ReferenceQmf64F64,
        reference: &mut RefAnalysisState,
        pcm: &[f64; QMF_BANDS],
        block_index: usize,
    ) {
        let expected = reference.analyze(pcm);
        let actual = candidate.analyze(pcm);
        for (subband, (actual, expected)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (actual.re - expected.re).abs() < 1e-12,
                "real component differs at block {block_index}, subband {subband}: {} vs {}",
                actual.re,
                expected.re
            );
            assert!(
                (actual.im - expected.im).abs() < 1e-12,
                "imaginary component differs at block {block_index}, subband {subband}: {} vs {}",
                actual.im,
                expected.im
            );
        }
    }

    fn compare_zero_flush(
        candidate: &mut ReferenceQmf64F64,
        reference: &mut RefAnalysisState,
        next_block_index: &mut usize,
    ) {
        let alternating_signed_zero =
            std::array::from_fn(|index| if index % 2 == 0 { -0.0 } else { 0.0 });
        compare_block(
            candidate,
            reference,
            &alternating_signed_zero,
            *next_block_index,
        );
        *next_block_index += 1;
        compare_block(candidate, reference, &[-0.0; QMF_BANDS], *next_block_index);
        *next_block_index += 1;
        for _ in 2..16 {
            compare_block(candidate, reference, &[0.0; QMF_BANDS], *next_block_index);
            *next_block_index += 1;
        }
    }

    #[test]
    fn fft_synthesis_matches_direct_equation() {
        let mut output = [0.0; 2 * QMF_BANDS];
        for block_index in 0..128 {
            let real = deterministic_block(block_index);
            let imaginary = deterministic_block(block_index + 173);
            let subbands = std::array::from_fn(|band| match block_index {
                0 => Complex64::new(-0.0, 0.0),
                1 => Complex64::new(real[band] * f64::MIN_POSITIVE, imaginary[band]),
                2 => Complex64::new(real[band], imaginary[band] * f64::MIN_POSITIVE),
                _ => Complex64::new(real[band], imaginary[band]),
            });
            synthesize_samples(&subbands, &mut output);

            for (sample_index, actual) in output.iter().enumerate() {
                let mut expected = 0.0;
                for (band, value) in subbands.iter().enumerate() {
                    expected += (value * synthesis_phase(sample_index, band)).re / 64.0;
                }
                assert!(
                    (actual - expected).abs() < 1e-12,
                    "synthesis differs at block {block_index}, sample {sample_index}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn fft_analysis_matches_direct_equation() {
        let mut candidate = ReferenceQmf64F64::new();
        let mut reference = RefAnalysisState::new();
        let mut block_index = 0;

        for history_index in 0..32 {
            compare_block(
                &mut candidate,
                &mut reference,
                &deterministic_block(history_index),
                block_index,
            );
            block_index += 1;
        }
        candidate.reset();
        reference.reset();
        compare_zero_flush(&mut candidate, &mut reference, &mut block_index);

        for signal_index in 0..256 {
            compare_block(
                &mut candidate,
                &mut reference,
                &deterministic_block(signal_index),
                block_index,
            );
            block_index += 1;
        }

        for (impulse_index, position) in IMPULSE_POSITIONS.iter().copied().enumerate() {
            let amplitude = if impulse_index % 2 == 0 { 1.0 } else { -0.5 };
            let mut impulse = [0.0; QMF_BANDS];
            impulse[position] = amplitude;
            compare_block(&mut candidate, &mut reference, &impulse, block_index);
            block_index += 1;
        }
        compare_zero_flush(&mut candidate, &mut reference, &mut block_index);

        candidate.reset();
        reference.reset();
        for (impulse_index, position) in IMPULSE_POSITIONS.iter().copied().enumerate() {
            let amplitude = if impulse_index % 2 == 0 { -1.0 } else { 0.25 };
            let mut impulse = [0.0; QMF_BANDS];
            impulse[position] = amplitude;
            compare_block(&mut candidate, &mut reference, &impulse, block_index);
            block_index += 1;
        }
        compare_zero_flush(&mut candidate, &mut reference, &mut block_index);

        assert_eq!(block_index, 346, "the regression corpus size changed");
    }
}
