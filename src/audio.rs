//! Audio buffers, silence trimming, crossfading, loudness normalization, resampling, and WAV export.
//!
//! Synthesis outputs mono floating-point PCM (`f32` in `[-1.0, 1.0]`, `24 kHz` for Kokoro v1.0).
//! Chunk boundaries use [`trim_silence`] (with `6 ms` fade-in and `14 ms` fade-out) paired with
//! equal-power cosine [`append_with_crossfade`], RMS loudness [`normalize_and_limit`] with a
//! `tanh` soft-knee ceiling below `0.98`, and pure-Rust windowed-sinc [`resample_mono`].
//!
//! # Example
//!
//! ```
//! use cadenzia::audio::{normalize_and_limit, resample_mono};
//!
//! let mut samples = vec![0.25_f32; 240];
//! normalize_and_limit(&mut samples, Some(-18.0));
//! let upsampled = resample_mono(&samples, 24_000, 48_000)?;
//! assert_eq!(upsampled.len(), 480);
//! # Ok::<(), cadenzia::CadenziaError>(())
//! ```

use std::f32::consts::PI;
#[cfg(feature = "wav")]
use std::io::Cursor;
#[cfg(feature = "wav")]
use std::path::Path;

use crate::error::{CadenziaError, Result};

/// Complete synthesized mono PCM audio buffer (`f32` in `[-1.0, 1.0]`).
#[derive(Debug, Clone)]
pub struct AudioBuffer {
    /// Mono floating-point audio samples.
    pub samples: Vec<f32>,
    /// Sample rate in Hz (e.g. `24_000` for Kokoro).
    pub sample_rate: u32,
}

impl AudioBuffer {
    /// Duration of the audio buffer in seconds.
    #[must_use]
    pub fn duration_secs(&self) -> f32 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.samples.len() as f32 / self.sample_rate as f32
    }

    /// Resamples this buffer to `target_sample_rate` Hz using a pure-Rust windowed-sinc filter.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::InvalidParameter`] if either sample rate is `0`.
    pub fn resample(&self, target_sample_rate: u32) -> Result<Self> {
        let samples = resample_mono(&self.samples, self.sample_rate, target_sample_rate)?;
        Ok(Self {
            samples,
            sample_rate: target_sample_rate,
        })
    }

    /// Converts `[-1.0, 1.0]` `f32` samples to signed 16-bit PCM.
    #[must_use]
    pub fn to_i16_pcm(&self) -> Vec<i16> {
        self.samples
            .iter()
            .map(|&s| {
                let clamped = if s.is_finite() {
                    s.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                (clamped * f32::from(i16::MAX)).round() as i16
            })
            .collect()
    }

    /// Writes the audio buffer as a 16-bit mono PCM WAV file.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Audio`] if the WAV file cannot be created or written.
    #[cfg(feature = "wav")]
    pub fn save_wav(&self, path: impl AsRef<Path>) -> Result<()> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: self.sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec)
            .map_err(|e| CadenziaError::Audio(format!("failed to create WAV file: {e}")))?;
        for sample in self.to_i16_pcm() {
            writer
                .write_sample(sample)
                .map_err(|e| CadenziaError::Audio(format!("failed to write WAV sample: {e}")))?;
        }
        writer
            .finalize()
            .map_err(|e| CadenziaError::Audio(format!("failed to finalize WAV file: {e}")))?;
        Ok(())
    }

    /// Encodes the audio buffer into an in-memory 16-bit mono PCM WAV byte vector.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Audio`] if WAV encoding fails.
    #[cfg(feature = "wav")]
    pub fn to_wav_bytes(&self) -> Result<Vec<u8>> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: self.sample_rate,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut writer = hound::WavWriter::new(&mut cursor, spec)
                .map_err(|e| CadenziaError::Audio(format!("failed to init WAV writer: {e}")))?;
            for sample in self.to_i16_pcm() {
                writer.write_sample(sample).map_err(|e| {
                    CadenziaError::Audio(format!("failed to write WAV sample: {e}"))
                })?;
            }
            writer
                .finalize()
                .map_err(|e| CadenziaError::Audio(format!("failed to finalize WAV bytes: {e}")))?;
        }
        Ok(cursor.into_inner())
    }
}

/// A single synthesized audio chunk yielded by [`SynthesisStream`](crate::SynthesisStream).
#[derive(Debug, Clone)]
pub struct AudioChunk {
    /// Mono floating-point audio samples for this chunk (including trailing pause if any).
    pub samples: Vec<f32>,
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Normalized text corresponding to this chunk.
    pub text: String,
    /// Zero-based index of this chunk within the stream.
    pub index: usize,
}

impl AudioChunk {
    /// Duration of this chunk in seconds.
    #[must_use]
    pub fn duration_secs(&self) -> f32 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.samples.len() as f32 / self.sample_rate as f32
    }

    /// Resamples this chunk to `target_sample_rate` Hz using a pure-Rust windowed-sinc filter.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::InvalidParameter`] if either sample rate is `0`.
    pub fn resample(&self, target_sample_rate: u32) -> Result<Self> {
        let samples = resample_mono(&self.samples, self.sample_rate, target_sample_rate)?;
        Ok(Self {
            samples,
            sample_rate: target_sample_rate,
            text: self.text.clone(),
            index: self.index,
        })
    }
}

/// Resamples mono PCM `samples` from `src_rate` Hz to `dst_rate` Hz using a
/// Hann-windowed sinc interpolation filter with automatic anti-aliasing when downsampling.
///
/// # Errors
///
/// Returns [`CadenziaError::InvalidParameter`] if `src_rate` or `dst_rate` is `0`.
pub fn resample_mono(samples: &[f32], src_rate: u32, dst_rate: u32) -> Result<Vec<f32>> {
    const HALF_WIDTH: f64 = 8.0;

    if src_rate == 0 || dst_rate == 0 {
        return Err(CadenziaError::InvalidParameter(format!(
            "sample rates must be non-zero (got {src_rate} -> {dst_rate})"
        )));
    }
    if src_rate == dst_rate || samples.is_empty() {
        return Ok(samples.to_vec());
    }

    let cutoff = (f64::from(dst_rate) / f64::from(src_rate)).min(1.0);
    let half_support = (HALF_WIDTH / cutoff).ceil() as isize;
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let out_len = ((samples.len() as u64 * u64::from(dst_rate) + u64::from(src_rate) / 2)
        / u64::from(src_rate))
    .max(1) as usize;

    let mut out = Vec::with_capacity(out_len);
    for out_idx in 0..out_len {
        let pos = out_idx as f64 * ratio;
        let center = pos.floor() as isize;
        let start = (center - half_support + 1).max(0);
        let end = (center + half_support).min(samples.len() as isize - 1);

        let mut acc = 0.0_f64;
        let mut w_sum = 0.0_f64;
        for j in start..=end {
            let dx = pos - j as f64;
            let scaled = dx * cutoff;
            if scaled.abs() >= HALF_WIDTH {
                continue;
            }
            let sinc = if dx.abs() < 1e-9 {
                cutoff
            } else {
                let pi_x = std::f64::consts::PI * dx;
                (pi_x * cutoff).sin() / pi_x
            };
            let win = f64::midpoint(1.0, (std::f64::consts::PI * scaled / HALF_WIDTH).cos());
            let w = sinc * win;
            acc = f64::mul_add(f64::from(samples[j as usize]), w, acc);
            w_sum += w;
        }

        let sample = if w_sum.abs() > 1e-12 {
            (acc / w_sum) as f32
        } else {
            0.0
        };
        out.push(sample);
    }

    Ok(out)
}

/// Trims leading and trailing near-silence while keeping a small padded margin
/// and applying a gentle asymmetric cosine fade (`6 ms` in, `14 ms` out) to prevent clicks.
#[must_use]
pub fn trim_silence(samples: &[f32], sample_rate: u32, threshold: f32, pad_ms: f32) -> Vec<f32> {
    if samples.is_empty() {
        return Vec::new();
    }

    let first = samples.iter().position(|&s| s.abs() > threshold);
    let last = samples.iter().rposition(|&s| s.abs() > threshold);

    let (Some(first_idx), Some(last_idx)) = (first, last) else {
        return Vec::new();
    };

    let pad_samples = ((sample_rate as f32 * pad_ms) / 1000.0).round() as usize;
    let start = first_idx.saturating_sub(pad_samples);
    let end = (last_idx + 1 + pad_samples).min(samples.len());

    let mut trimmed = samples[start..end].to_vec();
    apply_asymmetric_fade(&mut trimmed, sample_rate, 6.0, 14.0);
    trimmed
}

/// Applies a short raised-cosine fade-in and fade-out to avoid boundary clicks.
pub fn apply_edge_fade(samples: &mut [f32], sample_rate: u32, fade_ms: f32) {
    apply_asymmetric_fade(samples, sample_rate, fade_ms, fade_ms);
}

/// Applies independent raised-cosine fade-in and fade-out durations to avoid boundary clicks.
pub fn apply_asymmetric_fade(
    samples: &mut [f32],
    sample_rate: u32,
    fade_in_ms: f32,
    fade_out_ms: f32,
) {
    if samples.len() < 2 || sample_rate == 0 {
        return;
    }
    let half = samples.len() / 2;
    let fade_in_len = (((sample_rate as f32 * fade_in_ms) / 1000.0).round() as usize).min(half);
    let fade_out_len = (((sample_rate as f32 * fade_out_ms) / 1000.0).round() as usize).min(half);

    for (i, s) in samples.iter_mut().take(fade_in_len).enumerate() {
        let t = i as f32 / fade_in_len as f32;
        *s *= 0.5 * (1.0 - (PI * t).cos());
    }
    for i in 0..fade_out_len {
        let t = i as f32 / fade_out_len as f32;
        let tail_idx = samples.len() - 1 - i;
        samples[tail_idx] *= 0.5 * (1.0 - (PI * t).cos());
    }
}

/// Appends `src` onto `dst` using an equal-power cosine crossfade over `crossfade_samples`.
pub fn append_with_crossfade(dst: &mut Vec<f32>, src: &[f32], crossfade_samples: usize) {
    if src.is_empty() {
        return;
    }
    let overlap = crossfade_samples.min(dst.len()).min(src.len());
    if overlap == 0 {
        dst.extend_from_slice(src);
        return;
    }

    let dst_start = dst.len() - overlap;
    for i in 0..overlap {
        let t = (i as f32 + 0.5) / overlap as f32;
        let fade_out = (0.5 * PI * t).cos();
        let fade_in = (0.5 * PI * t).sin();
        dst[dst_start + i] = src[i].mul_add(fade_in, dst[dst_start + i] * fade_out);
    }
    dst.extend_from_slice(&src[overlap..]);
}

/// Normalizes audio toward `target_rms_db` (dBFS) and applies a smooth `tanh` soft-limiter
/// below `0.98` so loud peaks never harshly clip.
pub fn normalize_and_limit(samples: &mut [f32], target_rms_db: Option<f32>) {
    // Soft-knee limiter above 0.90 toward 0.98 ceiling.
    const KNEE: f32 = 0.90;
    const HEADROOM: f32 = 0.08;

    if samples.is_empty() {
        return;
    }

    // Sanitize any non-finite samples first.
    for s in samples.iter_mut() {
        if !s.is_finite() {
            *s = 0.0;
        }
    }

    if let Some(target_db) = target_rms_db {
        let sum_sq: f64 = samples
            .iter()
            .map(|&s| {
                let v = f64::from(s);
                v * v
            })
            .sum();
        let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
        if rms > 1e-6 {
            let target_rms = 10.0_f32.powf(target_db / 20.0);
            // Cap boost at +24 dB to avoid amplifying pure silence/noise floors.
            let gain = (target_rms / rms).min(15.85);
            for s in samples.iter_mut() {
                *s *= gain;
            }
        }
    }

    for s in samples.iter_mut() {
        let abs = s.abs();
        if abs > KNEE {
            let excess = (abs - KNEE) / HEADROOM;
            let limited = HEADROOM.mul_add(excess.tanh(), KNEE);
            *s = s.signum() * limited;
        }
    }
}

/// Appends silence of `pause_ms` milliseconds at `sample_rate`.
pub fn append_pause(dst: &mut Vec<f32>, sample_rate: u32, pause_ms: f32) {
    if pause_ms <= 0.0 {
        return;
    }
    let count = ((sample_rate as f32 * pause_ms) / 1000.0).round() as usize;
    if count > 0 {
        dst.resize(dst.len() + count, 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trims_silence_preserving_margin() {
        let mut sig = vec![0.0_f32; 2400];
        sig.extend(vec![0.5_f32; 1200]);
        sig.extend(vec![0.0_f32; 2400]);

        let trimmed = trim_silence(&sig, 24_000, 0.005, 10.0);
        // 1200 active + 2*240 pad = 1680
        assert_eq!(trimmed.len(), 1680);
    }

    #[test]
    fn normalizes_and_limits_without_clipping() {
        let mut sig = vec![0.05_f32, -0.05, 2.0, -2.0];
        normalize_and_limit(&mut sig, Some(-18.0));
        assert!(sig.iter().all(|s| s.is_finite() && s.abs() <= 0.985));
    }

    #[cfg(feature = "wav")]
    #[test]
    fn encodes_valid_wav_bytes() {
        let buf = AudioBuffer {
            samples: vec![0.0, 0.25, -0.25, 0.0],
            sample_rate: 24_000,
        };
        let wav = buf.to_wav_bytes().unwrap();
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
    }

    #[test]
    fn resamples_identity_upsample_and_downsample_cleanly() {
        let sr = 24_000_u32;
        let samples: Vec<f32> = (0..sr as usize)
            .map(|i| 0.5 * (2.0 * PI * 440.0 * (i as f32 / sr as f32)).sin())
            .collect();
        let buf = AudioBuffer {
            samples: samples.clone(),
            sample_rate: sr,
        };

        // Identity
        let same = buf.resample(24_000).unwrap();
        assert_eq!(same.samples, samples);

        // 24k -> 48k and 44.1k upsampling
        for target_sr in [48_000_u32, 44_100, 16_000] {
            let resampled = buf.resample(target_sr).unwrap();
            assert_eq!(resampled.sample_rate, target_sr);
            assert_eq!(resampled.samples.len(), target_sr as usize);
            assert!(resampled.samples.iter().all(|s| s.is_finite()));

            // Compare interior region (avoiding half-filter-width edges) against exact 440Hz sine.
            let margin = (target_sr / 100) as usize;
            let mut sq_err = 0.0_f64;
            let mut count = 0_usize;
            for (i, &actual) in resampled.samples[margin..resampled.samples.len() - margin]
                .iter()
                .enumerate()
            {
                let t = (i + margin) as f64 / f64::from(target_sr);
                let expected = 0.5 * (2.0 * std::f64::consts::PI * 440.0 * t).sin();
                let diff = f64::from(actual) - expected;
                sq_err = diff.mul_add(diff, sq_err);
                count += 1;
            }
            let rmse = (sq_err / count as f64).sqrt();
            assert!(
                rmse < 0.01,
                "resampling 24k -> {target_sr} RMSE too high: {rmse}"
            );
        }

        // Zero sample rate rejected
        assert!(buf.resample(0).is_err());
    }

    #[test]
    fn pcm_conversion_duration_save_and_short_resampling() {
        let buf = AudioBuffer {
            samples: vec![0.0, 1.0, -1.0, 2.0, -2.0, f32::NAN],
            sample_rate: 24_000,
        };
        assert_eq!(
            buf.to_i16_pcm(),
            vec![0, i16::MAX, -i16::MAX, i16::MAX, -i16::MAX, 0]
        );
        assert!((buf.duration_secs() - (6.0 / 24_000.0)).abs() < 1e-6);

        let zero_rate = AudioBuffer {
            samples: vec![0.1],
            sample_rate: 0,
        };
        assert_eq!(zero_rate.duration_secs(), 0.0);

        let chunk = AudioChunk {
            samples: vec![0.25; 240],
            sample_rate: 24_000,
            text: "hi".into(),
            index: 0,
        };
        assert!((chunk.duration_secs() - 0.01).abs() < 1e-6);
        let up = chunk.resample(48_000).unwrap();
        assert_eq!(up.samples.len(), 480);
        let down = chunk.resample(16_000).unwrap();
        assert_eq!(down.samples.len(), 160);
        assert!(down.samples.iter().all(|s| s.is_finite()));
    }

    #[cfg(feature = "wav")]
    #[cfg_attr(miri, ignore)]
    #[test]
    fn save_wav_writes_riff_file() {
        let buf = AudioBuffer {
            samples: vec![0.0, 0.25, -0.25],
            sample_rate: 24_000,
        };
        let wav_path =
            std::env::temp_dir().join(format!("cadenzia_audio_test_{}.wav", std::process::id()));
        buf.save_wav(&wav_path).unwrap();
        let raw = std::fs::read(&wav_path).unwrap();
        assert!(raw.len() > 44 && &raw[..4] == b"RIFF");
        let _ = std::fs::remove_file(&wav_path);
    }

    #[test]
    fn fades_crossfades_and_pauses_behave_accurately() {
        let mut sig = vec![1.0_f32; 2_000];
        apply_asymmetric_fade(&mut sig, 24_000, 5.0, 15.0);
        assert!(sig[0].abs() < 1e-6);
        assert!(sig[1999].abs() < 1e-6);
        assert!((sig[1_000] - 1.0).abs() < 1e-6);
        // Asymmetric tail (15 ms = 360 samples) stays attenuated further from the end than head (5 ms = 120).
        assert!(sig[200] > 0.99);
        assert!(sig[1800] < 0.90);

        let mut tiny = vec![0.5_f32];
        apply_edge_fade(&mut tiny, 24_000, 5.0);
        assert_eq!(tiny, vec![0.5]);

        let mut dst = vec![1.0_f32; 100];
        let src = vec![1.0_f32; 100];
        append_with_crossfade(&mut dst, &src, 20);
        assert_eq!(dst.len(), 180);
        // At equal-power midpoint (t ≈ 0.5), sin(pi/4)+cos(pi/4) ≈ sqrt(2) ≈ 1.414
        assert!(dst[90] > 1.3 && dst[90] < 1.45);
        append_with_crossfade(&mut dst, &[], 20);
        assert_eq!(dst.len(), 180);

        let mut pause_dst = Vec::new();
        append_pause(&mut pause_dst, 24_000, 0.0);
        assert_eq!(pause_dst, Vec::<f32>::new());
        append_pause(&mut pause_dst, 24_000, 10.0);
        assert_eq!(pause_dst.len(), 240);
        assert!(pause_dst.iter().all(|&s| s == 0.0));
    }
}
