//! Audio buffers, silence trimming, crossfading, loudness normalization, and WAV export.

use std::f32::consts::PI;
#[cfg(feature = "wav")]
use std::io::Cursor;
#[cfg(feature = "wav")]
use std::path::Path;

#[cfg(feature = "wav")]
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
                (clamped * i16::MAX as f32).round() as i16
            })
            .collect()
    }

    /// Writes the audio buffer as a 16-bit mono PCM WAV file.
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
}

/// Trims leading and trailing near-silence while keeping a small padded margin
/// and applying a 5 ms cosine fade at both edges to prevent clicks.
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
    apply_edge_fade(&mut trimmed, sample_rate, 5.0);
    trimmed
}

/// Applies a short raised-cosine fade-in and fade-out to avoid boundary clicks.
pub fn apply_edge_fade(samples: &mut [f32], sample_rate: u32, fade_ms: f32) {
    let fade_len = ((sample_rate as f32 * fade_ms) / 1000.0).round() as usize;
    let fade_len = fade_len.min(samples.len() / 2);
    if fade_len == 0 {
        return;
    }

    for i in 0..fade_len {
        let t = i as f32 / fade_len as f32;
        let gain = 0.5 * (1.0 - (PI * t).cos());
        samples[i] *= gain;
        let tail_idx = samples.len() - 1 - i;
        samples[tail_idx] *= gain;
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
        dst[dst_start + i] = dst[dst_start + i] * fade_out + src[i] * fade_in;
    }
    dst.extend_from_slice(&src[overlap..]);
}

/// Normalizes audio toward `target_rms_db` (dBFS) and applies a smooth `tanh` soft-limiter
/// below `0.98` so loud peaks never harshly clip.
pub fn normalize_and_limit(samples: &mut [f32], target_rms_db: Option<f32>) {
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

    // Soft-knee limiter above 0.90 toward 0.98 ceiling.
    const KNEE: f32 = 0.90;
    const HEADROOM: f32 = 0.08;
    for s in samples.iter_mut() {
        let abs = s.abs();
        if abs > KNEE {
            let excess = (abs - KNEE) / HEADROOM;
            let limited = KNEE + HEADROOM * excess.tanh();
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
}
