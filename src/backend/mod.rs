//! Pluggable acoustic model backends.
//!
//! Implement [`AcousticBackend`] to run your own PyTorch-exported ONNX checkpoints or pure-Rust
//! inference models inside [`TtsEngine`](crate::TtsEngine) without changing downstream synthesis,
//! streaming, or audio post-processing code. When the `backend-ort` feature is enabled,
//! `KokoroOnnxBackend` provides out-of-the-box ONNX Runtime CPU inference.

#[cfg(feature = "backend-ort")]
pub mod kokoro_onnx;

#[cfg(feature = "backend-ort")]
pub use kokoro_onnx::KokoroOnnxBackend;

use crate::error::Result;
use crate::voice::STYLE_DIM;

/// Abstraction over an acoustic TTS model backend.
///
/// Implementing this trait lets downstream applications or future model versions
/// swap out the inference engine (for example, a custom PyTorch-exported ONNX
/// checkpoint or a pure-Rust `candle` model) without changing [`TtsEngine`](crate::TtsEngine).
pub trait AcousticBackend: Send + Sync {
    /// Output audio sample rate in Hz (e.g. `24_000`).
    fn sample_rate(&self) -> u32;

    /// Maximum unpadded token length supported in a single forward pass.
    fn max_tokens(&self) -> usize;

    /// Synthesizes raw mono waveform samples for a sequence of unpadded token IDs.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Inference`](crate::CadenziaError::Inference) if backend
    /// inference fails.
    fn synthesize_tokens(
        &self,
        unpadded_tokens: &[i64],
        style: &[f32; STYLE_DIM],
        speed: f32,
    ) -> Result<Vec<f32>>;
}
