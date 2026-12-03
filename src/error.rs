//! Error and result types for Cadenzia.
//!
//! Covers I/O, ONNX model loading/inference, `.npz`/`.npy` voice parsing, parameter validation,
//! empty-input checks, G2P conversion, WAV/audio failures, and (when the `download` feature is
//! enabled) HTTP fetch and SHA-256 verification errors via [`CadenziaError`].

use thiserror::Error;

/// Errors returned by Cadenzia operations.
#[derive(Debug, Error)]
pub enum CadenziaError {
    /// Underlying filesystem or I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Failed to initialize or load an acoustic model.
    #[error("model load error: {0}")]
    ModelLoad(String),

    /// Failed during acoustic model inference.
    #[error("inference error: {0}")]
    Inference(String),

    /// Voice archive or embedding tensor has an unexpected format.
    #[error("voice format error: {0}")]
    VoiceFormat(String),

    /// Requested speaker voice ID was not found in the loaded voice store.
    #[error("voice not found: '{0}'")]
    VoiceNotFound(String),

    /// Caller supplied an out-of-range or invalid synthesis parameter.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    /// Input text produced no speakable chunks or tokens.
    #[error("input text produced no speakable speech")]
    EmptyInput,

    /// Grapheme-to-phoneme conversion failed.
    #[error("phonemizer error: {0}")]
    Phonemizer(String),

    /// Audio encoding or post-processing failed.
    #[error("audio error: {0}")]
    Audio(String),

    /// Downloading model assets failed.
    #[cfg(feature = "download")]
    #[error("download error: {0}")]
    Download(String),

    /// Downloaded or cached asset failed SHA-256 verification.
    #[cfg(feature = "download")]
    #[error("checksum mismatch: expected {expected}, got {actual}")]
    ChecksumMismatch {
        /// Expected hex-encoded SHA-256 digest.
        expected: String,
        /// Actual computed hex-encoded SHA-256 digest.
        actual: String,
    },
}

/// Convenience result alias for Cadenzia.
pub type Result<T> = std::result::Result<T, CadenziaError>;
