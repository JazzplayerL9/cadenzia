//! **Cadenzia** — a fast, local, zero-GPL Rust text-to-speech library.
//!
//! Designed around a clean pipeline (`TextNormalizer` -> pure-Rust `Phonemizer` ->
//! swappable `AcousticBackend` -> audio post-processing) so you can ship natural-sounding
//! CPU speech synthesis today with Apache-2.0 Kokoro-82M ONNX weights, and drop in your
//! own custom-trained weights later without changing downstream application code.
//!
//! # Quickstart
//!
//! ```no_run
//! use cadenzia::{TtsEngine, VoiceParams};
//!
//! fn main() -> cadenzia::Result<()> {
//!     let engine = TtsEngine::builder()
//!         .model_path("models/kokoro-v1.0.int8.onnx")
//!         .voices_path("models/voices-v1.0.bin")
//!         .build()?;
//!
//!     let params = VoiceParams::new("af_heart")
//!         .blend("af_bella", 0.3)
//!         .speed(1.05)
//!         .pause_scale(1.1);
//!
//!     let audio = engine.synthesize("Hello from Cadenzia! It costs $0.00 locally.", &params)?;
//!     #[cfg(feature = "wav")]
//!     audio.save_wav("out.wav")?;
//!     Ok(())
//! }
//! ```

pub mod audio;
pub mod backend;
#[cfg(feature = "download")]
pub mod download;
pub mod engine;
pub mod error;
pub mod g2p;
pub mod oov;
#[cfg(feature = "playback")]
pub mod playback;
pub mod text;
pub mod vocab;
pub mod voice;

pub use audio::{AudioBuffer, AudioChunk};
pub use backend::AcousticBackend;
#[cfg(feature = "backend-ort")]
pub use backend::KokoroOnnxBackend;
pub use engine::{
    BackgroundStream, LiveStream, LiveStreamReader, LiveStreamWriter, OwnedSynthesisStream,
    StreamCancelHandle, SynthesisStream, TtsEngine, TtsEngineBuilder,
};
pub use error::{CadenziaError, Result};
pub use g2p::{Dialect, MisakiPhonemizer, Phonemizer};
pub use oov::EnglishOovFallback;
#[cfg(feature = "playback")]
pub use playback::{AudioPlayer, LivePlayback, PlaybackHandle};
pub use text::{DefaultNormalizer, PauseKind, TextChunk, TextNormalizer, TextStreamBuffer};
pub use voice::{STYLE_DIM, VoiceData, VoiceParams, VoiceStore};
