//! **Cadenzia** — a fast, local, zero-GPL Rust text-to-speech library.
//!
//! Designed around a clean, composable pipeline:
//!
//! ```text
//! raw text ─▶ TextNormalizer ─▶ Phonemizer (+ EnglishOovFallback) ─▶ AcousticBackend ─▶ DSP / PCM
//! ```
//!
//! Ship natural-sounding CPU speech synthesis today using Apache-2.0 Kokoro-82M ONNX weights
//! (`backend-ort` + `KokoroOnnxBackend`), and plug in custom-trained ONNX checkpoints or
//! pure-Rust inference backends later via [`AcousticBackend`] without changing application code.
//!
//! # Quickstart
//!
//! Drop-in default setup (`TtsEngine::load()` auto-discovers local models and, with `download`,
//! fetches verified weights on first run):
//!
//! ```no_run
//! use cadenzia::TtsEngine;
//!
//! fn main() -> cadenzia::Result<()> {
//!     #[cfg(feature = "backend-ort")]
//!     {
//!         let engine = TtsEngine::load()?;
//!
//!         #[cfg(feature = "playback")]
//!         engine.speak("Hello from Cadenzia! It costs $0.00 locally.")?;
//!
//!         #[cfg(feature = "wav")]
//!         engine.say("Hello from Cadenzia! It costs $0.00 locally.")?.save_wav("out.wav")?;
//!     }
//!     Ok(())
//! }
//! ```
//!
//! Or customize paths, voice blending, speed, and pauses explicitly:
//!
//! ```no_run
//! use cadenzia::{TtsEngine, VoiceParams};
//!
//! fn main() -> cadenzia::Result<()> {
//!     #[cfg(feature = "backend-ort")]
//!     {
//!         let engine = TtsEngine::builder()
//!             .model_path("models/kokoro-v1.0.int8.onnx")
//!             .voices_path("models/voices-v1.0.bin")
//!             .build()?;
//!
//!         let params = VoiceParams::warm_narrator().speed(1.05).pause_scale(1.1);
//!         let audio = engine.synthesize(
//!             "Hello from Cadenzia! It costs $0.00 locally.",
//!             &params,
//!         )?;
//!
//!         #[cfg(feature = "wav")]
//!         audio.save_wav("out.wav")?;
//!     }
//!     Ok(())
//! }
//! ```
//!
//! # Choosing a Synthesis / Streaming API
//!
//! | API | Best for | Behavior |
//! | :--- | :--- | :--- |
//! | [`TtsEngine::synthesize`] | Batch WAV / file export | Synthesizes all chunks, applies RMS normalization & crossfading, returns [`AudioBuffer`] |
//! | [`TtsEngine::stream`] | Simple borrowed pull loop | Lazily yields [`AudioChunk`]s clause-by-clause (`'a` borrow) |
//! | [`TtsEngine::stream_owned`] | Moving work to a thread | `'static` owned iterator with cooperative [`StreamCancelHandle`] |
//! | [`TtsEngine::stream_background`] | Pre-buffering ahead of playback | Spawns a bounded `cadenzia-synth` worker thread; cancels cleanly on drop |
//! | [`TtsEngine::live_stream`] | LLM token deltas & agents | FIFO `LiveStream` (`push_text` / `flush` / `finish`) yielding ordered [`AudioChunk`]s |
//! | `speak_blocking` / `speak_async` / `live_playback` | Direct OS speakers (`playback`) | Non-blocking playback (`PlaybackHandle` / `LivePlayback`) with instant `stop()` barge-in |
//!
//! # Live Token-Delta Streaming
//!
//! ```no_run
//! use std::sync::Arc;
//! use cadenzia::{TtsEngine, VoiceParams};
//!
//! fn speak_tokens(engine: Arc<TtsEngine>) -> cadenzia::Result<()> {
//!     let params = VoiceParams::conversational();
//!     let (writer, reader) = engine.live_stream(params.clone())?.split();
//!
//!     std::thread::spawn(move || {
//!         for token in ["Hello ", "from ", "Cadenzia! ", "Streaming works cleanly."] {
//!             if writer.push_text(token).is_err() {
//!                 break;
//!             }
//!         }
//!         writer.finish();
//!     });
//!
//!     for chunk in reader {
//!         let chunk = chunk?;
//!         let _pcm = &chunk.samples; // 24 kHz mono f32 PCM
//!     }
//!
//!     #[cfg(feature = "playback")]
//!     {
//!         let live = engine.live_playback(params)?;
//!         live.push_text("Interruptible spoken greeting.")?;
//!         live.finish()?; // Or call `live.stop()` anytime for instant barge-in
//!     }
//!     Ok(())
//! }
//! ```
//!
//! # Inline Pauses & Pronunciation Controls
//!
//! - **Explicit pauses:** Embed `[pause:400ms]` or `[pause:0.5s]` anywhere in input text (honored
//!   verbatim regardless of `pause_scale`).
//! - **Inline IPA overrides:** Embed `[Cadenzia](/kədˈɛnziə/)` directly in prose, or register
//!   engine-wide defaults with [`TtsEngineBuilder::pronunciation_override`] and
//!   [`TtsEngineBuilder::ipa_override`].
//! - **Curated presets:** Start with [`VoiceParams::warm_narrator`],
//!   [`VoiceParams::crisp_assistant`], [`VoiceParams::conversational`], or
//!   [`VoiceParams::british_narrator`], or blend any loaded speaker vectors via [`VoiceParams::blend`].
//!
//! # Plugging in a Custom `AcousticBackend`
//!
//! Implement [`AcousticBackend`] (optionally paired with custom [`TextNormalizer`] and
//! [`Phonemizer`] implementations) to run custom weights or pure-Rust models:
//!
//! ```
//! use std::sync::Arc;
//! use cadenzia::{
//!     AcousticBackend, Dialect, Phonemizer, Result, STYLE_DIM, TtsEngine, VoiceData,
//!     VoiceParams, VoiceStore,
//! };
//!
//! struct SineBackend;
//!
//! impl AcousticBackend for SineBackend {
//!     fn sample_rate(&self) -> u32 {
//!         24_000
//!     }
//!     fn max_tokens(&self) -> usize {
//!         510
//!     }
//!     fn synthesize_tokens(
//!         &self,
//!         unpadded_tokens: &[i64],
//!         _style: &[f32; STYLE_DIM],
//!         speed: f32,
//!     ) -> Result<Vec<f32>> {
//!         let len = ((unpadded_tokens.len() * 120) as f32 / speed).round() as usize;
//!         Ok((0..len.max(64))
//!             .map(|i| 0.2 * (i as f32 * 0.05).sin())
//!             .collect())
//!     }
//! }
//!
//! struct SimplePhonemizer;
//!
//! impl Phonemizer for SimplePhonemizer {
//!     fn phonemize(&self, _text: &str, _dialect: Dialect) -> Result<String> {
//!         Ok("həlˈO".into())
//!     }
//! }
//!
//! fn main() -> Result<()> {
//!     let mut voices = VoiceStore::new();
//!     voices.insert("custom", VoiceData::new(vec![[0.5_f32; STYLE_DIM]])?);
//!
//!     let engine = TtsEngine::builder()
//!         .with_backend(Arc::new(SineBackend))
//!         .with_voice_store(voices)
//!         .with_phonemizer(Arc::new(SimplePhonemizer))
//!         .build()?;
//!
//!     let audio = engine.synthesize("Custom model audio.", &VoiceParams::new("custom"))?;
//!     assert_eq!(audio.sample_rate, 24_000);
//!     assert!(audio.duration_secs() > 0.0);
//!     Ok(())
//! }
//! ```
//!
//! # Cargo Features & Cross-Platform Audio
//!
//! | Feature | Default | Enables |
//! | :--- | :--- | :--- |
//! | `backend-ort` | Yes | `KokoroOnnxBackend` ONNX Runtime inference (`ort`) |
//! | `ort-download-binaries` | Yes | Automatically downloads prebuilt ONNX Runtime binaries via `ort` |
//! | `ort-load-dynamic` | No | Loads a system/bundled `onnxruntime` shared library dynamically at runtime |
//! | `ort-copy-dylibs` | No | Copies locally provided `onnxruntime` shared libraries beside build output (offline builds) |
//! | `wav` | Yes | `AudioBuffer::save_wav` and `AudioBuffer::to_wav_bytes` (`hound`) |
//! | `download` | No | `TtsEngineBuilder::auto_download`, `DownloadOptions`, OS root CAs (`ureq` + `sha2`) |
//! | `playback` | No | OS speaker playback via `AudioPlayer`, `PlaybackHandle`, and `LivePlayback` (`rodio`) |
//! | `cli` | No | Enables `download` and builds the `cadenzia-fetch` asset installer binary |
//!
//! Zero-friction discovery: call [`TtsEngineBuilder::auto_discover`] (optionally chained with
//! `TtsEngineBuilder::auto_download` or `TtsEngineBuilder::auto_download_with`) to check
//! `CADENZIA_MODEL_PATH`/`CADENZIA_VOICES_PATH`, `CADENZIA_MODEL_DIR`, `./models/`,
//! `CADENZIA_CACHE_DIR`, and the platform cache directory automatically.
//!
//! - **Cross-platform playback (`playback`):** Windows uses native WASAPI and macOS uses `CoreAudio`
//!   with zero extra system dependencies; Linux uses ALSA / `PulseAudio` / `PipeWire` (requires
//!   `libasound2-dev` and `pkg-config` at build time when `playback` is enabled). Core synthesis
//!   without `playback` requires zero audio system dependencies.
//! - **Licensing:** Cadenzia's crate code and pure-Rust `misaki-rs` G2P frontend (`default-features = false`)
//!   are **MIT-licensed** with zero `espeak-ng` / GPL dependencies; Kokoro v1.0 ONNX weights are
//!   Apache-2.0 and loaded at runtime.

pub mod assets;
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

pub use assets::{
    DEFAULT_MODEL_FILENAME, DEFAULT_VOICES_FILENAME, DiscoveredAssets, ENV_CACHE_DIR,
    ENV_MODEL_DIR, ENV_MODEL_PATH, ENV_VOICES_PATH, discover_assets, platform_cache_dir,
};
pub use audio::{AudioBuffer, AudioChunk};
pub use backend::AcousticBackend;
#[cfg(feature = "backend-ort")]
pub use backend::KokoroOnnxBackend;
#[cfg(feature = "download")]
pub use download::{DownloadOptions, DownloadProgress};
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
