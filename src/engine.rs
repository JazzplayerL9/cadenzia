//! High-level [`TtsEngine`] builder, one-shot synthesis, and streaming APIs.
//!
//! [`TtsEngine`] is `Send + Sync` and designed to be wrapped in an [`Arc`] and shared
//! across worker threads or async runtimes:
//!
//! - [`TtsEngine::synthesize`] generates a single normalized, crossfaded [`AudioBuffer`].
//! - [`TtsEngine::stream`] yields chunks lazily via a borrowed iterator.
//! - [`TtsEngine::stream_owned`] and [`TtsEngine::stream_background`] provide `'static`,
//!   cooperatively cancellable streams ([`StreamCancelHandle`]).
//! - [`TtsEngine::live_stream`] opens an interactive FIFO session ([`LiveStream`]) where
//!   incoming token deltas are buffered at natural clause/sentence boundaries and emitted
//!   in strict input order.

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;

use crate::audio::{
    AudioBuffer, AudioChunk, append_pause, append_with_crossfade, normalize_and_limit, trim_silence,
};
use crate::backend::AcousticBackend;
#[cfg(feature = "backend-ort")]
use crate::backend::KokoroOnnxBackend;
use crate::error::{CadenziaError, Result};
use crate::g2p::{MisakiPhonemizer, Phonemizer};
use crate::text::{
    DEFAULT_MAX_CHUNK_CHARS, DefaultNormalizer, PauseKind, TextChunk, TextNormalizer,
    TextStreamBuffer, chunk_text,
};
use crate::vocab::phonemes_to_tokens;
use crate::voice::{VoiceParams, VoiceStore};

enum ModelSource {
    #[cfg(feature = "backend-ort")]
    Path(PathBuf),
    #[cfg(feature = "backend-ort")]
    Bytes(Vec<u8>),
    Custom(Arc<dyn AcousticBackend>),
}

enum VoicesSource {
    Path(PathBuf),
    Bytes(Vec<u8>),
    Store(VoiceStore),
}

/// Builder for configuring and constructing a [`TtsEngine`].
pub struct TtsEngineBuilder {
    model: Option<ModelSource>,
    voices: Option<VoicesSource>,
    auto_discover: bool,
    #[cfg(feature = "download")]
    auto_download: bool,
    #[cfg(feature = "download")]
    download_options: Option<crate::download::DownloadOptions>,
    #[cfg(feature = "ort-load-dynamic")]
    ort_dylib_path: Option<PathBuf>,
    threads: Option<usize>,
    normalizer: Option<Arc<dyn TextNormalizer>>,
    phonemizer: Option<Arc<dyn Phonemizer>>,
    text_overrides: HashMap<String, String>,
    ipa_overrides: HashMap<String, String>,
    max_chunk_chars: usize,
}

impl fmt::Debug for TtsEngineBuilder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TtsEngineBuilder")
            .field("has_model", &self.model.is_some())
            .field("has_voices", &self.voices.is_some())
            .field("auto_discover", &self.auto_discover)
            .field("threads", &self.threads)
            .field("max_chunk_chars", &self.max_chunk_chars)
            .finish_non_exhaustive()
    }
}

impl TtsEngineBuilder {
    /// Creates a new engine builder with sensible defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            model: None,
            voices: None,
            auto_discover: false,
            #[cfg(feature = "download")]
            auto_download: false,
            #[cfg(feature = "download")]
            download_options: None,
            #[cfg(feature = "ort-load-dynamic")]
            ort_dylib_path: None,
            threads: None,
            normalizer: None,
            phonemizer: None,
            text_overrides: HashMap::new(),
            ipa_overrides: HashMap::new(),
            max_chunk_chars: DEFAULT_MAX_CHUNK_CHARS,
        }
    }

    /// Sets the filesystem path to an ONNX acoustic model (e.g. `kokoro-v1.0.int8.onnx`).
    #[cfg(feature = "backend-ort")]
    #[must_use]
    pub fn model_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.model = Some(ModelSource::Path(path.into()));
        self
    }

    /// Provides an ONNX acoustic model directly from memory.
    #[cfg(feature = "backend-ort")]
    #[must_use]
    pub fn model_bytes(mut self, bytes: impl Into<Vec<u8>>) -> Self {
        self.model = Some(ModelSource::Bytes(bytes.into()));
        self
    }

    /// Sets the filesystem path to a `.npz` speaker voices bundle (e.g. `voices-v1.0.bin`).
    #[must_use]
    pub fn voices_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.voices = Some(VoicesSource::Path(path.into()));
        self
    }

    /// Provides a `.npz` speaker voices bundle directly from memory.
    #[must_use]
    pub fn voices_bytes(mut self, bytes: impl Into<Vec<u8>>) -> Self {
        self.voices = Some(VoicesSource::Bytes(bytes.into()));
        self
    }

    /// Supplies a pre-loaded [`VoiceStore`] directly.
    #[must_use]
    pub fn with_voice_store(mut self, store: VoiceStore) -> Self {
        self.voices = Some(VoicesSource::Store(store));
        self
    }

    /// Enables automatic local discovery of model and voices files via
    /// [`crate::discover_assets`] (`CADENZIA_MODEL_PATH`/`CADENZIA_VOICES_PATH`,
    /// `CADENZIA_MODEL_DIR`, `./models/`, `CADENZIA_CACHE_DIR`, and the platform cache dir)
    /// when explicit paths/stores were not supplied.
    #[must_use]
    pub const fn auto_discover(mut self) -> Self {
        self.auto_discover = true;
        self
    }

    /// Downloads and caches verified Apache-2.0 Kokoro v1.0 assets if model/voices
    /// paths were not explicitly provided.
    #[cfg(feature = "download")]
    #[must_use]
    pub const fn auto_download(mut self) -> Self {
        self.auto_download = true;
        self
    }

    /// Downloads and caches verified Apache-2.0 Kokoro v1.0 assets with custom
    /// [`DownloadOptions`](crate::DownloadOptions) (mirrors, offline mode, progress callback,
    /// or custom cache directory) if model/voices paths were not explicitly provided.
    #[cfg(feature = "download")]
    #[must_use]
    pub fn auto_download_with(mut self, options: crate::download::DownloadOptions) -> Self {
        self.auto_download = true;
        self.download_options = Some(options);
        self
    }

    /// Sets the ONNX Runtime intra-op CPU thread count.
    #[must_use]
    pub const fn threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads);
        self
    }

    /// Specifies an explicit path to a system/bundled `onnxruntime` shared library
    /// (`libonnxruntime.so`, `onnxruntime.dll`, or `libonnxruntime.dylib`) when using
    /// the `ort-load-dynamic` feature.
    #[cfg(feature = "ort-load-dynamic")]
    #[must_use]
    pub fn ort_dylib_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.ort_dylib_path = Some(path.into());
        self
    }

    /// Plugs in a custom [`TextNormalizer`] implementation.
    #[must_use]
    pub fn with_normalizer(mut self, normalizer: Arc<dyn TextNormalizer>) -> Self {
        self.normalizer = Some(normalizer);
        self
    }

    /// Plugs in a custom [`Phonemizer`] implementation.
    #[must_use]
    pub fn with_phonemizer(mut self, phonemizer: Arc<dyn Phonemizer>) -> Self {
        self.phonemizer = Some(phonemizer);
        self
    }

    /// Plugs in a custom [`AcousticBackend`] (e.g. for custom-trained weights or `candle`).
    #[must_use]
    pub fn with_backend(mut self, backend: Arc<dyn AcousticBackend>) -> Self {
        self.model = Some(ModelSource::Custom(backend));
        self
    }

    /// Adds a case-insensitive whole-word text replacement applied before phonemization
    /// (e.g. `"kubectl"` -> `"kube control"`).
    #[must_use]
    pub fn pronunciation_override(
        mut self,
        word: impl Into<String>,
        replacement: impl Into<String>,
    ) -> Self {
        self.text_overrides.insert(word.into(), replacement.into());
        self
    }

    /// Adds a direct IPA phoneme override for a word (e.g. `"cadenzia"` -> `"kədˈɛnziə"`).
    #[must_use]
    pub fn ipa_override(mut self, word: impl Into<String>, ipa: impl Into<String>) -> Self {
        self.ipa_overrides.insert(word.into(), ipa.into());
        self
    }

    /// Sets the target maximum character length per synthesized chunk.
    #[must_use]
    pub fn max_chunk_chars(mut self, max_chars: usize) -> Self {
        self.max_chunk_chars = max_chars.max(40);
        self
    }

    fn resolve_discovered_assets(&mut self) {
        if self.auto_discover
            && (self.model.is_none() || self.voices.is_none())
            && let Some(discovered) = crate::assets::discover_assets()
        {
            #[cfg(feature = "backend-ort")]
            if self.model.is_none() {
                self.model = Some(ModelSource::Path(discovered.model_path));
            }
            #[cfg(not(feature = "backend-ort"))]
            let _ = discovered.model_path;

            if self.voices.is_none() {
                self.voices = Some(VoicesSource::Path(discovered.voices_path));
            }
        }
    }

    #[cfg(feature = "download")]
    fn resolve_downloaded_assets(&mut self) -> Result<()> {
        if self.auto_download && (self.model.is_none() || self.voices.is_none()) {
            let options = self.download_options.take().unwrap_or_default();
            let (dl_model, dl_voices) = crate::download::ensure_default_assets_with(&options)?;
            #[cfg(feature = "backend-ort")]
            if self.model.is_none() {
                self.model = Some(ModelSource::Path(dl_model));
            }
            #[cfg(not(feature = "backend-ort"))]
            let _ = dl_model;

            if self.voices.is_none() {
                self.voices = Some(VoicesSource::Path(dl_voices));
            }
        }
        Ok(())
    }

    /// Builds the [`TtsEngine`].
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::ModelLoad`], [`CadenziaError::VoiceFormat`],
    /// or download/I/O errors if required assets cannot be loaded or verified.
    pub fn build(mut self) -> Result<TtsEngine> {
        self.resolve_discovered_assets();
        #[cfg(feature = "download")]
        self.resolve_downloaded_assets()?;

        #[cfg(feature = "ort-load-dynamic")]
        let dylib_path = self.ort_dylib_path.as_deref();
        #[cfg(all(feature = "backend-ort", not(feature = "ort-load-dynamic")))]
        let dylib_path: Option<&std::path::Path> = None;

        let backend: Arc<dyn AcousticBackend> = match self.model {
            Some(ModelSource::Custom(b)) => b,
            #[cfg(feature = "backend-ort")]
            Some(ModelSource::Path(p)) => Arc::new(KokoroOnnxBackend::from_file_with_dylib(
                p,
                self.threads,
                dylib_path,
            )?),
            #[cfg(feature = "backend-ort")]
            Some(ModelSource::Bytes(b)) => Arc::new(KokoroOnnxBackend::from_memory_with_dylib(
                &b,
                self.threads,
                dylib_path,
            )?),
            None => {
                return Err(CadenziaError::ModelLoad(
                    "no model configured; call model_path(), model_bytes(), with_backend(), auto_discover(), or auto_download()".into(),
                ));
            }
        };

        let voices = match self.voices {
            Some(VoicesSource::Store(s)) => s,
            Some(VoicesSource::Path(p)) => VoiceStore::from_npz_file(p)?,
            Some(VoicesSource::Bytes(b)) => VoiceStore::from_npz_bytes(&b)?,
            None => {
                return Err(CadenziaError::VoiceFormat(
                    "no voices configured; call voices_path(), voices_bytes(), with_voice_store(), auto_discover(), or auto_download()".into(),
                ));
            }
        };

        let normalizer: Arc<dyn TextNormalizer> = if let Some(n) = self.normalizer {
            n
        } else {
            let mut norm = DefaultNormalizer::new();
            for (w, r) in self.text_overrides {
                norm.add_override(w, r);
            }
            Arc::new(norm)
        };

        let phonemizer: Arc<dyn Phonemizer> = if let Some(p) = self.phonemizer {
            p
        } else {
            let mut g2p = MisakiPhonemizer::new();
            for (w, ipa) in self.ipa_overrides {
                g2p.add_ipa_override(w, ipa);
            }
            Arc::new(g2p)
        };

        Ok(TtsEngine {
            backend,
            voices,
            normalizer,
            phonemizer,
            max_chunk_chars: self.max_chunk_chars,
        })
    }
}

impl Default for TtsEngineBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Primary local text-to-speech synthesis engine.
pub struct TtsEngine {
    backend: Arc<dyn AcousticBackend>,
    voices: VoiceStore,
    normalizer: Arc<dyn TextNormalizer>,
    phonemizer: Arc<dyn Phonemizer>,
    max_chunk_chars: usize,
}

impl fmt::Debug for TtsEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TtsEngine")
            .field("sample_rate", &self.sample_rate())
            .field("voices_count", &self.voices.voice_names().len())
            .field("max_chunk_chars", &self.max_chunk_chars)
            .finish_non_exhaustive()
    }
}

impl TtsEngine {
    /// Starts configuring a new [`TtsEngine`].
    #[must_use]
    pub fn builder() -> TtsEngineBuilder {
        TtsEngineBuilder::new()
    }

    /// Loads a [`TtsEngine`] with zero boilerplate using automatic local model discovery
    /// (and automatic model download if the `download` feature is enabled).
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::ModelLoad`], [`CadenziaError::VoiceFormat`], or download/I/O
    /// errors if Kokoro assets cannot be found or loaded.
    #[cfg(feature = "backend-ort")]
    pub fn load() -> Result<Self> {
        let builder = Self::builder().auto_discover();
        #[cfg(feature = "download")]
        let builder = builder.auto_download();
        builder.build()
    }

    /// Returns the sorted list of available speaker voice identifiers.
    #[must_use]
    pub fn voices(&self) -> Vec<&str> {
        self.voices.voice_names()
    }

    /// Returns a sensible default speaker voice identifier (`"af_heart"` if present,
    /// otherwise the first loaded voice alphabetically).
    #[must_use]
    pub fn default_voice(&self) -> Option<&str> {
        if self.voices.contains("af_heart") {
            Some("af_heart")
        } else {
            self.voices.voice_names().into_iter().next()
        }
    }

    /// Synthesizes `text` into a complete [`AudioBuffer`] using [`Self::default_voice`].
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::VoiceNotFound`] if no voices are loaded, or any synthesis
    /// error from [`Self::synthesize`].
    pub fn say(&self, text: &str) -> Result<AudioBuffer> {
        let voice = self
            .default_voice()
            .ok_or_else(|| CadenziaError::VoiceNotFound("no voices loaded".into()))?;
        self.synthesize(text, &VoiceParams::new(voice))
    }

    /// Synthesizes `text` and speaks it directly through the default OS speakers using
    /// [`Self::default_voice`], blocking until playback finishes.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::VoiceNotFound`] if no voices are loaded, [`CadenziaError::Audio`]
    /// if no default audio output device is available, or any synthesis error.
    #[cfg(feature = "playback")]
    pub fn speak(&self, text: &str) -> Result<()> {
        let voice = self
            .default_voice()
            .ok_or_else(|| CadenziaError::VoiceNotFound("no voices loaded".into()))?;
        self.speak_blocking(text, &VoiceParams::new(voice))
    }

    /// Returns the audio sample rate in Hz produced by the active backend.
    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.backend.sample_rate()
    }

    /// Synthesizes `text` into a complete mono PCM [`AudioBuffer`].
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::EmptyInput`], [`CadenziaError::InvalidParameter`],
    /// [`CadenziaError::VoiceNotFound`], [`CadenziaError::Phonemizer`], or
    /// [`CadenziaError::Inference`] on invalid inputs or synthesis failure.
    pub fn synthesize(&self, text: &str, params: &VoiceParams) -> Result<AudioBuffer> {
        params.validate()?;
        let normalized = self.normalizer.normalize(text);
        let chunks = chunk_text(&normalized, self.max_chunk_chars);
        if chunks.is_empty() {
            return Err(CadenziaError::EmptyInput);
        }

        let sample_rate = self.backend.sample_rate();
        let crossfade_samples =
            ((sample_rate as f32 * params.crossfade_ms) / 1000.0).round() as usize;
        let mut combined: Vec<f32> = Vec::new();
        let mut pending_pause_ms = 0.0_f32;
        let mut produced_audio = false;

        for chunk in chunks {
            let mut raw = self.synthesize_chunk_samples(&chunk.text, params)?;
            if raw.is_empty() {
                continue;
            }
            produced_audio = true;

            if params.trim_silence {
                raw = trim_silence(&raw, sample_rate, 0.003, 22.0);
                if raw.is_empty() {
                    continue;
                }
            }

            if pending_pause_ms > 0.0 {
                append_pause(&mut combined, sample_rate, pending_pause_ms);
                combined.extend_from_slice(&raw);
            } else {
                append_with_crossfade(&mut combined, &raw, crossfade_samples);
            }

            pending_pause_ms = chunk.trailing_pause.effective_millis(params.pause_scale);
        }

        if !produced_audio || combined.is_empty() {
            return Err(CadenziaError::EmptyInput);
        }

        normalize_and_limit(&mut combined, params.target_rms_db);

        Ok(AudioBuffer {
            samples: combined,
            sample_rate,
        })
    }

    /// Lazily synthesizes `text` chunk-by-chunk as an iterator of [`AudioChunk`]s
    /// for low time-to-first-audio streaming playback.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::EmptyInput`], [`CadenziaError::InvalidParameter`], or
    /// [`CadenziaError::VoiceNotFound`] if the text or voice configuration is invalid.
    pub fn stream<'a>(
        &'a self,
        text: &'a str,
        params: &'a VoiceParams,
    ) -> Result<SynthesisStream<'a>> {
        let chunks = self.prepare_chunks(text, params)?;

        Ok(SynthesisStream {
            engine: self,
            params,
            chunks: chunks.into_iter(),
            next_index: 0,
            yielded_any: false,
        })
    }

    /// Creates an owned, `'static`, cancellable synthesis iterator backed by `Arc<Self>`.
    ///
    /// Ideal for moving synthesis onto a background worker thread or async task.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::EmptyInput`], [`CadenziaError::InvalidParameter`], or
    /// [`CadenziaError::VoiceNotFound`] if the text or voice configuration is invalid.
    pub fn stream_owned(
        self: &Arc<Self>,
        text: &str,
        params: VoiceParams,
    ) -> Result<OwnedSynthesisStream> {
        let chunks = self.prepare_chunks(text, &params)?;

        Ok(OwnedSynthesisStream {
            engine: Arc::clone(self),
            params,
            chunks: chunks.into_iter(),
            next_index: 0,
            yielded_any: false,
            cancelled: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Spawns a bounded background synthesis worker thread (`cadenzia-synth`) so chunks
    /// synthesize ahead of playback consumption while remaining cooperately cancellable.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::EmptyInput`], [`CadenziaError::InvalidParameter`],
    /// [`CadenziaError::VoiceNotFound`], or [`CadenziaError::Inference`] if preparation
    /// fails or the worker thread cannot be spawned.
    pub fn stream_background(
        self: &Arc<Self>,
        text: &str,
        params: VoiceParams,
        buffer_chunks: usize,
    ) -> Result<BackgroundStream> {
        let owned = self.stream_owned(text, params)?;
        let cancel = owned.cancel_handle();
        let cancel_worker = cancel.clone();
        let (tx, rx) = mpsc::sync_channel(buffer_chunks.max(1));

        thread::Builder::new()
            .name("cadenzia-synth".into())
            .spawn(move || {
                for item in owned {
                    if cancel_worker.is_cancelled() || tx.send(item).is_err() {
                        break;
                    }
                }
            })
            .map_err(|e| CadenziaError::Inference(format!("failed to spawn synth thread: {e}")))?;

        Ok(BackgroundStream { rx, cancel })
    }

    /// Streams synthesized audio chunks into an existing [`AudioPlayer`](crate::AudioPlayer)
    /// as soon as each chunk is generated.
    ///
    /// # Errors
    ///
    /// Returns an error if text validation, phonemization, or inference fails.
    #[cfg(feature = "playback")]
    pub fn speak_to(
        &self,
        player: &crate::playback::AudioPlayer,
        text: &str,
        params: &VoiceParams,
    ) -> Result<()> {
        for chunk in self.stream(text, params)? {
            let chunk = chunk?;
            player.enqueue_chunk(&chunk);
        }
        Ok(())
    }

    /// Starts non-blocking background synthesis into an existing
    /// [`AudioPlayer`](crate::AudioPlayer) and returns a [`PlaybackHandle`](crate::PlaybackHandle)
    /// supporting pause, volume, and instant barge-in cancellation.
    ///
    /// # Errors
    ///
    /// Returns an error if the text or voice parameters are invalid or if spawning the
    /// background playback worker fails.
    #[cfg(feature = "playback")]
    pub fn speak_to_async(
        self: &Arc<Self>,
        player: &crate::playback::AudioPlayer,
        text: &str,
        params: VoiceParams,
    ) -> Result<crate::playback::PlaybackHandle> {
        let owned = self.stream_owned(text, params)?;
        let shared_player = player.shared_player();
        let (gen_arc, expected_gen) = player.generation_handle();
        spawn_playback_worker(None, shared_player, gen_arc, expected_gen, owned)
    }

    /// Synthesizes `text` and streams it to the default system speakers, blocking until finished.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Audio`] if no default playback device is available, or any
    /// synthesis error from [`TtsEngine::speak_to`].
    #[cfg(feature = "playback")]
    pub fn speak_blocking(&self, text: &str, params: &VoiceParams) -> Result<()> {
        let player = crate::playback::AudioPlayer::try_default()?;
        self.speak_to(&player, text, params)?;
        player.sleep_until_end();
        Ok(())
    }

    /// Opens the default OS speaker device and starts non-blocking background synthesis
    /// and playback, returning a [`PlaybackHandle`](crate::PlaybackHandle).
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Audio`] if no default playback device is available, or an
    /// error if text/voice validation or spawning the background worker fails.
    #[cfg(feature = "playback")]
    pub fn speak_async(
        self: &Arc<Self>,
        text: &str,
        params: VoiceParams,
    ) -> Result<crate::playback::PlaybackHandle> {
        let owned = self.stream_owned(text, params)?;
        let player = crate::playback::AudioPlayer::try_default()?;
        let (sink, shared_player, gen_arc) = player.into_parts();
        let expected_gen = gen_arc.load(Ordering::SeqCst);
        spawn_playback_worker(Some(sink), shared_player, gen_arc, expected_gen, owned)
    }

    /// Starts an interactive, FIFO-ordered live text-to-audio session.
    ///
    /// Push streamed text deltas (e.g. LLM tokens) into [`LiveStream::push_text`] and read
    /// synthesized [`AudioChunk`]s in strict input order as soon as clauses/sentences complete.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::InvalidParameter`], [`CadenziaError::VoiceNotFound`], or
    /// [`CadenziaError::Inference`] if voice configuration fails or the worker thread cannot
    /// be spawned.
    pub fn live_stream(self: &Arc<Self>, params: VoiceParams) -> Result<LiveStream> {
        params.validate()?;
        let _ = self.voices.resolve_style(&params, 1)?;

        let (cmd_tx, cmd_rx) = mpsc::channel::<LiveCommand>();
        let (audio_tx, audio_rx) = mpsc::sync_channel::<Result<AudioChunk>>(4);
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancel_handle = StreamCancelHandle {
            cancelled: Arc::clone(&cancelled),
        };
        let engine = Arc::clone(self);

        thread::Builder::new()
            .name("cadenzia-live".into())
            .spawn(move || {
                let mut stop_sending = false;
                let res = run_live_command_loop(&engine, &params, &cmd_rx, &cancelled, |chunk| {
                    if audio_tx.send(Ok(chunk)).is_err() {
                        stop_sending = true;
                        return false;
                    }
                    true
                });
                if let Err(err) = res
                    && !stop_sending
                    && !cancelled.load(Ordering::SeqCst)
                {
                    let _ = audio_tx.send(Err(err));
                }
            })
            .map_err(|e| CadenziaError::Inference(format!("failed to spawn live thread: {e}")))?;

        Ok(LiveStream {
            writer: LiveStreamWriter::from_parts(cmd_tx, cancel_handle.clone()),
            reader: LiveStreamReader {
                rx: audio_rx,
                cancel: cancel_handle,
            },
        })
    }

    /// Starts an interactive live speaker-playback session into an existing
    /// [`AudioPlayer`](crate::AudioPlayer), returning a [`LivePlayback`](crate::LivePlayback).
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::InvalidParameter`], [`CadenziaError::VoiceNotFound`], or
    /// [`CadenziaError::Audio`] if voice validation fails or the worker thread cannot spawn.
    #[cfg(feature = "playback")]
    pub fn live_playback_to(
        self: &Arc<Self>,
        player: &crate::playback::AudioPlayer,
        params: VoiceParams,
    ) -> Result<crate::playback::LivePlayback> {
        params.validate()?;
        let _ = self.voices.resolve_style(&params, 1)?;
        let shared_player = player.shared_player();
        let (gen_arc, expected_gen) = player.generation_handle();
        spawn_live_playback_worker(self, params, None, shared_player, gen_arc, expected_gen)
    }

    /// Opens the default OS audio device and starts an interactive live speaker-playback
    /// session, returning a [`LivePlayback`](crate::LivePlayback).
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Audio`], [`CadenziaError::InvalidParameter`], or
    /// [`CadenziaError::VoiceNotFound`] if the audio device cannot open or parameters fail.
    #[cfg(feature = "playback")]
    pub fn live_playback(
        self: &Arc<Self>,
        params: VoiceParams,
    ) -> Result<crate::playback::LivePlayback> {
        params.validate()?;
        let _ = self.voices.resolve_style(&params, 1)?;
        let player = crate::playback::AudioPlayer::try_default()?;
        let (sink, shared_player, gen_arc) = player.into_parts();
        let expected_gen = gen_arc.load(Ordering::SeqCst);
        spawn_live_playback_worker(
            self,
            params,
            Some(sink),
            shared_player,
            gen_arc,
            expected_gen,
        )
    }

    fn synthesize_live_segment(
        &self,
        segment: &str,
        params: &VoiceParams,
        next_index: &mut usize,
        cancel: &AtomicBool,
        mut on_chunk: impl FnMut(AudioChunk) -> bool,
    ) -> Result<bool> {
        if cancel.load(Ordering::SeqCst) {
            return Ok(false);
        }
        let normalized = self.normalizer.normalize(segment);
        let mut chunks = chunk_text(&normalized, self.max_chunk_chars);
        if chunks.is_empty() {
            return Ok(true);
        }
        if let Some(last) = chunks.last_mut()
            && last.trailing_pause == PauseKind::None
        {
            last.trailing_pause = trailing_pause_for_segment(segment);
        }

        let mut chunk_iter = chunks.into_iter();
        let mut yielded_here = false;
        while let Some(res) = self.next_synthesized_chunk(
            params,
            &mut chunk_iter,
            next_index,
            &mut yielded_here,
            Some(cancel),
        ) {
            match res {
                Ok(chunk) => {
                    if !on_chunk(chunk) || cancel.load(Ordering::SeqCst) {
                        return Ok(false);
                    }
                }
                Err(CadenziaError::EmptyInput) => return Ok(true),
                Err(e) => return Err(e),
            }
        }
        Ok(!cancel.load(Ordering::SeqCst))
    }

    fn prepare_chunks(&self, text: &str, params: &VoiceParams) -> Result<Vec<TextChunk>> {
        params.validate()?;
        // Validate the primary and blended voice names up front before iterating.
        let _ = self.voices.resolve_style(params, 1)?;

        let normalized = self.normalizer.normalize(text);
        let chunks = chunk_text(&normalized, self.max_chunk_chars);
        if chunks.is_empty() {
            return Err(CadenziaError::EmptyInput);
        }
        Ok(chunks)
    }

    fn next_synthesized_chunk(
        &self,
        params: &VoiceParams,
        chunks: &mut std::vec::IntoIter<TextChunk>,
        next_index: &mut usize,
        yielded_any: &mut bool,
        cancel: Option<&AtomicBool>,
    ) -> Option<Result<AudioChunk>> {
        let sample_rate = self.backend.sample_rate();

        for chunk in chunks.by_ref() {
            if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
                return None;
            }

            let mut samples = match self.synthesize_chunk_samples(&chunk.text, params) {
                Ok(s) => s,
                Err(e) => return Some(Err(e)),
            };

            if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
                return None;
            }

            if samples.is_empty() {
                continue;
            }

            if params.trim_silence {
                samples = trim_silence(&samples, sample_rate, 0.003, 22.0);
                if samples.is_empty() {
                    continue;
                }
            }

            normalize_and_limit(&mut samples, params.target_rms_db);
            let pause_ms = chunk.trailing_pause.effective_millis(params.pause_scale);
            append_pause(&mut samples, sample_rate, pause_ms);

            let index = *next_index;
            *next_index += 1;
            *yielded_any = true;

            return Some(Ok(AudioChunk {
                samples,
                sample_rate,
                text: chunk.text,
                index,
            }));
        }

        if !*yielded_any && !cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
            *yielded_any = true;
            return Some(Err(CadenziaError::EmptyInput));
        }
        None
    }

    fn synthesize_chunk_samples(&self, text: &str, params: &VoiceParams) -> Result<Vec<f32>> {
        let dialect = params.effective_dialect();
        let phonemes = self.phonemizer.phonemize(text, dialect)?;
        let tokens = phonemes_to_tokens(&phonemes);
        if tokens.is_empty() {
            return Ok(Vec::new());
        }

        let max_tokens = self.backend.max_tokens().max(1);
        let mut out = Vec::new();
        for token_slice in tokens.chunks(max_tokens) {
            let style = self.voices.resolve_style(params, token_slice.len())?;
            let samples = self
                .backend
                .synthesize_tokens(token_slice, &style, params.speed)?;
            out.extend_from_slice(&samples);
        }
        Ok(out)
    }
}

/// Lazy iterator yielding synthesized [`AudioChunk`]s one clause or sentence at a time.
pub struct SynthesisStream<'a> {
    engine: &'a TtsEngine,
    params: &'a VoiceParams,
    chunks: std::vec::IntoIter<TextChunk>,
    next_index: usize,
    yielded_any: bool,
}

impl fmt::Debug for SynthesisStream<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SynthesisStream")
            .field("next_index", &self.next_index)
            .field("remaining_chunks", &self.chunks.len())
            .finish_non_exhaustive()
    }
}

impl Iterator for SynthesisStream<'_> {
    type Item = Result<AudioChunk>;

    fn next(&mut self) -> Option<Self::Item> {
        self.engine.next_synthesized_chunk(
            self.params,
            &mut self.chunks,
            &mut self.next_index,
            &mut self.yielded_any,
            None,
        )
    }
}

/// Cooperative cancellation handle for streaming synthesis or playback.
#[derive(Debug, Clone)]
pub struct StreamCancelHandle {
    cancelled: Arc<AtomicBool>,
}

impl StreamCancelHandle {
    /// Signals the associated stream or playback task to stop as soon as possible.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    /// Returns `true` if cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

/// Owned, `'static`, cancellable synthesis iterator backed by `Arc<TtsEngine>`.
pub struct OwnedSynthesisStream {
    engine: Arc<TtsEngine>,
    params: VoiceParams,
    chunks: std::vec::IntoIter<TextChunk>,
    next_index: usize,
    yielded_any: bool,
    cancelled: Arc<AtomicBool>,
}

impl fmt::Debug for OwnedSynthesisStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OwnedSynthesisStream")
            .field("next_index", &self.next_index)
            .field("remaining_chunks", &self.chunks.len())
            .field("cancelled", &self.cancelled.load(Ordering::SeqCst))
            .finish_non_exhaustive()
    }
}

impl OwnedSynthesisStream {
    /// Returns a cloneable handle to cooperatively cancel this stream.
    #[must_use]
    pub fn cancel_handle(&self) -> StreamCancelHandle {
        StreamCancelHandle {
            cancelled: Arc::clone(&self.cancelled),
        }
    }

    /// Cooperatively cancels this stream so subsequent iterations yield `None`.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }
}

impl Iterator for OwnedSynthesisStream {
    type Item = Result<AudioChunk>;

    fn next(&mut self) -> Option<Self::Item> {
        self.engine.next_synthesized_chunk(
            &self.params,
            &mut self.chunks,
            &mut self.next_index,
            &mut self.yielded_any,
            Some(&self.cancelled),
        )
    }
}

/// Bounded background synthesis stream backed by a dedicated worker thread.
///
/// Dropping the stream automatically signals the background worker to stop.
pub struct BackgroundStream {
    rx: mpsc::Receiver<Result<AudioChunk>>,
    cancel: StreamCancelHandle,
}

impl fmt::Debug for BackgroundStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BackgroundStream")
            .field("cancelled", &self.cancel.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl BackgroundStream {
    /// Returns a cloneable handle to cooperatively cancel background synthesis.
    #[must_use]
    pub fn cancel_handle(&self) -> StreamCancelHandle {
        self.cancel.clone()
    }

    /// Signals the background synthesis worker to stop.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Blocks until the next synthesized chunk is ready, or returns `None` when finished.
    #[must_use]
    pub fn recv(&self) -> Option<Result<AudioChunk>> {
        self.rx.recv().ok()
    }

    /// Attempts to receive the next synthesized chunk without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`mpsc::TryRecvError::Empty`] if no chunk is ready yet, or
    /// [`mpsc::TryRecvError::Disconnected`] when background synthesis has finished.
    pub fn try_recv(&self) -> std::result::Result<Result<AudioChunk>, mpsc::TryRecvError> {
        self.rx.try_recv()
    }
}

impl Iterator for BackgroundStream {
    type Item = Result<AudioChunk>;

    fn next(&mut self) -> Option<Self::Item> {
        self.recv()
    }
}

impl Drop for BackgroundStream {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

pub(crate) enum LiveCommand {
    Text(String),
    Flush,
}

fn trailing_pause_for_segment(segment: &str) -> PauseKind {
    let trimmed = segment.trim().trim_end_matches(['"', '\'', ')', '”', '’']);
    match trimmed.chars().next_back() {
        Some('.' | '!' | '?' | '…') => PauseKind::Sentence,
        Some(',' | ';' | ':' | '—' | '–') => PauseKind::Clause,
        _ => PauseKind::None,
    }
}

fn run_live_command_loop(
    engine: &TtsEngine,
    params: &VoiceParams,
    cmd_rx: &mpsc::Receiver<LiveCommand>,
    cancel: &AtomicBool,
    mut on_chunk: impl FnMut(AudioChunk) -> bool,
) -> Result<()> {
    let mut text_buf = TextStreamBuffer::new();
    let mut next_index = 0_usize;

    // `recv_timeout`, not `recv`, so the cancel flag is checked regularly: dropping the
    // `LiveStreamReader` sets it, and a thread blocked in `recv()` would never see it (it would
    // wait forever, holding an `Arc<TtsEngine>`).
    loop {
        if cancel.load(Ordering::SeqCst) {
            break;
        }
        let cmd = match cmd_rx.recv_timeout(std::time::Duration::from_millis(50)) {
            Ok(cmd) => cmd,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        };
        match cmd {
            LiveCommand::Text(frag) => {
                for seg in text_buf.push(&frag) {
                    if !engine.synthesize_live_segment(
                        &seg,
                        params,
                        &mut next_index,
                        cancel,
                        &mut on_chunk,
                    )? {
                        return Ok(());
                    }
                }
            }
            LiveCommand::Flush => {
                if let Some(seg) = text_buf.flush()
                    && !engine.synthesize_live_segment(
                        &seg,
                        params,
                        &mut next_index,
                        cancel,
                        &mut on_chunk,
                    )?
                {
                    return Ok(());
                }
            }
        }
    }

    if !cancel.load(Ordering::SeqCst)
        && let Some(tail) = text_buf.flush()
    {
        let _ = engine.synthesize_live_segment(
            &tail,
            params,
            &mut next_index,
            cancel,
            &mut on_chunk,
        )?;
    }
    Ok(())
}

/// Thread-safe writer half of a [`LiveStream`] or `LivePlayback` session.
pub struct LiveStreamWriter {
    tx: Mutex<Option<mpsc::Sender<LiveCommand>>>,
    cancel: StreamCancelHandle,
}

impl fmt::Debug for LiveStreamWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let open = self.tx.lock().is_ok_and(|guard| guard.is_some());
        f.debug_struct("LiveStreamWriter")
            .field("open", &open)
            .field("cancelled", &self.cancel.is_cancelled())
            .finish()
    }
}

impl LiveStreamWriter {
    pub(crate) const fn from_parts(
        tx: mpsc::Sender<LiveCommand>,
        cancel: StreamCancelHandle,
    ) -> Self {
        Self {
            tx: Mutex::new(Some(tx)),
            cancel,
        }
    }

    /// Enqueues a streamed text fragment (such as an LLM token delta) in FIFO order.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Inference`] if the live stream was cancelled or already closed.
    pub fn push_text(&self, fragment: &str) -> Result<()> {
        self.send_command(|| {
            if fragment.is_empty() {
                None
            } else {
                Some(LiveCommand::Text(fragment.to_owned()))
            }
        })
    }

    /// Forces any partially buffered text currently held inside the stream to be synthesized
    /// immediately without waiting for trailing punctuation.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Inference`] if the live stream was cancelled or already closed.
    pub fn flush(&self) -> Result<()> {
        self.send_command(|| Some(LiveCommand::Flush))
    }

    /// Closes the input side of the stream so all remaining buffered text synthesizes and the
    /// reader terminates cleanly once drained.
    pub fn finish(self) {
        self.close_input();
    }

    /// Cancels the live stream immediately and closes the input channel.
    pub fn cancel(&self) {
        self.cancel.cancel();
        self.close_input();
    }

    /// Returns a cloneable cancellation handle for this live stream.
    #[must_use]
    pub fn cancel_handle(&self) -> StreamCancelHandle {
        self.cancel.clone()
    }

    pub(crate) fn close_input(&self) {
        if let Ok(mut guard) = self.tx.lock() {
            *guard = None;
        }
    }

    fn send_command(&self, make_cmd: impl FnOnce() -> Option<LiveCommand>) -> Result<()> {
        if self.cancel.is_cancelled() {
            return Err(CadenziaError::Inference("live stream was cancelled".into()));
        }
        let sender = {
            let guard = self.tx.lock().map_err(|e| {
                CadenziaError::Inference(format!("live stream mutex poisoned: {e}"))
            })?;
            guard.as_ref().cloned()
        };
        let Some(sender) = sender else {
            return Err(CadenziaError::Inference("live stream is closed".into()));
        };
        if let Some(cmd) = make_cmd() {
            sender
                .send(cmd)
                .map_err(|_send_err| CadenziaError::Inference("live stream is closed".into()))?;
        }
        Ok(())
    }
}

/// Reader half of a [`LiveStream`], yielding synthesized [`AudioChunk`]s in FIFO order.
///
/// Dropping the reader automatically signals cancellation to the synthesis worker.
pub struct LiveStreamReader {
    rx: mpsc::Receiver<Result<AudioChunk>>,
    cancel: StreamCancelHandle,
}

impl fmt::Debug for LiveStreamReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LiveStreamReader")
            .field("cancelled", &self.cancel.is_cancelled())
            .finish_non_exhaustive()
    }
}

impl LiveStreamReader {
    /// Blocks until the next synthesized [`AudioChunk`] is ready, or returns `None` when closed.
    #[must_use]
    pub fn recv(&self) -> Option<Result<AudioChunk>> {
        self.rx.recv().ok()
    }

    /// Attempts to receive the next synthesized [`AudioChunk`] without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`mpsc::TryRecvError::Empty`] if no chunk is ready yet, or
    /// [`mpsc::TryRecvError::Disconnected`] when the live stream has finished.
    pub fn try_recv(&self) -> std::result::Result<Result<AudioChunk>, mpsc::TryRecvError> {
        self.rx.try_recv()
    }

    /// Signals cancellation to the live synthesis worker.
    pub fn cancel(&self) {
        self.cancel.cancel();
    }

    /// Returns a cloneable cancellation handle for this live stream.
    #[must_use]
    pub fn cancel_handle(&self) -> StreamCancelHandle {
        self.cancel.clone()
    }
}

impl Iterator for LiveStreamReader {
    type Item = Result<AudioChunk>;

    fn next(&mut self) -> Option<Self::Item> {
        self.recv()
    }
}

impl Drop for LiveStreamReader {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

/// Interactive single-handle or split producer/consumer FIFO live text-to-audio session.
#[derive(Debug)]
pub struct LiveStream {
    writer: LiveStreamWriter,
    reader: LiveStreamReader,
}

impl LiveStream {
    /// Pushes a streamed text fragment (such as an LLM token delta) into the synthesis queue.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Inference`] if the live stream was cancelled or closed.
    pub fn push_text(&self, fragment: &str) -> Result<()> {
        self.writer.push_text(fragment)
    }

    /// Forces any partially buffered text to be synthesized immediately.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Inference`] if the live stream was cancelled or closed.
    pub fn flush(&self) -> Result<()> {
        self.writer.flush()
    }

    /// Blocks until the next synthesized [`AudioChunk`] is ready, or returns `None` when closed.
    #[must_use]
    pub fn recv(&self) -> Option<Result<AudioChunk>> {
        self.reader.recv()
    }

    /// Attempts to receive the next synthesized [`AudioChunk`] without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`mpsc::TryRecvError::Empty`] if no chunk is ready yet, or
    /// [`mpsc::TryRecvError::Disconnected`] when the live stream has finished.
    pub fn try_recv(&self) -> std::result::Result<Result<AudioChunk>, mpsc::TryRecvError> {
        self.reader.try_recv()
    }

    /// Closes the input side and returns the [`LiveStreamReader`] to drain all remaining chunks.
    #[must_use]
    pub fn finish(self) -> LiveStreamReader {
        self.writer.finish();
        self.reader
    }

    /// Splits this session into independent [`LiveStreamWriter`] and [`LiveStreamReader`] halves
    /// for concurrent producer/consumer threads.
    #[must_use]
    pub fn split(self) -> (LiveStreamWriter, LiveStreamReader) {
        (self.writer, self.reader)
    }

    /// Cancels the live stream and closes its input queue.
    pub fn cancel(&self) {
        self.writer.cancel();
    }

    /// Returns a cloneable cancellation handle for this live stream.
    #[must_use]
    pub fn cancel_handle(&self) -> StreamCancelHandle {
        self.writer.cancel_handle()
    }
}

#[cfg(feature = "playback")]
struct DoneFlagGuard(Arc<AtomicBool>);

#[cfg(feature = "playback")]
impl Drop for DoneFlagGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

#[cfg(feature = "playback")]
fn spawn_playback_worker(
    owned_sink: Option<rodio::MixerDeviceSink>,
    shared_player: Arc<rodio::Player>,
    gen_arc: Arc<std::sync::atomic::AtomicU64>,
    expected_gen: u64,
    owned: OwnedSynthesisStream,
) -> Result<crate::playback::PlaybackHandle> {
    let cancel = owned.cancel_handle();
    let cancel_worker = cancel.clone();
    let synth_done = Arc::new(AtomicBool::new(false));
    let synth_done_worker = Arc::clone(&synth_done);
    let player_worker = Arc::clone(&shared_player);
    let gen_worker = Arc::clone(&gen_arc);

    let join = thread::Builder::new()
        .name("cadenzia-play".into())
        .spawn(move || {
            let _done_guard = DoneFlagGuard(synth_done_worker);
            for chunk_res in owned {
                if cancel_worker.is_cancelled() || gen_worker.load(Ordering::SeqCst) != expected_gen
                {
                    break;
                }
                let chunk = chunk_res?;
                if cancel_worker.is_cancelled() || gen_worker.load(Ordering::SeqCst) != expected_gen
                {
                    break;
                }
                crate::playback::enqueue_on_player(
                    &player_worker,
                    chunk.samples,
                    chunk.sample_rate,
                );
            }
            Ok(())
        })
        .map_err(|e| CadenziaError::Audio(format!("failed to spawn playback thread: {e}")))?;

    Ok(crate::playback::PlaybackHandle::new(
        owned_sink,
        shared_player,
        gen_arc,
        cancel,
        synth_done,
        join,
    ))
}

#[cfg(feature = "playback")]
fn spawn_live_playback_worker(
    engine: &Arc<TtsEngine>,
    params: VoiceParams,
    owned_sink: Option<rodio::MixerDeviceSink>,
    shared_player: Arc<rodio::Player>,
    gen_arc: Arc<std::sync::atomic::AtomicU64>,
    expected_gen: u64,
) -> Result<crate::playback::LivePlayback> {
    let (cmd_tx, cmd_rx) = mpsc::channel::<LiveCommand>();
    let cancelled = Arc::new(AtomicBool::new(false));
    let cancel_handle = StreamCancelHandle {
        cancelled: Arc::clone(&cancelled),
    };
    let synth_done = Arc::new(AtomicBool::new(false));
    let synth_done_worker = Arc::clone(&synth_done);
    let player_worker = Arc::clone(&shared_player);
    let gen_worker = Arc::clone(&gen_arc);
    let engine_worker = Arc::clone(engine);

    let join = thread::Builder::new()
        .name("cadenzia-live-play".into())
        .spawn(move || {
            let _done_guard = DoneFlagGuard(synth_done_worker);
            run_live_command_loop(&engine_worker, &params, &cmd_rx, &cancelled, |chunk| {
                if cancelled.load(Ordering::SeqCst)
                    || gen_worker.load(Ordering::SeqCst) != expected_gen
                {
                    return false;
                }
                crate::playback::enqueue_on_player(
                    &player_worker,
                    chunk.samples,
                    chunk.sample_rate,
                );
                true
            })
        })
        .map_err(|e| CadenziaError::Audio(format!("failed to spawn live playback thread: {e}")))?;

    Ok(crate::playback::LivePlayback::new(
        owned_sink,
        shared_player,
        gen_arc,
        LiveStreamWriter::from_parts(cmd_tx, cancel_handle),
        synth_done,
        join,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::voice::{STYLE_DIM, VoiceData};

    struct MockBackend;

    impl AcousticBackend for MockBackend {
        fn sample_rate(&self) -> u32 {
            24_000
        }

        fn max_tokens(&self) -> usize {
            510
        }

        fn synthesize_tokens(
            &self,
            unpadded_tokens: &[i64],
            style: &[f32; STYLE_DIM],
            speed: f32,
        ) -> Result<Vec<f32>> {
            let count = ((unpadded_tokens.len() * 240) as f32 / speed).round() as usize;
            let amp = (style[0].abs() * 0.25).clamp(0.1, 0.5);
            Ok((0..count.max(120))
                .map(|i| amp * ((i as f32 * 0.08).sin()))
                .collect())
        }
    }

    fn mock_engine() -> TtsEngine {
        let mut store = VoiceStore::new();
        store.insert(
            "af_heart",
            VoiceData::new(vec![[0.5_f32; STYLE_DIM]; 16]).unwrap(),
        );
        store.insert(
            "af_bella",
            VoiceData::new(vec![[1.0_f32; STYLE_DIM]; 16]).unwrap(),
        );

        TtsEngine::builder()
            .with_backend(Arc::new(MockBackend))
            .with_voice_store(store)
            .pronunciation_override("Cadenzia", "Kah-den-zee-uh")
            .build()
            .unwrap()
    }

    #[test]
    fn synthesize_and_stream_produce_audio() {
        let engine = mock_engine();
        let params = VoiceParams::new("af_heart")
            .blend("af_bella", 0.3)
            .speed(1.1)
            .pause_scale(1.0);

        let buf = engine
            .synthesize("Hello from Cadenzia. Testing two sentences!", &params)
            .unwrap();
        assert_eq!(buf.sample_rate, 24_000);
        assert!(buf.duration_secs() > 0.2);

        let chunks: Vec<AudioChunk> = engine
            .stream("First sentence. Second sentence.", &params)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].index, 0);
        assert_eq!(chunks[1].index, 1);
    }

    #[test]
    fn rejects_empty_input_and_unknown_voice() {
        let engine = mock_engine();
        let params = VoiceParams::new("af_heart");
        assert!(matches!(
            engine.synthesize("   ", &params),
            Err(CadenziaError::EmptyInput)
        ));

        let bad_voice = VoiceParams::new("nonexistent_voice");
        assert!(matches!(
            engine.synthesize("Hello world.", &bad_voice),
            Err(CadenziaError::VoiceNotFound(_))
        ));
    }

    #[test]
    fn custom_inline_pause_honored_regardless_of_pause_scale() {
        let engine = mock_engine();
        let params = VoiceParams::new("af_heart").pause_scale(0.0);

        let base = engine.synthesize("Hello world", &params).unwrap();
        let paused = engine
            .synthesize("Hello [pause:500ms] world", &params)
            .unwrap();
        let diff_secs = paused.duration_secs() - base.duration_secs();
        assert!(
            (0.45..=0.60).contains(&diff_secs),
            "expected ~0.50s pause delta, got {diff_secs:.3}s"
        );
    }

    #[test]
    fn send_sync_stream_types_compile() {
        fn assert_send_sync<T: Send + Sync>() {}
        fn assert_send<T: Send>() {}

        assert_send_sync::<TtsEngine>();
        assert_send_sync::<AudioBuffer>();
        assert_send_sync::<AudioChunk>();
        assert_send_sync::<VoiceParams>();
        assert_send_sync::<StreamCancelHandle>();
        assert_send_sync::<TextStreamBuffer>();
        assert_send_sync::<LiveStreamWriter>();
        assert_send::<OwnedSynthesisStream>();
        assert_send::<BackgroundStream>();
        assert_send::<LiveStream>();
        assert_send::<LiveStreamReader>();
    }

    #[test]
    fn owned_and_background_streams_yield_and_cancel_cleanly() {
        let engine = Arc::new(mock_engine());
        let params = VoiceParams::new("af_heart");

        let mut owned = engine
            .stream_owned(
                "First sentence here. Second sentence here. Third sentence here.",
                params.clone(),
            )
            .unwrap();
        let first = owned.next().unwrap().unwrap();
        assert_eq!(first.index, 0);
        owned.cancel();
        assert!(owned.next().is_none());

        let bg = engine
            .stream_background(
                "Sentence one. Sentence two. Sentence three.",
                params.clone(),
                2,
            )
            .unwrap();
        let all: Vec<AudioChunk> = bg.collect::<Result<Vec<_>>>().unwrap();
        assert_eq!(all.len(), 3);

        let bg_cancel = engine
            .stream_background("Alpha. Beta. Gamma. Delta.", params, 1)
            .unwrap();
        let handle = bg_cancel.cancel_handle();
        let first_bg = bg_cancel.recv().unwrap().unwrap();
        assert_eq!(first_bg.index, 0);
        handle.cancel();
        assert!(handle.is_cancelled());
        drop(bg_cancel);
    }

    #[test]
    fn live_stream_orders_fragments_skips_empty_and_supports_cancel() {
        let engine = Arc::new(mock_engine());
        let params = VoiceParams::new("af_heart");

        let (writer, reader) = engine.live_stream(params.clone()).unwrap().split();
        writer.push_text("Dr. ").unwrap();
        writer.push_text("Smith ").unwrap();
        writer.push_text("arrived. ").unwrap();
        writer.push_text("---").unwrap();
        writer.push_text(" How are you?").unwrap();
        writer.finish();

        let chunks: Vec<AudioChunk> = reader.collect::<Result<Vec<_>>>().unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].index, 0);
        assert_eq!(chunks[1].index, 1);
        assert!(chunks[0].text.contains("Dr. Smith arrived."));
        assert!(chunks[1].text.contains("How are you?"));

        let live = engine.live_stream(params).unwrap();
        live.push_text("First immediate sentence! ").unwrap();
        let chunk = live.recv().unwrap().unwrap();
        assert_eq!(chunk.index, 0);
        live.push_text("Buffered tail").unwrap();
        live.flush().unwrap();
        let flushed = live.recv().unwrap().unwrap();
        assert_eq!(flushed.index, 1);

        live.cancel();
        assert!(live.push_text("More text").is_err());
        let remaining = live.finish().collect::<Result<Vec<_>>>().unwrap();
        assert!(remaining.is_empty());
    }

    struct MockPhonemizer;

    impl Phonemizer for MockPhonemizer {
        fn phonemize(&self, text: &str, _dialect: crate::Dialect) -> Result<String> {
            let words: Vec<&str> = text.split_whitespace().map(|_| "həlˈO").collect();
            Ok(words.join(" "))
        }
    }

    fn miri_fast_engine() -> Arc<TtsEngine> {
        let mut store = VoiceStore::new();
        store.insert(
            "af_heart",
            VoiceData::new(vec![[0.5_f32; STYLE_DIM]; 4]).unwrap(),
        );
        Arc::new(
            TtsEngine::builder()
                .with_backend(Arc::new(MockBackend))
                .with_voice_store(store)
                .with_phonemizer(Arc::new(MockPhonemizer))
                .build()
                .unwrap(),
        )
    }

    #[test]
    fn miri_friendly_live_and_background_streams() {
        let engine = miri_fast_engine();
        let params_with_pause = VoiceParams::new("af_heart").pause_scale(1.0);
        let params_no_pause = VoiceParams::new("af_heart").pause_scale(0.0);

        let bg: Vec<AudioChunk> = engine
            .stream_background("One sentence. Two sentences.", params_with_pause.clone(), 2)
            .unwrap()
            .collect::<Result<Vec<_>>>()
            .unwrap();
        assert_eq!(bg.len(), 2);

        // LiveStream adds sentence pause when segment terminates with `.`, `!`, `?`, or `…`.
        let live_paused = engine.live_stream(params_with_pause).unwrap();
        live_paused.push_text("Sentence one. ").unwrap();
        let paused_chunk = live_paused.finish().next().unwrap().unwrap();

        let live_dry = engine.live_stream(params_no_pause).unwrap();
        live_dry.push_text("Sentence one. ").unwrap();
        let dry_chunk = live_dry.finish().next().unwrap().unwrap();
        let pause_delta = paused_chunk.duration_secs() - dry_chunk.duration_secs();
        assert!(
            (0.24..=0.32).contains(&pause_delta),
            "expected ~0.28s sentence pause in LiveStream, got {pause_delta:.3}s"
        );

        let (writer, reader) = engine
            .live_stream(VoiceParams::new("af_heart"))
            .unwrap()
            .split();
        writer.push_text("Streamed ").unwrap();
        writer.push_text("fragment! ").unwrap();
        writer.push_text("Tail").unwrap();
        writer.flush().unwrap();
        writer.finish();
        let out: Vec<AudioChunk> = reader.collect::<Result<Vec<_>>>().unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].index, 0);
        assert_eq!(out[1].index, 1);
    }

    #[test]
    fn default_voice_prefers_af_heart_or_first_sorted_voice() {
        let engine = miri_fast_engine();
        assert_eq!(engine.default_voice(), Some("af_heart"));

        let mut custom_store = VoiceStore::new();
        custom_store.insert("zm_zeta", VoiceData::new(vec![[0.1; STYLE_DIM]]).unwrap());
        custom_store.insert("am_alpha", VoiceData::new(vec![[0.2; STYLE_DIM]]).unwrap());
        let custom_engine = TtsEngine::builder()
            .with_backend(Arc::new(MockBackend))
            .with_voice_store(custom_store)
            .with_phonemizer(Arc::new(MockPhonemizer))
            .build()
            .unwrap();
        assert_eq!(custom_engine.default_voice(), Some("am_alpha"));
    }

    #[test]
    fn auto_discover_populates_builder_flag() {
        let builder = TtsEngine::builder().auto_discover();
        assert!(builder.auto_discover);
    }

    #[test]
    fn say_synthesizes_with_default_voice_or_errors_when_empty() {
        let engine = miri_fast_engine();
        let audio = engine.say("Hello world.").unwrap();
        assert!(audio.duration_secs() > 0.0);

        let empty_engine = TtsEngine::builder()
            .with_backend(Arc::new(MockBackend))
            .with_voice_store(VoiceStore::new())
            .with_phonemizer(Arc::new(MockPhonemizer))
            .build()
            .unwrap();
        let err = empty_engine.say("Hello").unwrap_err();
        assert!(matches!(err, CadenziaError::VoiceNotFound(_)));
    }

    #[test]
    fn dropping_live_reader_stops_worker_and_releases_engine() {
        let engine = miri_fast_engine();
        assert_eq!(Arc::strong_count(&engine), 1);

        let (writer, reader) = engine
            .live_stream(VoiceParams::new("af_heart"))
            .unwrap()
            .split();
        assert_eq!(Arc::strong_count(&engine), 2);

        // Dropping the reader while keeping the writer alive must stop the worker
        // and release its `Arc<TtsEngine>` promptly via `recv_timeout`.
        drop(reader);
        let mut released = false;
        for _ in 0..50 {
            if Arc::strong_count(&engine) == 1 {
                released = true;
                break;
            }
            thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(
            released,
            "worker thread still holds Arc<TtsEngine> after LiveStreamReader drop"
        );
        assert!(writer.push_text("late").is_err());
    }
}
