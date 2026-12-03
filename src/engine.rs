//! High-level `TtsEngine` builder, one-shot synthesis, and lazy streaming API.

use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use crate::audio::{
    AudioBuffer, AudioChunk, append_pause, append_with_crossfade, normalize_and_limit, trim_silence,
};
use crate::backend::AcousticBackend;
#[cfg(feature = "backend-ort")]
use crate::backend::KokoroOnnxBackend;
use crate::error::{CadenziaError, Result};
use crate::g2p::{MisakiPhonemizer, Phonemizer};
use crate::text::{
    DEFAULT_MAX_CHUNK_CHARS, DefaultNormalizer, TextChunk, TextNormalizer, chunk_text,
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
    #[cfg(feature = "download")]
    auto_download: bool,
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
            #[cfg(feature = "download")]
            auto_download: false,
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

    /// Downloads and caches verified Apache-2.0 Kokoro v1.0 assets if model/voices
    /// paths were not explicitly provided.
    #[cfg(feature = "download")]
    #[must_use]
    pub const fn auto_download(mut self) -> Self {
        self.auto_download = true;
        self
    }

    /// Sets the ONNX Runtime intra-op CPU thread count.
    #[must_use]
    pub const fn threads(mut self, threads: usize) -> Self {
        self.threads = Some(threads);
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

    /// Builds the [`TtsEngine`].
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::ModelLoad`], [`CadenziaError::VoiceFormat`],
    /// or download/I/O errors if required assets cannot be loaded or verified.
    pub fn build(self) -> Result<TtsEngine> {
        #[cfg(feature = "download")]
        let (dl_model, dl_voices) =
            if self.auto_download && (self.model.is_none() || self.voices.is_none()) {
                let (m, v) = crate::download::ensure_default_assets()?;
                (Some(m), Some(v))
            } else {
                (None, None)
            };

        let backend: Arc<dyn AcousticBackend> = match self.model {
            Some(ModelSource::Custom(b)) => b,
            #[cfg(feature = "backend-ort")]
            Some(ModelSource::Path(p)) => Arc::new(KokoroOnnxBackend::from_file(p, self.threads)?),
            #[cfg(feature = "backend-ort")]
            Some(ModelSource::Bytes(b)) => {
                Arc::new(KokoroOnnxBackend::from_memory(&b, self.threads)?)
            }
            None => {
                #[cfg(all(feature = "download", feature = "backend-ort"))]
                if let Some(path) = dl_model {
                    Arc::new(KokoroOnnxBackend::from_file(path, self.threads)?)
                } else {
                    return Err(CadenziaError::ModelLoad(
                        "no model configured; call model_path(), model_bytes(), with_backend(), or auto_download()".into(),
                    ));
                }
                #[cfg(not(all(feature = "download", feature = "backend-ort")))]
                return Err(CadenziaError::ModelLoad(
                    "no model configured; call model_path(), model_bytes(), or with_backend()"
                        .into(),
                ));
            }
        };

        let voices = match self.voices {
            Some(VoicesSource::Store(s)) => s,
            Some(VoicesSource::Path(p)) => VoiceStore::from_npz_file(p)?,
            Some(VoicesSource::Bytes(b)) => VoiceStore::from_npz_bytes(&b)?,
            None => {
                #[cfg(feature = "download")]
                if let Some(path) = dl_voices {
                    VoiceStore::from_npz_file(path)?
                } else {
                    return Err(CadenziaError::VoiceFormat(
                        "no voices configured; call voices_path(), voices_bytes(), with_voice_store(), or auto_download()".into(),
                    ));
                }
                #[cfg(not(feature = "download"))]
                return Err(CadenziaError::VoiceFormat(
                    "no voices configured; call voices_path(), voices_bytes(), or with_voice_store()"
                        .into(),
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

    /// Returns the sorted list of available speaker voice identifiers.
    #[must_use]
    pub fn voices(&self) -> Vec<&str> {
        self.voices.voice_names()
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
        params.validate()?;
        // Validate the primary and blended voice names up front before iterating.
        let _ = self.voices.resolve_style(params, 1)?;

        let normalized = self.normalizer.normalize(text);
        let chunks = chunk_text(&normalized, self.max_chunk_chars);
        if chunks.is_empty() {
            return Err(CadenziaError::EmptyInput);
        }

        Ok(SynthesisStream {
            engine: self,
            params,
            chunks: chunks.into_iter(),
            next_index: 0,
            yielded_any: false,
        })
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
        let sample_rate = self.engine.backend.sample_rate();

        for chunk in self.chunks.by_ref() {
            let mut samples = match self
                .engine
                .synthesize_chunk_samples(&chunk.text, self.params)
            {
                Ok(s) => s,
                Err(e) => return Some(Err(e)),
            };

            if samples.is_empty() {
                continue;
            }

            if self.params.trim_silence {
                samples = trim_silence(&samples, sample_rate, 0.003, 22.0);
                if samples.is_empty() {
                    continue;
                }
            }

            normalize_and_limit(&mut samples, self.params.target_rms_db);
            let pause_ms = chunk
                .trailing_pause
                .effective_millis(self.params.pause_scale);
            append_pause(&mut samples, sample_rate, pause_ms);

            let index = self.next_index;
            self.next_index += 1;
            self.yielded_any = true;

            return Some(Ok(AudioChunk {
                samples,
                sample_rate,
                text: chunk.text,
                index,
            }));
        }

        if !self.yielded_any {
            self.yielded_any = true;
            return Some(Err(CadenziaError::EmptyInput));
        }
        None
    }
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
}
