# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-02

### Added
- **Pure-Rust MIT text frontend:** `DefaultNormalizer` (markdown stripping, dates, times, scientific/tech units, numeric ranges, URLs, emails, inline `[pause:...]` directives, and `[word](/ipa/)` phoneme overrides) and `TextStreamBuffer` for incremental token-by-token streaming.
- **Zero-GPL English phonemization:** `MisakiPhonemizer` (`misaki-rs` with `default-features = false`, zero `espeak-ng`) plus `EnglishOovFallback` letter-to-sound rules, hard-`g` (`gg`, `gu`, `git*`/`get*`) rules, and sorted modern/developer `TECH_LEXICON`.
- **Acoustic engine & backends:** `TtsEngine` / `TtsEngineBuilder` with swappable `AcousticBackend` trait and default `KokoroOnnxBackend` (`ort` runtime).
- **One-shot, owned, & background streaming API:** `TtsEngine::synthesize`, `TtsEngine::stream`, `TtsEngine::stream_owned`, `TtsEngine::stream_background`, interactive FIFO `LiveStream` / `LiveStreamWriter` / `LiveStreamReader` (`TtsEngine::live_stream`), and cooperative `StreamCancelHandle`.
- **Voice blending & presets:** `VoiceStore` `.npz` loader, 256-d embedding blending, and curated `VoiceParams` presets (`warm_narrator`, `crisp_assistant`, `conversational`, `british_narrator`).
- **Audio DSP & opt-in playback/download features:** Asymmetric edge fading (`6 ms` in / `14 ms` out) with silence trimming, RMS loudness normalization + soft peak limiting, pure-Rust windowed-sinc `AudioBuffer::resample`, WAV encoding (`wav`), SHA-256 verified model auto-download (`download`), and cross-platform non-blocking barge-in speaker playback via `AudioPlayer`, `PlaybackHandle` (`speak_async`, `speak_to_async`), and `LivePlayback` (`live_playback`, `live_playback_to`) (`playback`).
- **Examples & CI:** `speak`, `live_stream`, 13-case `qa_suite` benchmark, and Windows/macOS/Linux GitHub Actions CI matrix.
