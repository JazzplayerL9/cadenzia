# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.2] - 2026-12-22

### Security
- **Upgraded `zip` from `2.x` to `9.x` (`default-features = false`, `features = ["deflate-flate2-zlib-rs"]`):** Resolves all 6 `RUSTSEC-2026-*` advisories (`RUSTSEC-2026-0367`, `0368`, `0369`, `0429`, `0545`, `0548`) and removes `zopfli` (keeping zero `chrono`, `time`, or `jiff` dependencies).

### Changed
- **MSRV bump (`1.88` -> `1.89`):** Required by `zip 9.x`.
- **`VoiceStore::from_npz_reader`:** Updated for `zip 9`'s `Result<Cow<'_, str>, ZipError>` entry name API, mapping errors cleanly to `CadenziaError::VoiceFormat`.

## [0.2.1] - 2026-12-21

### Added
- **`ort-copy-dylibs` feature:** Copies locally provided ONNX Runtime shared libraries beside the build output without downloading binaries (for offline builds shipping their own runtime).

### Fixed
- **UTF-8 panic on dates followed by multi-byte characters:** `DefaultNormalizer` now checks ordinal suffixes as raw bytes (`after_bytes.get(..2)`) instead of slicing `str` at byte 2, fixing a panic on inputs like `"Dec 31..."`, `"Jun 1–5"`, `"May 3→"`, or emoji/accented characters after a named-month date.
- **`LiveStream` worker thread & `Arc<TtsEngine>` leak on reader drop:** `run_live_command_loop` now polls `cmd_rx.recv_timeout(50ms)` instead of blocking indefinitely in `recv()`, so dropping `LiveStreamReader` while `LiveStreamWriter` remains alive promptly stops the worker thread and releases its `Arc<TtsEngine>`.
- **Poisoned `KokoroOnnxBackend` session mutex recovery:** Recovers the mutex guard with `PoisonError::into_inner` so a panic during `session.run` does not permanently fail subsequent synthesis calls.

## [0.2.0] - 2026-12-18

### Added
- **Zero-boilerplate "cozy" entry points:** `TtsEngine::load()` (auto-discovers local models and downloads if `download` is enabled), `TtsEngine::say(&text)` (synthesizes to `AudioBuffer` with `default_voice()`), `TtsEngine::speak(&text)` (`playback` feature, speaks through default OS speakers), and `TtsEngine::default_voice()`.
- **Pure-`std` local asset discovery (`assets` module):** `discover_assets`, `discover_assets_in`, `platform_cache_dir`, `DiscoveredAssets`, and `TtsEngineBuilder::auto_discover()` check `CADENZIA_MODEL_PATH`/`CADENZIA_VOICES_PATH`, `CADENZIA_MODEL_DIR`, `./models/`, `CADENZIA_CACHE_DIR`, and the platform cache directory even when `download` is disabled.
- **Enterprise-friendly downloads, retries & progress (`download` feature):** `DownloadOptions` (including `retries`, `timeout`, `offline`, `mirror_url`, `model_url`, `voices_url`, `on_progress`), `DownloadProgress`, `ensure_default_assets_with`, `ensure_asset_with`, `build_http_agent`, and `TtsEngineBuilder::auto_download_with`. Uses `rustls-platform-verifier` (MIT/Apache-2.0) to trust OS/corporate root CAs, honors `HTTPS_PROXY`/`HTTP_PROXY`/`NO_PROXY`, and supports mirror/URL overrides (`CADENZIA_MIRROR_URL`, `CADENZIA_MODEL_URL`, `CADENZIA_VOICES_URL`, `CADENZIA_CACHE_DIR`).
- **Standalone installer binary (`cli` feature):** `cadenzia-fetch` CLI (`--dir`, `--mirror`, `--model-url`, `--voices-url`, `--verify-only` / `--offline`, `--print-dir`) so downstream projects can pre-fetch and SHA-256-verify models without a custom `xtask`.
- **Leaner & flexible `ort` integration:** Dropped unused default `ort` features (`ndarray`, `tracing`), switched `ort` to caret requirement `2.0.0-rc.15`, split `ort-download-binaries` (default) from opt-in `ort-load-dynamic`, and added `TtsEngineBuilder::ort_dylib_path` + `KokoroOnnxBackend::init_dynamic_runtime`.
- **Updated examples:** `speak` and `live_stream` now default to `auto_discover()` and log download progress when `--auto-download` is enabled.

## [0.1.0] - 2026-12-02

### Added
- **Pure-Rust MIT text frontend:** `DefaultNormalizer` (markdown stripping, dates, times, scientific/tech units, numeric ranges, URLs, emails, inline `[pause:...]` directives, and `[word](/ipa/)` phoneme overrides) and `TextStreamBuffer` for incremental token-by-token streaming.
- **Zero-GPL English phonemization:** `MisakiPhonemizer` (`misaki-rs` with `default-features = false`, zero `espeak-ng`) plus `EnglishOovFallback` letter-to-sound rules, hard-`g` (`gg`, `gu`, `git*`/`get*`) rules, and sorted modern/developer `TECH_LEXICON`.
- **Acoustic engine & backends:** `TtsEngine` / `TtsEngineBuilder` with swappable `AcousticBackend` trait and default `KokoroOnnxBackend` (`ort` runtime).
- **One-shot, owned, & background streaming API:** `TtsEngine::synthesize`, `TtsEngine::stream`, `TtsEngine::stream_owned`, `TtsEngine::stream_background`, interactive FIFO `LiveStream` / `LiveStreamWriter` / `LiveStreamReader` (`TtsEngine::live_stream`), and cooperative `StreamCancelHandle`.
- **Voice blending & presets:** `VoiceStore` `.npz` loader, 256-d embedding blending, and curated `VoiceParams` presets (`warm_narrator`, `crisp_assistant`, `conversational`, `british_narrator`).
- **Audio DSP & opt-in playback/download features:** Asymmetric edge fading (`6 ms` in / `14 ms` out) with silence trimming, RMS loudness normalization + soft peak limiting, pure-Rust windowed-sinc `AudioBuffer::resample`, WAV encoding (`wav`), SHA-256 verified model auto-download (`download`), and cross-platform non-blocking barge-in speaker playback via `AudioPlayer`, `PlaybackHandle` (`speak_async`, `speak_to_async`), and `LivePlayback` (`live_playback`, `live_playback_to`) (`playback`).
- **Examples & CI:** `speak`, `live_stream`, 13-case `qa_suite` benchmark, and Windows/macOS/Linux GitHub Actions CI matrix.
