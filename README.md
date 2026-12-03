# Cadenzia

[![Crates.io](https://img.shields.io/crates/v/cadenzia.svg)](https://crates.io/crates/cadenzia)
[![Docs.rs](https://docs.rs/cadenzia/badge.svg)](https://docs.rs/cadenzia)
[![CI](https://github.com/JazzplayerL9/cadenzia/actions/workflows/ci.yml/badge.svg)](https://github.com/JazzplayerL9/cadenzia/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Fast, local, zero-GPL Rust text-to-speech library.**

Cadenzia provides an ergonomic single-crate Rust API for local neural speech synthesis on CPU—with **no Python runtime**, **no `espeak-ng` GPL dependencies**, and a decoupled trait architecture ready for custom-trained models.

## Features

- **MIT-licensed pure-Rust frontend:** Text normalization, prosody-aware paragraph/sentence/clause chunking, English G2P powered by [`misaki-rs`](https://crates.io/crates/misaki-rs) (`default-features = false`, zero `espeak-ng`), and a pure-Rust out-of-vocabulary (OOV) letter-to-sound fallback so unknown names, camelCase identifiers, and acronyms never drop silently.
- **Tunable voice parameters:** Blend multiple speaker style embeddings, adjust native speaking rate (`speed`), tune clause/sentence/paragraph breathing room (`pause_scale`), add pronunciation/IPA overrides, and normalize RMS loudness with soft-peak limiting.
- **One-shot & streaming API:** Generate complete `AudioBuffer` PCM (`Vec<f32>` at 24 kHz) or iterate lazily over `AudioChunk`s for low time-to-first-audio playback.
- **Swappable acoustic backend:** Ships with an `ort` (ONNX Runtime) Kokoro v1.0 backend (`kokoro-v1.0.int8.onnx`), behind the `AcousticBackend` trait so custom PyTorch-exported ONNX checkpoints or pure-Rust backends plug in cleanly later.
- **Zero forced audio hardware deps:** Core output is pure `f32` PCM (`24 kHz`), with pure-Rust windowed-sinc resampling (`AudioBuffer::resample`), WAV encoding (`wav`), verified model auto-download (`download`), and live speaker playback (`playback`) as opt-in features.

## Quickstart

Add `cadenzia` to your `Cargo.toml`:

```toml
[dependencies]
cadenzia = "0.1"
```

Synthesize speech in a few lines:

```rust
use cadenzia::{TtsEngine, VoiceParams};

fn main() -> cadenzia::Result<()> {
    let engine = TtsEngine::builder()
        .model_path("models/kokoro-v1.0.int8.onnx")
        .voices_path("models/voices-v1.0.bin")
        .build()?;

    let params = VoiceParams::new("af_heart")
        .blend("af_bella", 0.3)
        .speed(1.05)
        .pause_scale(1.1);

    let audio = engine.synthesize(
        "Hello from Cadenzia! Local Rust speech for $0.00.",
        &params,
    )?;
    audio.save_wav("hello.wav")?;

    // Or stream chunk-by-chunk for low latency:
    for chunk in engine.stream("First clause, then the second sentence.", &params)? {
        let chunk = chunk?;
        println!("Chunk {}: {:.2}s", chunk.index, chunk.duration_secs());
    }
    Ok(())
}
```

## Voice Parameters

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `voice` | `"af_heart"` | Primary speaker ID (`af_*`, `am_*`, `bf_*`, `bm_*`, etc.) |
| `blend(id, weight)` | `[]` | Linear interpolation of 256-d speaker style vectors (`0.0..=1.0`) |
| `speed` | `1.0` | Native model speaking rate (`0.25..=3.0`) |
| `pause_scale` | `1.0` | Scales clause (120 ms), sentence (280 ms), and paragraph (520 ms) pauses |
| `crossfade_ms` | `10.0` | Equal-power cosine crossfade between adjacent chunks |
| `trim_silence` | `true` | Trims dead-air margins per chunk with asymmetric edge fades (6 ms in / 14 ms out) and a 22 ms margin |
| `target_rms_db` | `Some(-18.0)` | RMS loudness normalization + soft limiter (`None` disables) |
| `dialect` | Auto | Inferred from voice prefix (`b*` -> `EnGb`, else `EnUs`), or overridden |

Curated presets are also available on `VoiceParams`: `VoiceParams::warm_narrator()`, `crisp_assistant()`, `conversational()`, and `british_narrator()` (usable in the CLI via `--preset warm`).

## Real-World Text Normalization & Inline Pauses

`DefaultNormalizer` prepares messy real-world input automatically in pure Rust before phonemization:

- **Markdown cleanup:** Strips headings, bold/italic markers, inline code, links, images, blockquotes, and bullets (preserving `[word](/ipa/)` phoneme overrides and `[pause:...]` tags).
- **Dates & times:** Expands `2026-12-02`, `12/02/2026`, `Dec 2, 2026`, `9:00 AM`, `3:45 PM`, and `14:30`.
- **Units & ranges:** Expands `24kHz`, `16GB`, `50ms`, `-18dB`, `72°F`, `22°C`, `100Mbps`, `65mph`, `50%`, and `10-20`.
- **URLs & emails:** Converts `https://github.com/JazzplayerL9/cadenzia` and `hello@cadenzia.dev` into natural spoken form.
- **Inline pauses:** Insert `[pause:400ms]` or `[pause:0.5s]` anywhere in text for explicit breathing room (independent of `pause_scale`).

## Running the CLI Example

Download the Apache-2.0 Kokoro v1.0 int8 model (~88 MB) and voices bundle (~27 MB) into `models/` (gitignored):

```bash
mkdir -p models
curl -fL https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx -o models/kokoro-v1.0.int8.onnx
curl -fL https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin -o models/voices-v1.0.bin
```

Then run the `speak` example (save a WAV, resample to 48 kHz, or stream directly to your speakers with `--features playback -- --play`):

```bash
cargo run --release --example speak -- \
  --voice af_heart \
  --blend af_bella:0.3 \
  --speed 1.0 \
  --sample-rate 48000 \
  --out hello.wav \
  "Hello from Cadenzia! Synthesized locally in Rust."

# Stream directly to speakers with low time-to-first-audio:
cargo run --release --features playback --example speak -- \
  --voice af_heart --play "Hello from Cadenzia!"

# Interactive REPL / token-by-token LLM streaming demo:
cargo run --release --features playback --example live_stream -- --demo

# Run the 13-case voice realism, G2P, and RTF QA benchmark (optionally saving WAVs):
cargo run --release --example qa_suite -- --out-dir models/qa
```

Or enable the `download` feature in your app and call `TtsEngine::builder().auto_download().build()` (or pass `--auto-download` to `speak` or `live_stream`) to fetch and SHA-256-verify the Apache-2.0 assets into your platform cache directory automatically.

## Real-Time Streaming & Barge-In Playback

For conversational agents or streaming LLM token deltas, open an interactive FIFO `LiveStream` (PCM chunks) or `LivePlayback` session (direct OS speakers with instant barge-in cancellation):

```rust
use std::sync::Arc;
use cadenzia::{TtsEngine, VoiceParams};

# fn demo(engine: Arc<TtsEngine>) -> cadenzia::Result<()> {
let params = VoiceParams::conversational();

// Push tokens from a producer and read ordered PCM chunks as sentences complete:
let (writer, reader) = engine.live_stream(params.clone())?.split();
std::thread::spawn(move || {
    for token in ["Hello ", "there! ", "How ", "can I help?"] {
        let _ = writer.push_text(token);
    }
    writer.finish();
});
for chunk in reader {
    let chunk = chunk?;
    let _samples = chunk.samples;
}

// Or stream tokens straight to OS speakers with instant barge-in stop():
#[cfg(feature = "playback")]
{
    let live = engine.live_playback(params)?;
    live.push_text("Interruptible streaming ")?;
    live.push_text("response.")?;
    live.finish()?; // or call `live.stop()` anytime for instant barge-in
}
# Ok(())
# }
```

### Cross-Platform Audio Support

Opt-in speaker playback (`features = ["playback"]`) uses `rodio` / `cpal` (MIT / Apache-2.0):

- **Windows:** Native WASAPI (no extra system packages required)
- **macOS:** Native CoreAudio (no extra system packages required)
- **Linux:** ALSA / PulseAudio / PipeWire (requires `libasound2-dev` + `pkg-config` at build time when `playback` is enabled; core synthesis without `playback` needs zero audio system dependencies)

## Swapping in Custom-Trained Weights Later

Cadenzia separates the text frontend and audio post-processor from acoustic inference via three traits:

- `TextNormalizer`
- `Phonemizer`
- `AcousticBackend`

When you train your own voice or acoustic model in PyTorch and export it to ONNX (or implement a pure-Rust `candle` backend), implement `AcousticBackend` and pass it via `TtsEngine::builder().with_backend(Arc::new(your_backend))`.

## Cargo Features

- `backend-ort` *(default)*: Enables `KokoroOnnxBackend` via `ort`.
- `wav` *(default)*: Enables `AudioBuffer::save_wav` and `to_wav_bytes` via `hound`.
- `download`: Enables `TtsEngineBuilder::auto_download` with SHA-256 verification via `ureq` + `sha2`.
- `playback`: Enables `AudioPlayer`, `TtsEngine::speak_blocking`, and `TtsEngine::speak_to` via `rodio` (requires ALSA dev headers on Linux).

## Licensing

- **Cadenzia source code:** [MIT License](LICENSE)
- **G2P & text frontend (`misaki-rs` without `espeak`):** MIT (zero GPL / `espeak-ng` dependencies)
- **Default Kokoro-82M v1.0 ONNX weights & voice embeddings:** Apache-2.0 (loaded externally at runtime; not bundled in this repository)
