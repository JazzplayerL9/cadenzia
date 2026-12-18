//! CLI example for synthesizing or playing speech with Cadenzia.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::exit,
    reason = "CLI example writes user output and exits on invalid CLI arguments"
)]

use std::path::PathBuf;
use std::process;
use std::time::Instant;

use cadenzia::{TtsEngine, VoiceParams};

struct CliArgs {
    model_path: Option<PathBuf>,
    voices_path: Option<PathBuf>,
    auto_download: bool,
    preset: Option<String>,
    voice: Option<String>,
    blends: Vec<(String, f32)>,
    speed: Option<f32>,
    pause_scale: Option<f32>,
    sample_rate: Option<u32>,
    play: bool,
    out_path: Option<PathBuf>,
    threads: Option<usize>,
    list_voices: bool,
    text: String,
}

fn print_usage() {
    eprintln!(
        "Usage: speak [OPTIONS] <TEXT>
       speak --model <PATH> --voices <PATH> --list-voices

Options:
  --model <PATH>         Path to Kokoro ONNX model (default: auto-discovered)
  --voices <PATH>        Path to voices .npz bundle (default: auto-discovered)
  --auto-download        Download & verify Apache-2.0 Kokoro assets to cache (requires `download` feature)
  --preset <NAME>        Voice preset: warm | crisp | conversational | british
  --voice <ID>           Primary voice ID (default: af_heart)
  --blend <ID:WEIGHT>    Blend secondary voice (repeatable, e.g. af_bella:0.3)
  --speed <FLOAT>        Speaking speed multiplier 0.25..=3.0 (default: 1.0)
  --pause-scale <FLOAT>  Pause duration multiplier 0.0..=5.0 (default: 1.0)
  --sample-rate <HZ>     Resample output to target sample rate (e.g. 44100 or 48000)
  --play                 Stream speech directly to default speakers (requires `playback` feature)
  --out <PATH>           Output WAV file path (default: out.wav unless --play is used alone)
  --threads <N>          ONNX Runtime intra-op CPU thread count
  --list-voices          List available voices in the bundle and exit
  -h, --help             Show this help message"
    );
}

fn parse_args() -> CliArgs {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        process::exit(2);
    }

    let mut cfg = CliArgs {
        model_path: None,
        voices_path: None,
        auto_download: false,
        preset: None,
        voice: None,
        blends: Vec::new(),
        speed: None,
        pause_scale: None,
        sample_rate: None,
        play: false,
        out_path: None,
        threads: None,
        list_voices: false,
        text: String::new(),
    };
    let mut text_parts: Vec<String> = Vec::new();
    let mut i = 0;

    while i < args.len() {
        apply_arg(&args, &mut i, &mut cfg, &mut text_parts);
        i += 1;
    }

    cfg.text = text_parts.join(" ");
    cfg
}

fn apply_arg(args: &[String], i: &mut usize, cfg: &mut CliArgs, text_parts: &mut Vec<String>) {
    let next_val = |idx: &mut usize, flag: &str| -> String {
        *idx += 1;
        if *idx >= args.len() {
            eprintln!("Missing value for {flag}");
            process::exit(2);
        }
        args[*idx].clone()
    };

    match args[*i].as_str() {
        "-h" | "--help" => {
            print_usage();
            process::exit(0);
        }
        "--list-voices" => cfg.list_voices = true,
        "--auto-download" => cfg.auto_download = true,
        "--play" => cfg.play = true,
        "--preset" => cfg.preset = Some(next_val(i, "--preset")),
        "--model" => cfg.model_path = Some(PathBuf::from(next_val(i, "--model"))),
        "--voices" => cfg.voices_path = Some(PathBuf::from(next_val(i, "--voices"))),
        "--voice" => cfg.voice = Some(next_val(i, "--voice")),
        "--out" => cfg.out_path = Some(PathBuf::from(next_val(i, "--out"))),
        "--blend" => {
            let raw = next_val(i, "--blend");
            let Some((id, w_str)) = raw.split_once(':') else {
                eprintln!("Invalid --blend '{raw}', expected VOICE:WEIGHT");
                process::exit(2);
            };
            let w: f32 = parse_num(w_str, "--blend weight");
            cfg.blends.push((id.to_owned(), w));
        }
        "--speed" => cfg.speed = Some(parse_num(&next_val(i, "--speed"), "--speed")),
        "--pause-scale" => {
            cfg.pause_scale = Some(parse_num(&next_val(i, "--pause-scale"), "--pause-scale"));
        }
        "--sample-rate" => {
            cfg.sample_rate = Some(parse_num(&next_val(i, "--sample-rate"), "--sample-rate"));
        }
        "--threads" => cfg.threads = Some(parse_num(&next_val(i, "--threads"), "--threads")),
        other if other.starts_with('-') => {
            eprintln!("Unknown option: {other}");
            print_usage();
            process::exit(2);
        }
        _ => text_parts.push(args[*i].clone()),
    }
}

fn parse_num<T: std::str::FromStr>(raw: &str, label: &str) -> T {
    raw.parse().unwrap_or_else(|_| {
        eprintln!("Invalid {label} '{raw}'");
        process::exit(2);
    })
}

fn build_engine(cfg: &CliArgs) -> TtsEngine {
    let mut builder = TtsEngine::builder().auto_discover();
    if let Some(model_path) = &cfg.model_path {
        builder = builder.model_path(model_path);
    }
    if let Some(voices_path) = &cfg.voices_path {
        builder = builder.voices_path(voices_path);
    }
    if cfg.auto_download {
        builder = enable_auto_download(builder);
    }
    if let Some(t) = cfg.threads {
        builder = builder.threads(t);
    }
    builder.build().unwrap_or_else(|e| {
        eprintln!("Failed to initialize TTS engine: {e}");
        process::exit(1);
    })
}

#[cfg(feature = "download")]
fn enable_auto_download(builder: cadenzia::TtsEngineBuilder) -> cadenzia::TtsEngineBuilder {
    let last_pct = std::sync::Mutex::new(None::<(&'static str, u64)>);
    let options = cadenzia::DownloadOptions::new().on_progress(move |ev| {
        if ev.cached {
            eprintln!("[cached]   {} (SHA-256 verified)", ev.asset);
        } else if let Some(total) = ev.total_bytes {
            let pct = ev.downloaded_bytes.saturating_mul(100) / total.max(1);
            let Ok(mut guard) = last_pct.lock() else {
                return;
            };
            let should_log = match *guard {
                Some((asset, prev)) if asset == ev.asset => pct >= prev + 10 || pct == 100,
                _ => true,
            };
            if should_log {
                *guard = Some((ev.asset, pct));
                eprintln!("[download] {} {pct}%", ev.asset);
            }
        }
    });
    builder.auto_download_with(options)
}

#[cfg(not(feature = "download"))]
fn enable_auto_download(_builder: cadenzia::TtsEngineBuilder) -> cadenzia::TtsEngineBuilder {
    eprintln!(
        "Auto-download requires the 'download' Cargo feature. Rebuild with:\n  cargo run --release --features download --example speak -- --auto-download ..."
    );
    process::exit(2);
}

fn build_params(cfg: &CliArgs) -> VoiceParams {
    let mut params = match cfg.preset.as_deref() {
        Some("warm") => VoiceParams::warm_narrator(),
        Some("crisp") => VoiceParams::crisp_assistant(),
        Some("conversational") => VoiceParams::conversational(),
        Some("british") => VoiceParams::british_narrator(),
        Some(other) => {
            eprintln!("Unknown preset '{other}' (expected: warm, crisp, conversational, british)");
            process::exit(2);
        }
        None => VoiceParams::default(),
    };
    if let Some(v) = &cfg.voice {
        params.voice.clone_from(v);
        params.blends.clear();
    }
    for (id, w) in &cfg.blends {
        params = params.blend(id, *w);
    }
    if let Some(s) = cfg.speed {
        params = params.speed(s);
    }
    if let Some(p) = cfg.pause_scale {
        params = params.pause_scale(p);
    }
    params
}

fn main() {
    let cfg = parse_args();
    let engine = build_engine(&cfg);

    if cfg.list_voices {
        for name in engine.voices() {
            println!("{name}");
        }
        return;
    }

    if cfg.text.trim().is_empty() {
        eprintln!("No input text provided.");
        print_usage();
        process::exit(2);
    }

    let params = build_params(&cfg);

    if cfg.play {
        run_playback(
            &engine,
            &cfg.text,
            &params,
            cfg.sample_rate,
            cfg.out_path.as_ref(),
        );
        return;
    }

    let out_path = cfg.out_path.unwrap_or_else(|| PathBuf::from("out.wav"));
    let started = Instant::now();
    let mut audio = engine.synthesize(&cfg.text, &params).unwrap_or_else(|e| {
        eprintln!("Synthesis failed: {e}");
        process::exit(1);
    });
    if let Some(target_sr) = cfg.sample_rate {
        audio = audio.resample(target_sr).unwrap_or_else(|e| {
            eprintln!("Resampling failed: {e}");
            process::exit(1);
        });
    }
    let elapsed = started.elapsed();

    audio.save_wav(&out_path).unwrap_or_else(|e| {
        eprintln!("Failed to save WAV '{}': {e}", out_path.display());
        process::exit(1);
    });

    let duration = audio.duration_secs();
    let rtf = if duration > 0.0 {
        elapsed.as_secs_f32() / duration
    } else {
        0.0
    };

    println!(
        "Wrote {} ({:.2}s @ {} Hz) in {:.3}s (RTF {:.3}x)",
        out_path.display(),
        duration,
        audio.sample_rate,
        elapsed.as_secs_f32(),
        rtf
    );
}

#[cfg(feature = "playback")]
fn run_playback(
    engine: &TtsEngine,
    text: &str,
    params: &VoiceParams,
    sample_rate: Option<u32>,
    save_path: Option<&PathBuf>,
) {
    use cadenzia::{AudioBuffer, AudioPlayer};

    let player = AudioPlayer::try_default().unwrap_or_else(|e| {
        eprintln!("Failed to open audio playback device: {e}");
        process::exit(1);
    });

    let started = Instant::now();
    let mut ttfa = None;
    let mut collected_samples = Vec::new();
    let mut effective_sr = engine.sample_rate();

    let stream = engine.stream(text, params).unwrap_or_else(|e| {
        eprintln!("Streaming synthesis failed: {e}");
        process::exit(1);
    });

    for chunk_res in stream {
        let mut chunk = chunk_res.unwrap_or_else(|e| {
            eprintln!("Chunk synthesis failed: {e}");
            process::exit(1);
        });
        if let Some(target_sr) = sample_rate {
            chunk = chunk.resample(target_sr).unwrap_or_else(|e| {
                eprintln!("Chunk resampling failed: {e}");
                process::exit(1);
            });
        }
        effective_sr = chunk.sample_rate;
        if ttfa.is_none() {
            let first = started.elapsed();
            ttfa = Some(first);
            println!("First audio chunk ready in {:.3}s", first.as_secs_f32());
        }
        if save_path.is_some() {
            collected_samples.extend_from_slice(&chunk.samples);
        }
        player.enqueue_chunk(&chunk);
    }

    if let Some(path) = save_path {
        let buf = AudioBuffer {
            samples: collected_samples,
            sample_rate: effective_sr,
        };
        buf.save_wav(path).unwrap_or_else(|e| {
            eprintln!("Failed to save WAV '{}': {e}", path.display());
            process::exit(1);
        });
        println!(
            "Saved {} ({:.2}s @ {} Hz)",
            path.display(),
            buf.duration_secs(),
            buf.sample_rate
        );
    }

    player.sleep_until_end();
}

#[cfg(not(feature = "playback"))]
fn run_playback(
    _engine: &TtsEngine,
    _text: &str,
    _params: &VoiceParams,
    _sample_rate: Option<u32>,
    _save_path: Option<&PathBuf>,
) {
    eprintln!(
        "Playback requires the 'playback' Cargo feature. Rebuild with:\n  cargo run --release --features playback --example speak -- --play ..."
    );
    process::exit(2);
}
