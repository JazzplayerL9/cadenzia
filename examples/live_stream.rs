//! Real-time token streaming and interactive barge-in playback example for Cadenzia.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::exit,
    reason = "CLI example writes user output and exits on invalid CLI arguments"
)]

use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process;
use std::sync::Arc;
use std::time::Instant;

use cadenzia::{TtsEngine, TtsEngineBuilder, VoiceParams};

struct CliArgs {
    model_path: Option<PathBuf>,
    voices_path: Option<PathBuf>,
    auto_download: bool,
    preset: Option<String>,
    voice: Option<String>,
    speed: Option<f32>,
    threads: Option<usize>,
    no_audio: bool,
    demo: bool,
}

fn print_usage() {
    eprintln!(
        "Usage: live_stream [OPTIONS]

Options:
  --model <PATH>      Path to Kokoro ONNX model (default: auto-discovered)
  --voices <PATH>     Path to voices .npz bundle (default: auto-discovered)
  --auto-download     Download & verify Apache-2.0 Kokoro assets (requires `download` feature)
  --preset <NAME>     Voice preset: warm | crisp | conversational | british (default: warm)
  --voice <ID>        Override primary voice ID
  --speed <FLOAT>     Speaking speed multiplier 0.25..=3.0
  --threads <N>       ONNX Runtime intra-op CPU thread count
  --no-audio          Synthesize with stream_background without opening audio hardware
  --demo              Simulate token-by-token LLM stream through TextStreamBuffer and exit
  -h, --help          Show this help message"
    );
}

fn parse_args() -> CliArgs {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = CliArgs {
        model_path: None,
        voices_path: None,
        auto_download: false,
        preset: None,
        voice: None,
        speed: None,
        threads: None,
        no_audio: false,
        demo: false,
    };

    let mut i = 0;
    while i < args.len() {
        apply_arg(&args, &mut i, &mut cfg);
        i += 1;
    }
    cfg
}

fn apply_arg(args: &[String], i: &mut usize, cfg: &mut CliArgs) {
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
        "--auto-download" => cfg.auto_download = true,
        "--no-audio" => cfg.no_audio = true,
        "--demo" => cfg.demo = true,
        "--model" => cfg.model_path = Some(PathBuf::from(next_val(i, "--model"))),
        "--voices" => cfg.voices_path = Some(PathBuf::from(next_val(i, "--voices"))),
        "--preset" => cfg.preset = Some(next_val(i, "--preset")),
        "--voice" => cfg.voice = Some(next_val(i, "--voice")),
        "--speed" => cfg.speed = Some(parse_num(&next_val(i, "--speed"), "--speed")),
        "--threads" => cfg.threads = Some(parse_num(&next_val(i, "--threads"), "--threads")),
        other => {
            eprintln!("Unknown option: {other}");
            print_usage();
            process::exit(2);
        }
    }
}

fn parse_num<T: std::str::FromStr>(raw: &str, label: &str) -> T {
    raw.parse().unwrap_or_else(|_| {
        eprintln!("Invalid {label} '{raw}'");
        process::exit(2);
    })
}

fn build_engine(cfg: &CliArgs) -> Arc<TtsEngine> {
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
    Arc::new(builder.build().unwrap_or_else(|e| {
        eprintln!("Failed to initialize TTS engine: {e}");
        process::exit(1);
    }))
}

#[cfg(feature = "download")]
fn enable_auto_download(builder: TtsEngineBuilder) -> TtsEngineBuilder {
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
fn enable_auto_download(_builder: TtsEngineBuilder) -> TtsEngineBuilder {
    eprintln!(
        "Auto-download requires the 'download' Cargo feature. Rebuild with:\n  cargo run --release --features download --example live_stream -- --auto-download"
    );
    process::exit(2);
}

fn resolve_preset(name: &str) -> Option<VoiceParams> {
    match name {
        "warm" => Some(VoiceParams::warm_narrator()),
        "crisp" => Some(VoiceParams::crisp_assistant()),
        "conversational" => Some(VoiceParams::conversational()),
        "british" => Some(VoiceParams::british_narrator()),
        _ => None,
    }
}

fn build_initial_params(cfg: &CliArgs) -> VoiceParams {
    let preset_name = cfg.preset.as_deref().unwrap_or("warm");
    let mut params = resolve_preset(preset_name).unwrap_or_else(|| {
        eprintln!(
            "Unknown preset '{preset_name}' (expected: warm, crisp, conversational, british)"
        );
        process::exit(2);
    });
    if let Some(v) = &cfg.voice {
        params.voice.clone_from(v);
        params.blends.clear();
    }
    if let Some(s) = cfg.speed {
        params = params.speed(s);
    }
    params
}

fn main() {
    let cfg = parse_args();
    let engine = build_engine(&cfg);
    let mut params = build_initial_params(&cfg);

    if cfg.demo {
        run_demo(&engine, &params, cfg.no_audio);
        return;
    }

    run_repl(&engine, &mut params, cfg.no_audio);
}

fn run_demo(engine: &Arc<TtsEngine>, params: &VoiceParams, no_audio: bool) {
    const TOKENS: &[&str] = &[
        "Welcome ",
        "to ",
        "Cadenzia's ",
        "real-time ",
        "streaming ",
        "demo. ",
        "It ",
        "supports ",
        "Dr. ",
        "Smith ",
        "and ",
        "https://github.com/JazzplayerL9/cadenzia. ",
        "When ",
        "text ",
        "arrives ",
        "token ",
        "by ",
        "token, ",
        "the ",
        "stream ",
        "buffer ",
        "speaks ",
        "[pause:300",
        "ms] ",
        "every ",
        "completed ",
        "clause ",
        "immediately! ",
        "Final ",
        "trailing ",
        "phrase",
    ];

    let mut sink = init_sink(no_audio);
    let started = Instant::now();
    let mut ttfa_secs: Option<f32> = None;
    let mut total_audio_secs = 0.0_f32;
    let mut total_chunks = 0_usize;

    let (writer, reader) = engine
        .live_stream(params.clone())
        .unwrap_or_else(|e| {
            eprintln!("Failed to open live stream: {e}");
            process::exit(1);
        })
        .split();

    let producer = std::thread::spawn(move || {
        for token in TOKENS {
            if let Err(e) = writer.push_text(token) {
                eprintln!("Live stream push failed: {e}");
                break;
            }
        }
        writer.finish();
    });

    for chunk_res in reader {
        let chunk = chunk_res.unwrap_or_else(|e| {
            eprintln!("Chunk synthesis error: {e}");
            process::exit(1);
        });
        if ttfa_secs.is_none() {
            let ttfa = started.elapsed().as_secs_f32();
            ttfa_secs = Some(ttfa);
            println!("[first audio] {ttfa:.3}s");
        }
        println!(
            "[chunk {}] {} ({:.2}s)",
            chunk.index,
            chunk.text,
            chunk.duration_secs()
        );
        total_audio_secs += chunk.duration_secs();
        total_chunks += 1;
        enqueue_sink(&mut sink, &chunk);
    }
    let _ = producer.join();

    finish_sink(&sink);
    let synth_secs = started.elapsed().as_secs_f32();
    let rtf = if total_audio_secs > 0.0 {
        synth_secs / total_audio_secs
    } else {
        0.0
    };
    println!(
        "Demo complete: chunks={total_chunks}, TTFA={:.3}s, audio={total_audio_secs:.2}s, total_time={synth_secs:.2}s, RTF={rtf:.3}x",
        ttfa_secs.unwrap_or(0.0)
    );
}

fn print_repl_help() {
    println!(
        "Interactive commands: /preset <name>, /voice <id>, /speed <f32>, /pause, /resume, /stop, /voices, /quit"
    );
}

fn run_repl(engine: &Arc<TtsEngine>, params: &mut VoiceParams, no_audio: bool) {
    let mut controller = init_repl(no_audio);
    println!("Cadenzia live stream REPL ready (voice: {}).", params.voice);
    print_repl_help();

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    for line_res in stdin.lock().lines() {
        let Ok(line) = line_res else {
            break;
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with('/') {
            if !handle_command(trimmed, engine, params, &mut controller) {
                break;
            }
        } else {
            speak_repl(&mut controller, engine, trimmed, params);
        }
        print!("> ");
        let _ = stdout.flush();
    }
    stop_repl(&mut controller);
}

fn handle_command(
    cmd: &str,
    engine: &Arc<TtsEngine>,
    params: &mut VoiceParams,
    controller: &mut ReplState,
) -> bool {
    let mut parts = cmd.splitn(2, ' ');
    let op = parts.next().unwrap_or("");
    let arg = parts.next().unwrap_or("").trim();

    match op {
        "/quit" | "/exit" => return false,
        "/stop" => stop_repl(controller),
        "/pause" => pause_repl(controller),
        "/resume" => resume_repl(controller),
        "/voices" => {
            for v in engine.voices() {
                println!("{v}");
            }
        }
        "/preset" => apply_preset_cmd(arg, params),
        "/voice" if !arg.is_empty() => {
            arg.clone_into(&mut params.voice);
            params.blends.clear();
            println!("Voice set to {}", params.voice);
        }
        "/speed" => {
            if let Ok(speed) = arg.parse::<f32>() {
                params.speed = speed;
                println!("Speed set to {:.2}x", params.speed);
            } else {
                eprintln!("Invalid speed '{arg}'");
            }
        }
        _ => print_repl_help(),
    }
    true
}

fn apply_preset_cmd(arg: &str, params: &mut VoiceParams) {
    if let Some(p) = resolve_preset(arg) {
        *params = p;
        println!("Switched to preset '{arg}' (voice: {})", params.voice);
    } else {
        eprintln!("Unknown preset '{arg}' (expected: warm, crisp, conversational, british)");
    }
}

fn speak_headless(engine: &Arc<TtsEngine>, text: &str, params: &VoiceParams) {
    let started = Instant::now();
    match engine.stream_background(text, params.clone(), 4) {
        Ok(stream) => {
            let mut total_secs = 0.0_f32;
            let mut chunks = 0_usize;
            for res in stream {
                match res {
                    Ok(c) => {
                        total_secs += c.duration_secs();
                        chunks += 1;
                    }
                    Err(e) => {
                        eprintln!("Synthesis error: {e}");
                        return;
                    }
                }
            }
            println!(
                "Synthesized {chunks} chunk(s), {total_secs:.2}s audio in {:.3}s",
                started.elapsed().as_secs_f32()
            );
        }
        Err(e) => eprintln!("Synthesis failed: {e}"),
    }
}

#[cfg(feature = "playback")]
type SinkState = Option<cadenzia::AudioPlayer>;

#[cfg(feature = "playback")]
struct ReplState {
    player: Option<cadenzia::AudioPlayer>,
    active: Option<cadenzia::PlaybackHandle>,
}

#[cfg(feature = "playback")]
fn init_sink(no_audio: bool) -> SinkState {
    if no_audio {
        None
    } else {
        Some(cadenzia::AudioPlayer::try_default().unwrap_or_else(|e| {
            eprintln!("Failed to open audio device (use --no-audio for headless): {e}");
            process::exit(1);
        }))
    }
}

#[cfg(feature = "playback")]
fn enqueue_sink(sink: &mut SinkState, chunk: &cadenzia::AudioChunk) {
    if let Some(player) = sink {
        player.enqueue_chunk(chunk);
    }
}

#[cfg(feature = "playback")]
fn finish_sink(sink: &SinkState) {
    if let Some(player) = sink {
        player.sleep_until_end();
    }
}

#[cfg(feature = "playback")]
fn init_repl(no_audio: bool) -> ReplState {
    ReplState {
        player: init_sink(no_audio),
        active: None,
    }
}

#[cfg(feature = "playback")]
fn speak_repl(state: &mut ReplState, engine: &Arc<TtsEngine>, text: &str, params: &VoiceParams) {
    if let Some(player) = &state.player {
        if let Some(prev) = state.active.take() {
            prev.stop();
        }
        match engine.speak_to_async(player, text, params.clone()) {
            Ok(handle) => state.active = Some(handle),
            Err(e) => eprintln!("Playback failed: {e}"),
        }
    } else {
        speak_headless(engine, text, params);
    }
}

#[cfg(feature = "playback")]
fn stop_repl(state: &mut ReplState) {
    if let Some(handle) = state.active.take() {
        handle.stop();
    }
}

#[cfg(feature = "playback")]
fn pause_repl(state: &ReplState) {
    if let Some(handle) = &state.active {
        handle.pause();
    }
}

#[cfg(feature = "playback")]
fn resume_repl(state: &ReplState) {
    if let Some(handle) = &state.active {
        handle.resume();
    }
}

#[cfg(not(feature = "playback"))]
struct SinkState;

#[cfg(not(feature = "playback"))]
struct ReplState;

#[cfg(not(feature = "playback"))]
fn warn_no_playback_feature(no_audio: bool) {
    if !no_audio {
        eprintln!(
            "Note: built without the 'playback' Cargo feature (running headless; no audio output).\nRebuild with `--features playback` to hear audio:\n  cargo run --release --features playback --example live_stream"
        );
    }
}

#[cfg(not(feature = "playback"))]
fn init_sink(no_audio: bool) -> SinkState {
    warn_no_playback_feature(no_audio);
    SinkState
}

#[cfg(not(feature = "playback"))]
const fn enqueue_sink(_sink: &mut SinkState, _chunk: &cadenzia::AudioChunk) {}

#[cfg(not(feature = "playback"))]
const fn finish_sink(_sink: &SinkState) {}

#[cfg(not(feature = "playback"))]
fn init_repl(no_audio: bool) -> ReplState {
    warn_no_playback_feature(no_audio);
    ReplState
}

#[cfg(not(feature = "playback"))]
fn speak_repl(_state: &mut ReplState, engine: &Arc<TtsEngine>, text: &str, params: &VoiceParams) {
    speak_headless(engine, text, params);
}

#[cfg(not(feature = "playback"))]
const fn stop_repl(_state: &mut ReplState) {}

#[cfg(not(feature = "playback"))]
const fn pause_repl(_state: &ReplState) {}

#[cfg(not(feature = "playback"))]
const fn resume_repl(_state: &ReplState) {}
