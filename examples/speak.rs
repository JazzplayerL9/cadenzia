use std::path::PathBuf;
use std::process;
use std::time::Instant;

use cadenzia::{TtsEngine, VoiceParams};

fn print_usage() {
    eprintln!(
        "Usage: speak [OPTIONS] <TEXT>
       speak --model <PATH> --voices <PATH> --list-voices

Options:
  --model <PATH>         Path to Kokoro ONNX model (default: models/kokoro-v1.0.int8.onnx)
  --voices <PATH>        Path to voices .npz bundle (default: models/voices-v1.0.bin)
  --voice <ID>           Primary voice ID (default: af_heart)
  --blend <ID:WEIGHT>    Blend secondary voice (repeatable, e.g. af_bella:0.3)
  --speed <FLOAT>        Speaking speed multiplier 0.25..=3.0 (default: 1.0)
  --pause-scale <FLOAT>  Pause duration multiplier 0.0..=5.0 (default: 1.0)
  --out <PATH>           Output WAV file path (default: out.wav)
  --threads <N>          ONNX Runtime intra-op CPU thread count
  --list-voices          List available voices in the bundle and exit
  -h, --help             Show this help message"
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        process::exit(2);
    }

    let mut model_path = PathBuf::from("models/kokoro-v1.0.int8.onnx");
    let mut voices_path = PathBuf::from("models/voices-v1.0.bin");
    let mut voice = String::from("af_heart");
    let mut blends: Vec<(String, f32)> = Vec::new();
    let mut speed = 1.0_f32;
    let mut pause_scale = 1.0_f32;
    let mut out_path = PathBuf::from("out.wav");
    let mut threads: Option<usize> = None;
    let mut list_voices = false;
    let mut text_parts: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        let next_val = |idx: &mut usize, flag: &str| -> String {
            *idx += 1;
            if *idx >= args.len() {
                eprintln!("Missing value for {flag}");
                process::exit(2);
            }
            args[*idx].clone()
        };

        match arg.as_str() {
            "-h" | "--help" => {
                print_usage();
                return;
            }
            "--list-voices" => list_voices = true,
            "--model" => model_path = PathBuf::from(next_val(&mut i, "--model")),
            "--voices" => voices_path = PathBuf::from(next_val(&mut i, "--voices")),
            "--voice" => voice = next_val(&mut i, "--voice"),
            "--out" => out_path = PathBuf::from(next_val(&mut i, "--out")),
            "--blend" => {
                let raw = next_val(&mut i, "--blend");
                let Some((id, w_str)) = raw.split_once(':') else {
                    eprintln!("Invalid --blend '{raw}', expected VOICE:WEIGHT");
                    process::exit(2);
                };
                let w: f32 = w_str.parse().unwrap_or_else(|_| {
                    eprintln!("Invalid blend weight '{w_str}'");
                    process::exit(2);
                });
                blends.push((id.to_string(), w));
            }
            "--speed" => {
                let raw = next_val(&mut i, "--speed");
                speed = raw.parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --speed '{raw}'");
                    process::exit(2);
                });
            }
            "--pause-scale" => {
                let raw = next_val(&mut i, "--pause-scale");
                pause_scale = raw.parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --pause-scale '{raw}'");
                    process::exit(2);
                });
            }
            "--threads" => {
                let raw = next_val(&mut i, "--threads");
                threads = Some(raw.parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --threads '{raw}'");
                    process::exit(2);
                }));
            }
            other if other.starts_with('-') => {
                eprintln!("Unknown option: {other}");
                print_usage();
                process::exit(2);
            }
            _ => text_parts.push(arg.clone()),
        }
        i += 1;
    }

    let mut builder = TtsEngine::builder()
        .model_path(&model_path)
        .voices_path(&voices_path);
    if let Some(t) = threads {
        builder = builder.threads(t);
    }

    let engine = builder.build().unwrap_or_else(|e| {
        eprintln!("Failed to initialize TTS engine: {e}");
        process::exit(1);
    });

    if list_voices {
        for name in engine.voices() {
            println!("{name}");
        }
        return;
    }

    let text = text_parts.join(" ");
    if text.trim().is_empty() {
        eprintln!("No input text provided.");
        print_usage();
        process::exit(2);
    }

    let mut params = VoiceParams::new(voice)
        .speed(speed)
        .pause_scale(pause_scale);
    for (id, w) in blends {
        params = params.blend(id, w);
    }

    let started = Instant::now();
    let audio = engine.synthesize(&text, &params).unwrap_or_else(|e| {
        eprintln!("Synthesis failed: {e}");
        process::exit(1);
    });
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
