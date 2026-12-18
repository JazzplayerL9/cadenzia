//! Voice realism, G2P, and acoustic QA benchmark suite for Cadenzia.

#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    clippy::exit,
    reason = "QA benchmark prints tabular metrics and exits non-zero if any QA gate fails"
)]

use std::fs;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use cadenzia::text::chunk_text;
use cadenzia::{
    DefaultNormalizer, MisakiPhonemizer, Phonemizer, TextNormalizer, TtsEngine, VoiceParams,
};

struct CliArgs {
    model_path: Option<PathBuf>,
    voices_path: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    threads: Option<usize>,
}

struct QaCase {
    slug: &'static str,
    label: &'static str,
    voice: &'static str,
    blend: Option<(&'static str, f32)>,
    speed: f32,
    use_stream: bool,
    text: &'static str,
}

struct QaMetrics {
    duration_secs: f32,
    synth_secs: f32,
    ttfa_secs: Option<f32>,
    rtf: f32,
    peak: f32,
    rms: f32,
    max_delta: f32,
    passed: bool,
    issues: Vec<String>,
}

const QA_CASES: &[QaCase] = &[
    QaCase {
        slug: "01_homographs",
        label: "Homographs & POS",
        voice: "af_heart",
        blend: None,
        speed: 1.0,
        use_stream: false,
        text: "I read the book you read yesterday, while they live near the live wire.",
    },
    QaCase {
        slug: "02_currency",
        label: "Currency & Numbers",
        voice: "af_heart",
        blend: None,
        speed: 1.0,
        use_stream: false,
        text: "The invoice totals $1,250.75, up from $0.00 and $4.50 last quarter.",
    },
    QaCase {
        slug: "03_dates_times",
        label: "Dates & Times",
        voice: "af_bella",
        blend: None,
        speed: 1.0,
        use_stream: false,
        text: "Deploy scheduled for 2026-12-02 at 9:00 AM, with a sync at 3:05 PM and 14:30.",
    },
    QaCase {
        slug: "04_units_ranges",
        label: "Units & Ranges",
        voice: "am_michael",
        blend: None,
        speed: 1.0,
        use_stream: false,
        text: "Streaming 24kHz audio at -18dB using 16GB RAM, 1ms latency, 100Mbps, pages 10-20.",
    },
    QaCase {
        slug: "05_markdown_urls",
        label: "Markdown & URLs",
        voice: "af_heart",
        blend: None,
        speed: 1.0,
        use_stream: false,
        text: "## Status\nCheck **Cadenzia** at https://github.com/JazzplayerL9/cadenzia or email hello@cadenzia.dev.",
    },
    QaCase {
        slug: "06_oov_acronyms",
        label: "OOV & Acronyms",
        voice: "af_heart",
        blend: None,
        speed: 1.0,
        use_stream: false,
        text: "Cadenzia integrates PostgreSQL, kubectl, eBook tooling, and ZQW with zero GPL.",
    },
    QaCase {
        slug: "07_inline_pauses",
        label: "Inline Pauses",
        voice: "af_sky",
        blend: None,
        speed: 1.0,
        use_stream: false,
        text: "Ready? [pause:400ms] Set. [pause:400ms] Go!",
    },
    QaCase {
        slug: "08_multi_para",
        label: "Multi-Paragraph",
        voice: "af_heart",
        blend: Some(("af_bella", 0.3)),
        speed: 1.0,
        use_stream: false,
        text: "When building local voice software, tiny pauses between clauses and paragraphs make narration feel natural rather than rushed.\n\nCadenzia keeps every piece modular, so you can swap voices, tune pacing, or drop in custom weights without changing application code.",
    },
    QaCase {
        slug: "09_british_dialect",
        label: "British Dialect",
        voice: "bm_george",
        blend: None,
        speed: 1.0,
        use_stream: false,
        text: "Good evening from London! The schedule starts at 3:45 PM near St. James.",
    },
    QaCase {
        slug: "10_blend_dialogue",
        label: "Blended Dialogue",
        voice: "af_heart",
        blend: Some(("af_bella", 0.35)),
        speed: 1.0,
        use_stream: false,
        text: "Wait — you're telling me all of this runs locally on CPU? That's genuinely impressive.",
    },
    QaCase {
        slug: "11_speed_sweep",
        label: "Fast Rate (1.25x)",
        voice: "am_adam",
        blend: None,
        speed: 1.25,
        use_stream: false,
        text: "High-speed narration must stay intelligible without clipping or swallowed endings.",
    },
    QaCase {
        slug: "12_stream_ttfa",
        label: "Streaming TTFA",
        voice: "af_heart",
        blend: Some(("af_bella", 0.3)),
        speed: 1.0,
        use_stream: true,
        text: "Streaming begins playing the very first clause immediately. Meanwhile, subsequent sentences synthesize smoothly in the background without audible gaps.",
    },
    QaCase {
        slug: "13_tech_hard_g",
        label: "Tech & Hard-G",
        voice: "af_heart",
        blend: Some(("af_bella", 0.3)),
        speed: 0.98,
        use_stream: false,
        text: "GitHub, GitLab, gitfoo, logger, debugger, guild, guest, ONNX, Wasm, Nginx, Tokio, and Serde.",
    },
];

fn print_usage() {
    eprintln!(
        "Usage: qa_suite [OPTIONS]

Options:
  --model <PATH>    Path to Kokoro ONNX model (default: auto-discovered)
  --voices <PATH>   Path to voices .npz bundle (default: auto-discovered)
  --out-dir <DIR>   Optional directory to save WAV outputs for listening review
  --threads <N>     ONNX Runtime intra-op CPU thread count
  -h, --help        Show this help message"
    );
}

fn parse_args() -> CliArgs {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut cfg = CliArgs {
        model_path: None,
        voices_path: None,
        out_dir: None,
        threads: None,
    };
    let mut i = 0;

    while i < args.len() {
        let next_val = |idx: &mut usize, flag: &str| -> String {
            *idx += 1;
            if *idx >= args.len() {
                eprintln!("Missing value for {flag}");
                process::exit(2);
            }
            args[*idx].clone()
        };

        match args[i].as_str() {
            "-h" | "--help" => {
                print_usage();
                process::exit(0);
            }
            "--model" => cfg.model_path = Some(PathBuf::from(next_val(&mut i, "--model"))),
            "--voices" => cfg.voices_path = Some(PathBuf::from(next_val(&mut i, "--voices"))),
            "--out-dir" => cfg.out_dir = Some(PathBuf::from(next_val(&mut i, "--out-dir"))),
            "--threads" => {
                let raw = next_val(&mut i, "--threads");
                cfg.threads = Some(raw.parse().unwrap_or_else(|_| {
                    eprintln!("Invalid --threads '{raw}'");
                    process::exit(2);
                }));
            }
            other => {
                eprintln!("Unknown option: {other}");
                print_usage();
                process::exit(2);
            }
        }
        i += 1;
    }

    cfg
}

fn evaluate_case(
    engine: &TtsEngine,
    normalizer: &DefaultNormalizer,
    phonemizer: &MisakiPhonemizer,
    case: &QaCase,
    out_dir: Option<&PathBuf>,
) -> QaMetrics {
    let mut params = VoiceParams::new(case.voice).speed(case.speed);
    if let Some((b_voice, weight)) = case.blend {
        params = params.blend(b_voice, weight);
    }

    let mut issues = Vec::new();
    let spoken_text = normalizer.normalize(case.text);
    for chunk in chunk_text(&spoken_text, 220) {
        match phonemizer.phonemize(&chunk.text, params.effective_dialect()) {
            Ok(ipa) if ipa.contains('❓') => {
                issues.push(format!("unknown marker ❓ in chunk '{}'", chunk.text));
            }
            Ok(_) => {}
            Err(e) => issues.push(format!("phonemizer error: {e}")),
        }
    }

    let started = Instant::now();
    let (buf, ttfa_secs) = if case.use_stream {
        run_stream_case(engine, case.text, &params, started, &mut issues)
    } else {
        let buf = match engine.synthesize(case.text, &params) {
            Ok(b) => b,
            Err(e) => {
                issues.push(format!("synthesize error: {e}"));
                cadenzia::AudioBuffer {
                    samples: Vec::new(),
                    sample_rate: engine.sample_rate(),
                }
            }
        };
        (buf, None)
    };
    let synth_secs = started.elapsed().as_secs_f32();
    let duration_secs = buf.duration_secs();
    let rtf = if duration_secs > 0.0 {
        synth_secs / duration_secs
    } else {
        f32::INFINITY
    };

    let (peak, rms, max_delta, all_finite) = inspect_waveform(&buf.samples);
    if !all_finite {
        issues.push("non-finite samples detected".to_owned());
    }
    if duration_secs <= 0.2 {
        issues.push(format!("duration too short: {duration_secs:.2}s"));
    }
    if !(0.15..=0.99).contains(&peak) {
        issues.push(format!("peak {peak:.4} outside 0.15..=0.99"));
    }
    if !(0.04..=0.25).contains(&rms) {
        issues.push(format!("rms {rms:.4} outside 0.04..=0.25"));
    }
    if rtf >= 1.0 {
        issues.push(format!("RTF {rtf:.3}x >= 1.0"));
    }
    if max_delta > 1.5 {
        issues.push(format!("discontinuity max_delta={max_delta:.3} > 1.5"));
    }

    if let Some(dir) = out_dir
        && !buf.samples.is_empty()
    {
        let wav_path = dir.join(format!("{}.wav", case.slug));
        if let Err(e) = buf.save_wav(&wav_path) {
            issues.push(format!("failed to save {}: {e}", wav_path.display()));
        }
    }

    let passed = issues.is_empty();
    QaMetrics {
        duration_secs,
        synth_secs,
        ttfa_secs,
        rtf,
        peak,
        rms,
        max_delta,
        passed,
        issues,
    }
}

fn run_stream_case(
    engine: &TtsEngine,
    text: &str,
    params: &VoiceParams,
    started: Instant,
    issues: &mut Vec<String>,
) -> (cadenzia::AudioBuffer, Option<f32>) {
    let mut samples = Vec::new();
    let mut sr = engine.sample_rate();
    let mut ttfa_secs = None;

    match engine.stream(text, params) {
        Ok(stream) => {
            for res in stream {
                match res {
                    Ok(chunk) => {
                        if ttfa_secs.is_none() {
                            ttfa_secs = Some(started.elapsed().as_secs_f32());
                        }
                        sr = chunk.sample_rate;
                        samples.extend_from_slice(&chunk.samples);
                    }
                    Err(e) => {
                        issues.push(format!("stream error: {e}"));
                        break;
                    }
                }
            }
        }
        Err(e) => issues.push(format!("stream init error: {e}")),
    }

    (
        cadenzia::AudioBuffer {
            samples,
            sample_rate: sr,
        },
        ttfa_secs,
    )
}

fn inspect_waveform(samples: &[f32]) -> (f32, f32, f32, bool) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0, true);
    }
    let mut peak = 0.0_f32;
    let mut sum_sq = 0.0_f64;
    let mut max_delta = 0.0_f32;
    let mut all_finite = true;
    let mut prev = samples[0];

    for (idx, &s) in samples.iter().enumerate() {
        if !s.is_finite() {
            all_finite = false;
            continue;
        }
        let abs = s.abs();
        if abs > peak {
            peak = abs;
        }
        let v = f64::from(s);
        sum_sq = v.mul_add(v, sum_sq);
        if idx > 0 {
            let d = (s - prev).abs();
            if d > max_delta {
                max_delta = d;
            }
        }
        prev = s;
    }

    let rms = (sum_sq / samples.len() as f64).sqrt() as f32;
    (peak, rms, max_delta, all_finite)
}

fn main() {
    let cfg = parse_args();
    if let Some(dir) = &cfg.out_dir
        && let Err(e) = fs::create_dir_all(dir)
    {
        eprintln!("Failed to create output directory '{}': {e}", dir.display());
        process::exit(1);
    }

    let mut builder = TtsEngine::builder().auto_discover();
    if let Some(model_path) = &cfg.model_path {
        builder = builder.model_path(model_path);
    }
    if let Some(voices_path) = &cfg.voices_path {
        builder = builder.voices_path(voices_path);
    }
    if let Some(t) = cfg.threads {
        builder = builder.threads(t);
    }

    let engine = builder.build().unwrap_or_else(|e| {
        eprintln!("Failed to initialize TTS engine: {e}");
        process::exit(1);
    });
    let normalizer = DefaultNormalizer::new();
    let phonemizer = MisakiPhonemizer::new();

    println!(
        "{:<20} {:<10} {:>7} {:>7} {:>7} {:>7} {:>6} {:>6} {:>6}  Status",
        "Case", "Voice", "Dur(s)", "Gen(s)", "RTF", "TTFA", "Peak", "RMS", "MaxΔ"
    );
    println!("{}", "-".repeat(94));

    let mut total_dur = 0.0_f32;
    let mut total_synth = 0.0_f32;
    let mut failed = 0_usize;

    for case in QA_CASES {
        let m = evaluate_case(
            &engine,
            &normalizer,
            &phonemizer,
            case,
            cfg.out_dir.as_ref(),
        );
        total_dur += m.duration_secs;
        total_synth += m.synth_secs;

        let ttfa_col = m
            .ttfa_secs
            .map_or_else(|| "   -   ".to_owned(), |v| format!("{v:>6.3}s"));
        let status = if m.passed { "PASS" } else { "FAIL" };
        println!(
            "{:<20} {:<10} {:>6.2}s {:>6.3}s {:>6.3}x {:>7} {:>6.3} {:>6.4} {:>6.3}  {}",
            case.label,
            case.voice,
            m.duration_secs,
            m.synth_secs,
            m.rtf,
            ttfa_col,
            m.peak,
            m.rms,
            m.max_delta,
            status
        );
        if !m.passed {
            failed += 1;
            for issue in &m.issues {
                eprintln!("  -> [{}] {issue}", case.slug);
            }
        }
    }

    let agg_rtf = if total_dur > 0.0 {
        total_synth / total_dur
    } else {
        0.0
    };
    println!("{}", "-".repeat(94));
    println!(
        "Total: {}/{} passed | Audio: {:.2}s | Synth: {:.2}s | Aggregate RTF: {:.3}x",
        QA_CASES.len() - failed,
        QA_CASES.len(),
        total_dur,
        total_synth,
        agg_rtf
    );

    if failed > 0 {
        process::exit(1);
    }
}
