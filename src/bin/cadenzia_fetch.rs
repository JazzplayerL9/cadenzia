//! Standalone installer CLI for downloading and SHA-256-verifying Cadenzia Kokoro models.
//!
//! Run `cargo install cadenzia --features cli` and invoke `cadenzia-fetch` during CI,
//! container builds, or workstation setup instead of writing a custom `xtask`.

use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Mutex;

use cadenzia::download::{
    DownloadOptions, DownloadProgress, default_cache_dir, ensure_default_assets_with,
};

#[derive(Default)]
struct CliConfig {
    dir: Option<PathBuf>,
    mirror: Option<String>,
    model_url: Option<String>,
    voices_url: Option<String>,
    offline: bool,
    print_dir: bool,
    show_help: bool,
}

#[derive(Default)]
struct ProgressTracker {
    asset: Option<&'static str>,
    pct: u64,
    bytes: u64,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            let _ = writeln!(io::stderr(), "error: {msg}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let cfg = parse_args(std::env::args().skip(1))?;
    if cfg.show_help {
        print_help();
        return Ok(());
    }

    if cfg.print_dir {
        let dir = match cfg.dir {
            Some(path) => path,
            None => default_cache_dir().map_err(|e| e.to_string())?,
        };
        let _ = writeln!(io::stdout(), "{}", dir.display());
        return Ok(());
    }

    let mut options = DownloadOptions::new().offline(cfg.offline);
    if let Some(dir) = cfg.dir {
        options = options.cache_dir(dir);
    }
    if let Some(mirror) = cfg.mirror {
        options = options.mirror_url(mirror);
    }
    if let Some(model_url) = cfg.model_url {
        options = options.model_url(model_url);
    }
    if let Some(voices_url) = cfg.voices_url {
        options = options.voices_url(voices_url);
    }

    let tracker = Mutex::new(ProgressTracker::default());
    options = options.on_progress(move |ev| report_progress(&tracker, ev));

    let (model_path, voices_path) =
        ensure_default_assets_with(&options).map_err(|e| e.to_string())?;

    let mut out = io::stdout().lock();
    let _ = writeln!(out, "model={}", model_path.display());
    let _ = writeln!(out, "voices={}", voices_path.display());
    Ok(())
}

fn parse_args<I>(mut args: I) -> Result<CliConfig, String>
where
    I: Iterator<Item = String>,
{
    let mut cfg = CliConfig::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => cfg.show_help = true,
            "--print-dir" => cfg.print_dir = true,
            "--offline" | "--verify-only" => cfg.offline = true,
            "--dir" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--dir requires a path argument".to_owned())?;
                cfg.dir = Some(PathBuf::from(val));
            }
            "--mirror" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--mirror requires a URL argument".to_owned())?;
                cfg.mirror = Some(val);
            }
            "--model-url" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--model-url requires a URL argument".to_owned())?;
                cfg.model_url = Some(val);
            }
            "--voices-url" => {
                let val = args
                    .next()
                    .ok_or_else(|| "--voices-url requires a URL argument".to_owned())?;
                cfg.voices_url = Some(val);
            }
            other => return Err(format!("unknown argument '{other}' (try --help)")),
        }
    }
    Ok(cfg)
}

fn report_progress(tracker: &Mutex<ProgressTracker>, ev: DownloadProgress) {
    const TWO_MIB: u64 = 2 * 1024 * 1024;

    if ev.cached {
        let mb = ev.downloaded_bytes as f64 / (1024.0 * 1024.0);
        let _ = writeln!(
            io::stderr(),
            "[cached]   {} ({mb:.1} MiB, SHA-256 verified)",
            ev.asset
        );
        return;
    }

    let Ok(mut state) = tracker.lock() else {
        return;
    };

    if state.asset != Some(ev.asset) {
        state.asset = Some(ev.asset);
        state.pct = 0;
        state.bytes = 0;
    }

    let done = ev
        .total_bytes
        .is_some_and(|total| ev.downloaded_bytes >= total);
    let should_print = if let Some(total) = ev.total_bytes {
        let pct = ev.downloaded_bytes.saturating_mul(100) / total.max(1);
        let advanced = pct >= state.pct.saturating_add(5) || ev.downloaded_bytes == 0;
        if advanced || done {
            state.pct = pct;
            state.bytes = ev.downloaded_bytes;
            true
        } else {
            false
        }
    } else if ev.downloaded_bytes == 0 || ev.downloaded_bytes >= state.bytes.saturating_add(TWO_MIB)
    {
        state.bytes = ev.downloaded_bytes;
        true
    } else {
        false
    };

    drop(state);

    if should_print {
        let dl_mb = ev.downloaded_bytes as f64 / (1024.0 * 1024.0);
        match ev.total_bytes {
            Some(total) => {
                let total_mb = total as f64 / (1024.0 * 1024.0);
                let pct = ev.downloaded_bytes.saturating_mul(100) / total.max(1);
                let _ = writeln!(
                    io::stderr(),
                    "[download] {} {pct:>3}% ({dl_mb:.1} / {total_mb:.1} MiB)",
                    ev.asset
                );
            }
            None => {
                let _ = writeln!(io::stderr(), "[download] {} ({dl_mb:.1} MiB)", ev.asset);
            }
        }
    }
}

fn print_help() {
    let help = "\
cadenzia-fetch — download and SHA-256-verify Kokoro v1.0 assets for Cadenzia

USAGE:
    cadenzia-fetch [OPTIONS]

OPTIONS:
    --dir <PATH>          Target directory (defaults to CADENZIA_CACHE_DIR or OS cache dir)
    --mirror <URL>        Base mirror URL hosting kokoro-v1.0.int8.onnx and voices-v1.0.bin
    --model-url <URL>     Explicit download URL for kokoro-v1.0.int8.onnx
    --voices-url <URL>    Explicit download URL for voices-v1.0.bin
    --verify-only         Check & SHA-256-verify local files only; fail without network access
    --offline             Alias for --verify-only
    --print-dir           Print the resolved target cache directory and exit
    -h, --help            Show this help message
";
    let _ = io::stdout().write_all(help.as_bytes());
}
