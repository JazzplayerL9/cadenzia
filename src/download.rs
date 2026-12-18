//! Optional verified download & local caching for Apache-2.0 Kokoro v1.0 ONNX assets (`download` feature).
//!
//! Uses [`ureq`] with `rustls-platform-verifier` (MIT / Apache-2.0, trusting the host OS
//! root certificate store and honoring `HTTPS_PROXY` / `HTTP_PROXY` / `NO_PROXY`) and SHA-256
//! verification (`sha2`) to fetch model weights atomically via per-attempt temporary files
//! cleaned up automatically on failure. Model weights are Apache-2.0 licensed by upstream
//! Kokoro authors and stored outside the crate.
//!
//! # Example
//!
//! ```no_run
//! use cadenzia::TtsEngine;
//!
//! # fn init() -> cadenzia::Result<()> {
//! #[cfg(feature = "backend-ort")]
//! let _engine = TtsEngine::builder().auto_download().build()?;
//! # Ok(())
//! # }
//! ```

use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use sha2::{Digest, Sha256};

use crate::assets::{DEFAULT_MODEL_FILENAME, DEFAULT_VOICES_FILENAME, platform_cache_dir};
use crate::error::{CadenziaError, Result};

/// Environment variable specifying a base mirror URL hosting `kokoro-v1.0.int8.onnx` and
/// `voices-v1.0.bin`.
pub const ENV_MIRROR_URL: &str = "CADENZIA_MIRROR_URL";

/// Environment variable overriding the download URL for the Kokoro ONNX model file.
pub const ENV_MODEL_URL: &str = "CADENZIA_MODEL_URL";

/// Environment variable overriding the download URL for the Kokoro voices archive file.
pub const ENV_VOICES_URL: &str = "CADENZIA_VOICES_URL";

static PART_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard(Option<PathBuf>);

impl TempFileGuard {
    fn disarm(&mut self) {
        self.0 = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

/// Manifest entry for a downloadable model artifact.
#[derive(Debug, Clone, Copy)]
pub struct AssetSpec {
    /// Local filename inside the cache directory.
    pub filename: &'static str,
    /// Download URL.
    pub url: &'static str,
    /// Expected lowercase hex SHA-256 checksum.
    pub sha256: &'static str,
    /// Upstream license identifier for the asset.
    pub license: &'static str,
}

/// Kokoro v1.0 int8 quantized ONNX model (~88 MB, Apache-2.0).
pub const KOKORO_INT8_MODEL: AssetSpec = AssetSpec {
    filename: DEFAULT_MODEL_FILENAME,
    url: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
    sha256: "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb",
    license: "Apache-2.0",
};

/// Kokoro v1.0 speaker voice embedding bundle (~27 MB, Apache-2.0).
pub const KOKORO_VOICES_V1: AssetSpec = AssetSpec {
    filename: DEFAULT_VOICES_FILENAME,
    url: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
    sha256: "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
    license: "Apache-2.0",
};

/// Progress event emitted during asset verification or downloading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DownloadProgress {
    /// Filename of the asset currently being checked or downloaded.
    pub asset: &'static str,
    /// Bytes verified on disk (if cached) or downloaded so far.
    pub downloaded_bytes: u64,
    /// Total expected byte size from the server or file metadata, if known.
    pub total_bytes: Option<u64>,
    /// `true` when an existing cached file already matched the expected SHA-256 digest.
    pub cached: bool,
}

const DEFAULT_RETRIES: usize = 2;
const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(30);

/// Configuration for model asset caching, mirrors, offline mode, retries, timeouts,
/// and progress callbacks.
#[derive(Clone)]
pub struct DownloadOptions {
    cache_dir: Option<PathBuf>,
    mirror_url: Option<String>,
    model_url: Option<String>,
    voices_url: Option<String>,
    offline: bool,
    retries: usize,
    timeout: Option<Duration>,
    progress: Option<Arc<dyn Fn(DownloadProgress) + Send + Sync>>,
}

impl Default for DownloadOptions {
    fn default() -> Self {
        Self {
            cache_dir: None,
            mirror_url: None,
            model_url: None,
            voices_url: None,
            offline: false,
            retries: DEFAULT_RETRIES,
            timeout: None,
            progress: None,
        }
    }
}

impl fmt::Debug for DownloadOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DownloadOptions")
            .field("cache_dir", &self.cache_dir)
            .field("mirror_url", &self.mirror_url)
            .field("model_url", &self.model_url)
            .field("voices_url", &self.voices_url)
            .field("offline", &self.offline)
            .field("retries", &self.retries)
            .field("timeout", &self.timeout)
            .field("has_progress_callback", &self.progress.is_some())
            .finish()
    }
}

impl DownloadOptions {
    /// Creates default download options (standard cache dir, online, upstream URLs).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Overrides the target directory used to store and verify model assets.
    #[must_use]
    pub fn cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self
    }

    /// Sets a base mirror URL (e.g. `https://artifacts.corp/cadenzia`) where `<mirror>/<filename>`
    /// is fetched instead of upstream GitHub Releases.
    #[must_use]
    pub fn mirror_url(mut self, url: impl Into<String>) -> Self {
        self.mirror_url = Some(url.into());
        self
    }

    /// Overrides the download URL for the Kokoro ONNX model file.
    #[must_use]
    pub fn model_url(mut self, url: impl Into<String>) -> Self {
        self.model_url = Some(url.into());
        self
    }

    /// Overrides the download URL for the Kokoro voices archive file.
    #[must_use]
    pub fn voices_url(mut self, url: impl Into<String>) -> Self {
        self.voices_url = Some(url.into());
        self
    }

    /// When `true`, verifies cached assets on disk and fails instead of making network requests
    /// if any asset is missing or fails SHA-256 verification.
    #[must_use]
    pub const fn offline(mut self, offline: bool) -> Self {
        self.offline = offline;
        self
    }

    /// Sets the number of automatic retries after a transient HTTP/read failure (default: `2`,
    /// for up to 3 total attempts). SHA-256 checksum mismatches fail immediately without retry.
    #[must_use]
    pub const fn retries(mut self, retries: usize) -> Self {
        self.retries = retries;
        self
    }

    /// Sets an overall global timeout per download request (in addition to a 30s per-read timeout).
    #[must_use]
    pub const fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// Registers a progress callback invoked during cache verification hits and network downloads.
    #[must_use]
    pub fn on_progress<F>(mut self, callback: F) -> Self
    where
        F: Fn(DownloadProgress) + Send + Sync + 'static,
    {
        self.progress = Some(Arc::new(callback));
        self
    }

    fn emit_progress(&self, event: DownloadProgress) {
        if let Some(cb) = &self.progress {
            cb(event);
        }
    }
}

/// Returns the default cache directory for Cadenzia model assets.
///
/// Uses [`platform_cache_dir`] (which honors `CADENZIA_CACHE_DIR`), falling back to `dirs::cache_dir()`.
///
/// # Errors
///
/// Returns [`CadenziaError::Download`] if the platform cache directory cannot be determined.
pub fn default_cache_dir() -> Result<PathBuf> {
    if let Some(dir) = platform_cache_dir() {
        return Ok(dir);
    }
    let base = dirs::cache_dir().ok_or_else(|| {
        CadenziaError::Download("could not determine platform cache directory".into())
    })?;
    Ok(base.join("cadenzia").join("kokoro-v1.0"))
}

/// Builds a [`ureq::Agent`] configured with OS root certificate verification
/// (`rustls-platform-verifier`), environment proxy detection (`HTTPS_PROXY` / `HTTP_PROXY` /
/// `NO_PROXY`), and a 30-second per-read timeout.
#[must_use]
pub fn build_http_agent() -> ureq::Agent {
    build_http_agent_with_timeout(None)
}

fn build_http_agent_with_timeout(timeout: Option<Duration>) -> ureq::Agent {
    let tls = ureq::tls::TlsConfig::builder()
        .root_certs(ureq::tls::RootCerts::PlatformVerifier)
        .build();
    let mut builder = ureq::config::Config::builder()
        .tls_config(tls)
        .proxy(ureq::Proxy::try_from_env())
        .timeout_per_read(Some(DEFAULT_READ_TIMEOUT));
    if let Some(global) = timeout {
        builder = builder.timeout_global(Some(global));
    }
    builder.build().new_agent()
}

/// Ensures both the default Kokoro int8 model and voices bundle are present and verified
/// in [`default_cache_dir`], downloading them if missing.
///
/// # Errors
///
/// Returns an error if downloading, filesystem I/O, or SHA-256 verification fails.
pub fn ensure_default_assets() -> Result<(PathBuf, PathBuf)> {
    ensure_default_assets_with(&DownloadOptions::default())
}

/// Ensures both the default Kokoro int8 model and voices bundle are present and verified
/// using custom [`DownloadOptions`].
///
/// # Errors
///
/// Returns an error if downloading, filesystem I/O, or SHA-256 verification fails (or if
/// `options.offline` is enabled and a verified file is not on disk).
pub fn ensure_default_assets_with(options: &DownloadOptions) -> Result<(PathBuf, PathBuf)> {
    let dir = match &options.cache_dir {
        Some(path) => path.clone(),
        None => default_cache_dir()?,
    };
    let model = ensure_asset_with(
        &dir,
        &KOKORO_INT8_MODEL,
        options.model_url.as_deref(),
        options,
    )?;
    let voices = ensure_asset_with(
        &dir,
        &KOKORO_VOICES_V1,
        options.voices_url.as_deref(),
        options,
    )?;
    Ok((model, voices))
}

/// Ensures a single asset exists inside `dir` and matches its expected SHA-256 digest.
///
/// # Errors
///
/// Returns [`CadenziaError::Download`], [`CadenziaError::ChecksumMismatch`], or
/// [`CadenziaError::Io`] if fetching, verifying, or writing the file fails.
pub fn ensure_asset(dir: &Path, spec: &AssetSpec) -> Result<PathBuf> {
    ensure_asset_with(dir, spec, None, &DownloadOptions::default())
}

/// Ensures a single asset exists inside `dir` and matches its expected SHA-256 digest,
/// applying `url_override` and [`DownloadOptions`].
///
/// # Errors
///
/// Returns [`CadenziaError::Download`], [`CadenziaError::ChecksumMismatch`], or
/// [`CadenziaError::Io`] if fetching, verifying, or writing the file fails (or if
/// `options.offline` is `true` and no verified file is present).
pub fn ensure_asset_with(
    dir: &Path,
    spec: &AssetSpec,
    url_override: Option<&str>,
    options: &DownloadOptions,
) -> Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let dest = dir.join(spec.filename);
    if dest.exists() {
        let actual = sha256_file(&dest)?;
        if actual == spec.sha256 {
            let size = fs::metadata(&dest)?.len();
            options.emit_progress(DownloadProgress {
                asset: spec.filename,
                downloaded_bytes: size,
                total_bytes: Some(size),
                cached: true,
            });
            return Ok(dest);
        }
    }

    if options.offline {
        return Err(CadenziaError::Download(format!(
            "offline mode enabled and verified asset '{}' is missing from {}",
            spec.filename,
            dir.display()
        )));
    }

    let url = resolve_asset_url(spec, url_override, options.mirror_url.as_deref());
    let total_attempts = options.retries.saturating_add(1);
    let mut last_err: Option<CadenziaError> = None;

    for attempt_idx in 0..total_attempts {
        if attempt_idx > 0 {
            let backoff = Duration::from_millis(500 * attempt_idx as u64);
            std::thread::sleep(backoff);
        }

        let attempt = PART_COUNTER.fetch_add(1, Ordering::Relaxed);
        let part_path = dir.join(format!(
            "{}.{}.{attempt}.part",
            spec.filename,
            std::process::id()
        ));
        let mut part_guard = TempFileGuard(Some(part_path.clone()));

        match download_to_part(&url, spec.filename, &part_path, options) {
            Ok(actual) => {
                if actual != spec.sha256 {
                    return Err(CadenziaError::ChecksumMismatch {
                        expected: spec.sha256.to_owned(),
                        actual,
                    });
                }

                // Windows `fs::rename` fails if `dest` already exists; remove any stale/corrupt file first.
                if dest.exists() {
                    let _ = fs::remove_file(&dest);
                }
                if let Err(rename_err) = fs::rename(&part_path, &dest) {
                    if dest.exists() && sha256_file(&dest).is_ok_and(|digest| digest == spec.sha256)
                    {
                        return Ok(dest);
                    }
                    return Err(rename_err.into());
                }
                part_guard.disarm();
                return Ok(dest);
            }
            Err(err @ (CadenziaError::Download(_) | CadenziaError::Io(_))) => {
                last_err = Some(err);
            }
            Err(err) => return Err(err),
        }
    }

    Err(last_err.unwrap_or_else(|| {
        CadenziaError::Download(format!("failed to download {}", spec.filename))
    }))
}

fn resolve_asset_url(
    spec: &AssetSpec,
    url_override: Option<&str>,
    mirror_override: Option<&str>,
) -> String {
    if let Some(explicit) = non_empty_str(url_override) {
        return explicit.to_owned();
    }

    if spec.filename == KOKORO_INT8_MODEL.filename
        && let Some(env_url) = non_empty_env_str(ENV_MODEL_URL)
    {
        return env_url;
    }

    if spec.filename == KOKORO_VOICES_V1.filename
        && let Some(env_url) = non_empty_env_str(ENV_VOICES_URL)
    {
        return env_url;
    }

    if let Some(mirror) = non_empty_str(mirror_override) {
        return join_mirror_url(mirror, spec.filename);
    }

    if let Some(env_mirror) = non_empty_env_str(ENV_MIRROR_URL) {
        return join_mirror_url(&env_mirror, spec.filename);
    }

    spec.url.to_owned()
}

fn join_mirror_url(base: &str, filename: &str) -> String {
    format!("{}/{filename}", base.trim_end_matches('/'))
}

fn non_empty_str(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|s| !s.is_empty())
}

fn non_empty_env_str(var: &str) -> Option<String> {
    std::env::var(var)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn download_to_part(
    url: &str,
    asset_name: &'static str,
    part_path: &Path,
    options: &DownloadOptions,
) -> Result<String> {
    let agent = build_http_agent_with_timeout(options.timeout);
    let response = agent
        .get(url)
        .call()
        .map_err(|e| CadenziaError::Download(format!("GET {url} failed: {e}")))?;

    let total_bytes = response.body().content_length();
    let mut reader = response.into_body().into_reader();
    let mut hasher = Sha256::new();
    let mut out = File::create(part_path)?;
    let mut buf = vec![0_u8; 64 * 1024];
    let mut downloaded_bytes: u64 = 0;

    options.emit_progress(DownloadProgress {
        asset: asset_name,
        downloaded_bytes: 0,
        total_bytes,
        cached: false,
    });

    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| CadenziaError::Download(format!("read error for {url}: {e}")))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n])?;
        downloaded_bytes += n as u64;
        options.emit_progress(DownloadProgress {
            asset: asset_name,
            downloaded_bytes,
            total_bytes,
            cached: false,
        });
    }
    out.flush()?;
    drop(out);

    Ok(format!("{:x}", hasher.finalize()))
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;

    #[test]
    fn sha256_file_and_cached_asset_hit_succeed() {
        let dir = std::env::temp_dir().join(format!("cadenzia_dl_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let payload = b"cadenzia cached asset payload";
        let path = dir.join("sample.bin");
        fs::write(&path, payload).unwrap();

        let digest = sha256_file(&path).unwrap();
        assert_eq!(digest.len(), 64);

        let mut hasher = Sha256::new();
        hasher.update(payload);
        let expected = format!("{:x}", hasher.finalize());
        assert_eq!(digest, expected);

        let expected_static: &'static str = Box::leak(expected.into_boxed_str());
        let spec = AssetSpec {
            filename: "sample.bin",
            url: "http://127.0.0.1:0/should-not-be-fetched",
            sha256: expected_static,
            license: "MIT",
        };
        let events = Arc::new(Mutex::new(Vec::new()));
        let events_cb = Arc::clone(&events);
        let opts = DownloadOptions::new()
            .offline(true)
            .on_progress(move |ev| events_cb.lock().unwrap().push(ev));

        let resolved = ensure_asset_with(&dir, &spec, None, &opts).unwrap();
        assert_eq!(resolved, path);

        let recorded = events.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert!(recorded[0].cached);
        assert_eq!(recorded[0].downloaded_bytes, payload.len() as u64);
        assert_eq!(recorded[0].total_bytes, Some(payload.len() as u64));
        drop(recorded);

        let other = dir.join("other.bin");
        fs::write(&other, b"different payload").unwrap();
        assert_ne!(sha256_file(&other).unwrap(), digest);

        let cache = default_cache_dir().unwrap();
        assert!(!cache.as_os_str().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn offline_mode_fails_cleanly_when_asset_missing() {
        let dir =
            std::env::temp_dir().join(format!("cadenzia_dl_offline_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let opts = DownloadOptions::new().offline(true);
        let err = ensure_asset_with(&dir, &KOKORO_INT8_MODEL, None, &opts).unwrap_err();
        assert!(matches!(err, CadenziaError::Download(_)));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_asset_url_respects_override_and_mirror() {
        assert_eq!(
            resolve_asset_url(
                &KOKORO_INT8_MODEL,
                Some("https://internal.corp/custom.onnx"),
                Some("https://mirror.corp/cadenzia/"),
            ),
            "https://internal.corp/custom.onnx"
        );

        assert_eq!(
            resolve_asset_url(
                &KOKORO_VOICES_V1,
                None,
                Some("https://mirror.corp/cadenzia/"),
            ),
            "https://mirror.corp/cadenzia/voices-v1.0.bin"
        );

        // Verify agent builds cleanly with OS root verifier & env proxy support.
        let _agent = build_http_agent();
        let _agent_timeout = build_http_agent_with_timeout(Some(Duration::from_secs(30)));
    }

    #[test]
    fn download_options_defaults_and_builders() {
        let defaults = DownloadOptions::new();
        assert_eq!(defaults.retries, 2);
        assert_eq!(defaults.timeout, None);

        let custom = DownloadOptions::new()
            .retries(3)
            .timeout(Duration::from_secs(60));
        assert_eq!(custom.retries, 3);
        assert_eq!(custom.timeout, Some(Duration::from_secs(60)));
    }
}
