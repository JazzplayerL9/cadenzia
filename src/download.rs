//! Optional verified download & local caching for Apache-2.0 Kokoro v1.0 ONNX assets (`download` feature).
//!
//! Uses [`ureq`] and SHA-256 verification (`sha2`) to fetch model weights atomically via
//! per-attempt temporary files cleaned up automatically on failure, into [`default_cache_dir`].
//! Model weights are Apache-2.0 licensed by upstream Kokoro authors and stored outside the crate.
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

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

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

use crate::error::{CadenziaError, Result};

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
    filename: "kokoro-v1.0.int8.onnx",
    url: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.int8.onnx",
    sha256: "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb",
    license: "Apache-2.0",
};

/// Kokoro v1.0 speaker voice embedding bundle (~27 MB, Apache-2.0).
pub const KOKORO_VOICES_V1: AssetSpec = AssetSpec {
    filename: "voices-v1.0.bin",
    url: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
    sha256: "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
    license: "Apache-2.0",
};

/// Returns the default cache directory for Cadenzia model assets.
///
/// # Errors
///
/// Returns [`CadenziaError::Download`] if the platform cache directory cannot be determined.
pub fn default_cache_dir() -> Result<PathBuf> {
    let base = dirs::cache_dir().ok_or_else(|| {
        CadenziaError::Download("could not determine platform cache directory".into())
    })?;
    Ok(base.join("cadenzia").join("kokoro-v1.0"))
}

/// Ensures both the default Kokoro int8 model and voices bundle are present and verified
/// in [`default_cache_dir`], downloading them if missing.
///
/// # Errors
///
/// Returns an error if downloading, filesystem I/O, or SHA-256 verification fails.
pub fn ensure_default_assets() -> Result<(PathBuf, PathBuf)> {
    let dir = default_cache_dir()?;
    let model = ensure_asset(&dir, &KOKORO_INT8_MODEL)?;
    let voices = ensure_asset(&dir, &KOKORO_VOICES_V1)?;
    Ok((model, voices))
}

/// Ensures a single asset exists inside `dir` and matches its expected SHA-256 digest.
///
/// # Errors
///
/// Returns [`CadenziaError::Download`], [`CadenziaError::ChecksumMismatch`], or
/// [`CadenziaError::Io`] if fetching, verifying, or writing the file fails.
pub fn ensure_asset(dir: &Path, spec: &AssetSpec) -> Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let dest = dir.join(spec.filename);
    if dest.exists() {
        let actual = sha256_file(&dest)?;
        if actual == spec.sha256 {
            return Ok(dest);
        }
    }

    let attempt = PART_COUNTER.fetch_add(1, Ordering::Relaxed);
    let part_path = dir.join(format!(
        "{}.{}.{attempt}.part",
        spec.filename,
        std::process::id()
    ));
    let mut part_guard = TempFileGuard(Some(part_path.clone()));

    let response = ureq::get(spec.url)
        .call()
        .map_err(|e| CadenziaError::Download(format!("GET {} failed: {e}", spec.url)))?;

    let mut reader = response.into_body().into_reader();
    let mut hasher = Sha256::new();
    let mut out = File::create(&part_path)?;
    let mut buf = vec![0_u8; 64 * 1024];

    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| CadenziaError::Download(format!("read error for {}: {e}", spec.url)))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n])?;
    }
    out.flush()?;
    drop(out);

    let actual = format!("{:x}", hasher.finalize());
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
        if dest.exists() && sha256_file(&dest).is_ok_and(|digest| digest == spec.sha256) {
            return Ok(dest);
        }
        return Err(rename_err.into());
    }
    part_guard.disarm();
    Ok(dest)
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

        // Leak-free static strings for AssetSpec using Box::leak? No — sha256 literal for b"cadenzia cached asset payload"!
        // Verify exact known digest matches `sha256_file` and `ensure_asset` skips HTTP on cache hit.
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
        let resolved = ensure_asset(&dir, &spec).unwrap();
        assert_eq!(resolved, path);

        let other = dir.join("other.bin");
        fs::write(&other, b"different payload").unwrap();
        assert_ne!(sha256_file(&other).unwrap(), digest);

        let cache = default_cache_dir().unwrap();
        assert!(cache.ends_with(Path::new("cadenzia").join("kokoro-v1.0")));

        let _ = fs::remove_dir_all(&dir);
    }
}
