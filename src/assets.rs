//! Local discovery for Kokoro model weights and speaker voice archives.
//!
//! [`discover_assets`] checks explicit environment paths, common local project folders,
//! and the Cadenzia cache directory in deterministic precedence order without triggering
//! any network requests (even when the `download` feature is disabled).

use std::path::{Path, PathBuf};

/// Default Kokoro ONNX model filename.
pub const DEFAULT_MODEL_FILENAME: &str = "kokoro-v1.0.int8.onnx";

/// Default Kokoro `.npz` speaker voices archive filename.
pub const DEFAULT_VOICES_FILENAME: &str = "voices-v1.0.bin";

/// Environment variable specifying an explicit filesystem path to the ONNX model file.
pub const ENV_MODEL_PATH: &str = "CADENZIA_MODEL_PATH";

/// Environment variable specifying an explicit filesystem path to the voices archive file.
pub const ENV_VOICES_PATH: &str = "CADENZIA_VOICES_PATH";

/// Environment variable specifying a directory containing both model and voices files.
pub const ENV_MODEL_DIR: &str = "CADENZIA_MODEL_DIR";

/// Environment variable overriding Cadenzia's default cache directory.
pub const ENV_CACHE_DIR: &str = "CADENZIA_CACHE_DIR";

/// Pair of verified-present local paths for the acoustic model and voice bundle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredAssets {
    /// Path to the Kokoro ONNX model file.
    pub model_path: PathBuf,
    /// Path to the Kokoro `.npz` voices bundle file.
    pub voices_path: PathBuf,
}

/// Resolves the default platform cache directory for Cadenzia models using pure `std::env`.
///
/// Honors [`ENV_CACHE_DIR`] when set and non-empty; otherwise resolves:
/// - Windows: `%LOCALAPPDATA%\cadenzia\kokoro-v1.0`
/// - macOS: `$HOME/Library/Caches/cadenzia/kokoro-v1.0`
/// - Linux / Unix: `$XDG_CACHE_HOME/cadenzia/kokoro-v1.0` or `$HOME/.cache/cadenzia/kokoro-v1.0`
#[must_use]
pub fn platform_cache_dir() -> Option<PathBuf> {
    if let Some(override_dir) = non_empty_env_path(ENV_CACHE_DIR) {
        return Some(override_dir);
    }

    #[cfg(target_os = "windows")]
    let base = non_empty_env_path("LOCALAPPDATA");

    #[cfg(target_os = "macos")]
    let base = non_empty_env_path("HOME").map(|h| h.join("Library").join("Caches"));

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let base = non_empty_env_path("XDG_CACHE_HOME")
        .or_else(|| non_empty_env_path("HOME").map(|h| h.join(".cache")));

    base.map(|dir| dir.join("cadenzia").join("kokoro-v1.0"))
}

/// Discovers local Kokoro model and voices files without performing network access.
///
/// Resolution order:
/// 1. Explicit file paths in [`ENV_MODEL_PATH`] and [`ENV_VOICES_PATH`] (when both exist).
/// 2. Directory specified by [`ENV_MODEL_DIR`].
/// 3. `./models/` in the current working directory.
/// 4. [`ENV_CACHE_DIR`] (`<CADENZIA_CACHE_DIR>/kokoro-v1.0` and `<CADENZIA_CACHE_DIR>`).
/// 5. The platform cache directory via [`platform_cache_dir`] (or `dirs` when `download` is enabled).
#[must_use]
pub fn discover_assets() -> Option<DiscoveredAssets> {
    if let (Some(model_path), Some(voices_path)) = (
        non_empty_env_path(ENV_MODEL_PATH),
        non_empty_env_path(ENV_VOICES_PATH),
    ) && model_path.is_file()
        && voices_path.is_file()
    {
        return Some(DiscoveredAssets {
            model_path,
            voices_path,
        });
    }

    let mut candidate_dirs = Vec::new();
    if let Some(dir) = non_empty_env_path(ENV_MODEL_DIR) {
        candidate_dirs.push(dir);
    }
    candidate_dirs.push(PathBuf::from("models"));

    if let Some(cache_dir) = non_empty_env_path(ENV_CACHE_DIR) {
        candidate_dirs.push(cache_dir.join("kokoro-v1.0"));
        candidate_dirs.push(cache_dir);
    }

    if let Some(platform_dir) = platform_cache_dir() {
        candidate_dirs.push(platform_dir);
    }

    #[cfg(feature = "download")]
    if let Ok(cache_dir) = crate::download::default_cache_dir()
        && !candidate_dirs.contains(&cache_dir)
    {
        candidate_dirs.push(cache_dir);
    }

    discover_assets_in(&candidate_dirs)
}

/// Searches `dirs` in order and returns the first directory containing both
/// [`DEFAULT_MODEL_FILENAME`] and [`DEFAULT_VOICES_FILENAME`].
#[must_use]
pub fn discover_assets_in(dirs: &[PathBuf]) -> Option<DiscoveredAssets> {
    dirs.iter().find_map(|dir| pair_in_dir(dir))
}

fn pair_in_dir(dir: &Path) -> Option<DiscoveredAssets> {
    let model_path = dir.join(DEFAULT_MODEL_FILENAME);
    let voices_path = dir.join(DEFAULT_VOICES_FILENAME);
    if model_path.is_file() && voices_path.is_file() {
        Some(DiscoveredAssets {
            model_path,
            voices_path,
        })
    } else {
        None
    }
}

pub(crate) fn non_empty_env_path(var: &str) -> Option<PathBuf> {
    std::env::var_os(var)
        .filter(|val| !val.is_empty())
        .map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn discover_assets_in_picks_first_complete_directory() {
        let root =
            std::env::temp_dir().join(format!("cadenzia_assets_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);

        let incomplete = root.join("incomplete");
        let complete = root.join("complete");
        let secondary = root.join("secondary");
        fs::create_dir_all(&incomplete).unwrap();
        fs::create_dir_all(&complete).unwrap();
        fs::create_dir_all(&secondary).unwrap();

        fs::write(incomplete.join(DEFAULT_MODEL_FILENAME), b"only-model").unwrap();
        fs::write(complete.join(DEFAULT_MODEL_FILENAME), b"m1").unwrap();
        fs::write(complete.join(DEFAULT_VOICES_FILENAME), b"v1").unwrap();
        fs::write(secondary.join(DEFAULT_MODEL_FILENAME), b"m2").unwrap();
        fs::write(secondary.join(DEFAULT_VOICES_FILENAME), b"v2").unwrap();

        let found = discover_assets_in(&[incomplete, complete.clone(), secondary]);
        assert_eq!(
            found,
            Some(DiscoveredAssets {
                model_path: complete.join(DEFAULT_MODEL_FILENAME),
                voices_path: complete.join(DEFAULT_VOICES_FILENAME),
            })
        );

        let none = discover_assets_in(&[root.join("missing")]);
        assert_eq!(none, None);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn platform_cache_dir_resolves_cleanly() {
        if let Some(dir) = platform_cache_dir() {
            assert!(!dir.as_os_str().is_empty());
            if non_empty_env_path(ENV_CACHE_DIR).is_none() {
                assert!(dir.ends_with(Path::new("cadenzia").join("kokoro-v1.0")));
            }
        }
    }
}
