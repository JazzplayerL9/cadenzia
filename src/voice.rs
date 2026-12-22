//! Speaker style embeddings, `.npz` voice bundle loading, presets, and voice blending.
//!
//! Each voice stores either `[N, 1, 256]` length-indexed style vectors (standard Kokoro v1.0
//! `.npz` bundles) or a single `[256]` vector reused for any sequence length. Start with curated
//! presets like [`VoiceParams::warm_narrator`], or blend multiple voices with [`VoiceParams::blend`]:
//! when blend weights sum to `<= 1.0`, the primary voice receives `1.0 - sum`; when `> 1.0`,
//! weights `[1.0, w1, ...]` are normalized automatically.
//!
//! # Example
//!
//! ```
//! use cadenzia::{STYLE_DIM, VoiceData, VoiceParams, VoiceStore};
//!
//! let mut store = VoiceStore::new();
//! store.insert("a", VoiceData::new(vec![[1.0_f32; STYLE_DIM]])?);
//! store.insert("b", VoiceData::new(vec![[3.0_f32; STYLE_DIM]])?);
//!
//! let style = store.resolve_style(&VoiceParams::new("a").blend("b", 0.25), 10)?;
//! assert!((style[0] - 1.5).abs() < 1e-6);
//! # Ok::<(), cadenzia::CadenziaError>(())
//! ```

use std::collections::HashMap;
use std::fs::File;
use std::io::{Cursor, Read};
use std::path::Path;

use zip::ZipArchive;

use crate::error::{CadenziaError, Result};
use crate::g2p::Dialect;

/// Dimensionality of a single Kokoro speaker style vector.
pub const STYLE_DIM: usize = 256;

/// Upper bound for a single decompressed `.npy` voice entry inside a `.npz` bundle (128 MiB).
const MAX_VOICE_ENTRY_BYTES: u64 = 128 * 1024 * 1024;

/// Style embedding table for a single speaker voice.
///
/// Kokoro voices store up to 510 style vectors (one per unpadded phoneme token length),
/// while single-vector custom voices store 1 vector that is reused for any length.
#[derive(Debug, Clone)]
pub struct VoiceData {
    vectors: Vec<[f32; STYLE_DIM]>,
}

impl VoiceData {
    /// Creates a `VoiceData` from one or more 256-dimensional style vectors.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::VoiceFormat`] if `vectors` is empty.
    pub fn new(vectors: Vec<[f32; STYLE_DIM]>) -> Result<Self> {
        if vectors.is_empty() {
            return Err(CadenziaError::VoiceFormat(
                "voice must contain at least one 256-d style vector".into(),
            ));
        }
        Ok(Self { vectors })
    }

    /// Number of token-length slots stored in this voice.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.vectors.len()
    }

    /// Returns `true` if no vectors are present (always `false` for valid `VoiceData`).
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.vectors.is_empty()
    }

    /// Returns the style vector matching an unpadded phoneme token count.
    #[must_use]
    pub fn vector_for_token_len(&self, token_len: usize) -> &[f32; STYLE_DIM] {
        let idx = token_len.min(self.vectors.len() - 1);
        &self.vectors[idx]
    }
}

/// Container for named speaker voice embeddings.
#[derive(Debug, Clone, Default)]
pub struct VoiceStore {
    voices: HashMap<String, VoiceData>,
}

impl VoiceStore {
    /// Creates an empty voice store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Loads voices from a `NumPy` `.npz` archive (such as Kokoro's `voices-v1.0.bin`).
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Io`] or [`CadenziaError::VoiceFormat`] if the file cannot be
    /// opened or parsed.
    pub fn from_npz_file(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        Self::from_npz_reader(file)
    }

    /// Loads voices from an in-memory `.npz` archive slice.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::VoiceFormat`] if the archive is malformed or contains no voices.
    pub fn from_npz_bytes(bytes: &[u8]) -> Result<Self> {
        Self::from_npz_reader(Cursor::new(bytes))
    }

    /// Loads voices from any seekable reader over a `.npz` archive.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Io`] or [`CadenziaError::VoiceFormat`] if reading or parsing fails.
    pub fn from_npz_reader<R: Read + std::io::Seek>(reader: R) -> Result<Self> {
        let mut archive = ZipArchive::new(reader)
            .map_err(|e| CadenziaError::VoiceFormat(format!("invalid .npz archive: {e}")))?;

        let mut store = Self::new();
        for i in 0..archive.len() {
            let entry = archive
                .by_index(i)
                .map_err(|e| CadenziaError::VoiceFormat(format!("zip entry error: {e}")))?;
            let raw_name = entry
                .name()
                .map_err(|e| CadenziaError::VoiceFormat(format!("invalid zip entry name: {e}")))?
                .into_owned();
            let Some(stem) = raw_name.strip_suffix(".npy") else {
                continue;
            };
            // Strip any directory prefix if present inside the archive.
            let name = stem.rsplit('/').next().unwrap_or(stem).to_owned();

            let prealloc =
                usize::try_from(entry.size().min(16 * 1024 * 1024)).unwrap_or(16 * 1024 * 1024);
            let mut buf = Vec::with_capacity(prealloc);
            entry
                .take(MAX_VOICE_ENTRY_BYTES + 1)
                .read_to_end(&mut buf)?;
            if buf.len() as u64 > MAX_VOICE_ENTRY_BYTES {
                return Err(CadenziaError::VoiceFormat(format!(
                    "voice entry '{name}' exceeds maximum size of {MAX_VOICE_ENTRY_BYTES} bytes"
                )));
            }

            let voice = parse_npy_voice(&buf, &name)?;
            store.voices.insert(name, voice);
        }

        if store.voices.is_empty() {
            return Err(CadenziaError::VoiceFormat(
                "no .npy voice entries found in archive".into(),
            ));
        }
        Ok(store)
    }

    /// Loads a single raw little-endian `f32` voice embedding file (256 floats or `N * 256` floats).
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Io`] or [`CadenziaError::VoiceFormat`] if the file cannot be
    /// read or its byte length is invalid.
    pub fn insert_raw_f32_file(
        &mut self,
        name: impl Into<String>,
        path: impl AsRef<Path>,
    ) -> Result<()> {
        let bytes = std::fs::read(path)?;
        if bytes.len() % (STYLE_DIM * 4) != 0 || bytes.is_empty() {
            return Err(CadenziaError::VoiceFormat(format!(
                "raw voice file size {} is not a non-zero multiple of {} bytes",
                bytes.len(),
                STYLE_DIM * 4
            )));
        }
        let vectors = bytes_to_style_vectors(&bytes);
        self.voices.insert(name.into(), VoiceData::new(vectors)?);
        Ok(())
    }

    /// Inserts or replaces a voice directly.
    pub fn insert(&mut self, name: impl Into<String>, data: VoiceData) {
        self.voices.insert(name.into(), data);
    }

    /// Returns sorted voice identifiers available in this store.
    #[must_use]
    pub fn voice_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.voices.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    /// Returns `true` if `name` exists in the store.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.voices.contains_key(name)
    }

    /// Resolves and blends the 256-d style vector for the given parameters and token length.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::InvalidParameter`] or [`CadenziaError::VoiceNotFound`] if
    /// parameters are invalid or any referenced speaker ID is missing.
    pub fn resolve_style(
        &self,
        params: &VoiceParams,
        token_len: usize,
    ) -> Result<[f32; STYLE_DIM]> {
        params.validate()?;

        let primary = self
            .voices
            .get(&params.voice)
            .ok_or_else(|| CadenziaError::VoiceNotFound(params.voice.clone()))?;

        if params.blends.is_empty() {
            return Ok(*primary.vector_for_token_len(token_len));
        }

        let blend_sum: f32 = params.blends.iter().map(|(_, w)| *w).sum();
        let (primary_weight, norm_denom) = if blend_sum <= 1.0 {
            (1.0 - blend_sum, 1.0)
        } else {
            (1.0, 1.0 + blend_sum)
        };

        let mut out = [0.0_f32; STYLE_DIM];
        let p_vec = primary.vector_for_token_len(token_len);
        let p_w = primary_weight / norm_denom;
        for (dst, &src) in out.iter_mut().zip(p_vec.iter()) {
            *dst = src.mul_add(p_w, *dst);
        }

        for (name, weight) in &params.blends {
            let v = self
                .voices
                .get(name)
                .ok_or_else(|| CadenziaError::VoiceNotFound(name.clone()))?;
            let vec = v.vector_for_token_len(token_len);
            let w = *weight / norm_denom;
            for (dst, &src) in out.iter_mut().zip(vec.iter()) {
                *dst = src.mul_add(w, *dst);
            }
        }

        Ok(out)
    }
}

/// Tunable voice and synthesis parameters for [`TtsEngine`](crate::TtsEngine).
#[derive(Debug, Clone)]
pub struct VoiceParams {
    /// Primary speaker voice identifier (e.g. `"af_heart"`).
    pub voice: String,
    /// Optional secondary voices and blend weights.
    pub blends: Vec<(String, f32)>,
    /// Speaking rate multiplier (`1.0` is natural speed; valid `0.25..=3.0`).
    pub speed: f32,
    /// Multiplier for clause, sentence, and paragraph pause durations (`1.0` default).
    pub pause_scale: f32,
    /// Crossfade overlap between consecutive synthesized chunks in milliseconds.
    pub crossfade_ms: f32,
    /// Whether to trim leading/trailing dead-air on each synthesized chunk.
    pub trim_silence: bool,
    /// Optional target RMS loudness in dBFS (e.g. `Some(-18.0)`).
    pub target_rms_db: Option<f32>,
    /// Optional explicit dialect override. When `None`, inferred from `voice` prefix.
    pub dialect: Option<Dialect>,
}

impl VoiceParams {
    /// Creates default parameters for the specified primary voice.
    #[must_use]
    pub fn new(voice: impl Into<String>) -> Self {
        Self {
            voice: voice.into(),
            blends: Vec::new(),
            speed: 1.0,
            pause_scale: 1.0,
            crossfade_ms: 10.0,
            trim_silence: true,
            target_rms_db: Some(-18.0),
            dialect: None,
        }
    }

    /// Preset: warm, natural-paced US narrator (`af_heart` + `af_bella` blend).
    #[must_use]
    pub fn warm_narrator() -> Self {
        Self::new("af_heart")
            .blend("af_bella", 0.30)
            .speed(0.98)
            .pause_scale(1.05)
    }

    /// Preset: bright, articulate US assistant (`af_sky` + `af_nova` blend).
    #[must_use]
    pub fn crisp_assistant() -> Self {
        Self::new("af_sky")
            .blend("af_nova", 0.25)
            .speed(1.03)
            .pause_scale(0.95)
    }

    /// Preset: relaxed conversational US voice (`af_heart` + `af_sarah` blend).
    #[must_use]
    pub fn conversational() -> Self {
        Self::new("af_heart")
            .blend("af_sarah", 0.25)
            .speed(1.02)
            .pause_scale(1.0)
    }

    /// Preset: calm British English narrator (`bm_george` + `bm_daniel` blend).
    #[must_use]
    pub fn british_narrator() -> Self {
        Self::new("bm_george")
            .blend("bm_daniel", 0.25)
            .speed(0.98)
            .pause_scale(1.08)
    }

    /// Blends an additional speaker voice into the primary voice.
    ///
    /// When the sum of blend weights is `<= 1.0`, the primary voice receives
    /// `1.0 - sum`; otherwise weights `[1.0, w1, ...]` are normalized automatically.
    #[must_use]
    pub fn blend(mut self, voice: impl Into<String>, weight: f32) -> Self {
        self.blends.push((voice.into(), weight));
        self
    }

    /// Sets the speaking rate multiplier (valid range `0.25..=3.0`).
    #[must_use]
    pub const fn speed(mut self, speed: f32) -> Self {
        self.speed = speed;
        self
    }

    /// Scales inter-chunk pauses (`0.0` removes inserted pauses; `1.0` is natural).
    #[must_use]
    pub const fn pause_scale(mut self, scale: f32) -> Self {
        self.pause_scale = scale;
        self
    }

    /// Sets chunk crossfade overlap in milliseconds (`0.0..=100.0`).
    #[must_use]
    pub const fn crossfade_ms(mut self, ms: f32) -> Self {
        self.crossfade_ms = ms;
        self
    }

    /// Enables or disables per-chunk leading/trailing silence trimming.
    #[must_use]
    pub const fn trim_silence(mut self, enabled: bool) -> Self {
        self.trim_silence = enabled;
        self
    }

    /// Sets target RMS loudness in dBFS (`None` disables normalization).
    #[must_use]
    pub const fn target_rms_db(mut self, db: Option<f32>) -> Self {
        self.target_rms_db = db;
        self
    }

    /// Explicitly overrides the English dialect instead of inferring from voice name.
    #[must_use]
    pub const fn dialect(mut self, dialect: Dialect) -> Self {
        self.dialect = Some(dialect);
        self
    }

    /// Returns the effective dialect for this configuration.
    #[must_use]
    pub fn effective_dialect(&self) -> Dialect {
        self.dialect
            .unwrap_or_else(|| Dialect::from_voice_id(&self.voice))
    }

    /// Validates parameter ranges before inference.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::InvalidParameter`] if any field is out of range or non-finite.
    pub fn validate(&self) -> Result<()> {
        if self.voice.trim().is_empty() {
            return Err(CadenziaError::InvalidParameter(
                "voice name cannot be empty".into(),
            ));
        }
        if !self.speed.is_finite() || !(0.25..=3.0).contains(&self.speed) {
            return Err(CadenziaError::InvalidParameter(format!(
                "speed {} must be finite and within 0.25..=3.0",
                self.speed
            )));
        }
        if !self.pause_scale.is_finite() || !(0.0..=5.0).contains(&self.pause_scale) {
            return Err(CadenziaError::InvalidParameter(format!(
                "pause_scale {} must be finite and within 0.0..=5.0",
                self.pause_scale
            )));
        }
        if !self.crossfade_ms.is_finite() || !(0.0..=100.0).contains(&self.crossfade_ms) {
            return Err(CadenziaError::InvalidParameter(format!(
                "crossfade_ms {} must be finite and within 0.0..=100.0",
                self.crossfade_ms
            )));
        }
        if let Some(db) = self.target_rms_db
            && (!db.is_finite() || !(-60.0..=-1.0).contains(&db))
        {
            return Err(CadenziaError::InvalidParameter(format!(
                "target_rms_db {db} must be finite and within -60.0..=-1.0"
            )));
        }
        for (name, w) in &self.blends {
            if name.trim().is_empty() {
                return Err(CadenziaError::InvalidParameter(
                    "blended voice name cannot be empty".into(),
                ));
            }
            if !w.is_finite() || !(0.0..=1.0).contains(w) {
                return Err(CadenziaError::InvalidParameter(format!(
                    "blend weight {w} for '{name}' must be finite and within 0.0..=1.0"
                )));
            }
        }
        Ok(())
    }
}

impl Default for VoiceParams {
    fn default() -> Self {
        Self::new("af_heart")
    }
}

fn parse_npy_voice(bytes: &[u8], name: &str) -> Result<VoiceData> {
    const MAGIC: &[u8; 6] = b"\x93NUMPY";
    if bytes.len() < 10 || &bytes[..6] != MAGIC {
        return Err(CadenziaError::VoiceFormat(format!(
            "voice '{name}' is not a valid .npy payload"
        )));
    }

    let major = bytes[6];
    let (header_len, header_start): (usize, usize) = match major {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(CadenziaError::VoiceFormat(format!(
                    "truncated .npy v{major} header for '{name}'"
                )));
            }
            (
                u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
                12,
            )
        }
        other => {
            return Err(CadenziaError::VoiceFormat(format!(
                "unsupported .npy version {other} for '{name}'"
            )));
        }
    };

    let data_start = header_start.checked_add(header_len).ok_or_else(|| {
        CadenziaError::VoiceFormat(format!("overflowing .npy header length for '{name}'"))
    })?;
    if bytes.len() < data_start {
        return Err(CadenziaError::VoiceFormat(format!(
            "truncated .npy header data for '{name}'"
        )));
    }

    let header = std::str::from_utf8(&bytes[header_start..data_start]).map_err(|e| {
        CadenziaError::VoiceFormat(format!("invalid UTF-8 in .npy header for '{name}': {e}"))
    })?;

    if !header.contains("'<f4'")
        && !header.contains("\"<f4\"")
        && !header.contains("'=f4'")
        && !header.contains("\"=f4\"")
    {
        return Err(CadenziaError::VoiceFormat(format!(
            "voice '{name}' has unsupported dtype (expected float32 '<f4'): {header}"
        )));
    }
    if header.contains("'fortran_order': True") || header.contains("\"fortran_order\": True") {
        return Err(CadenziaError::VoiceFormat(format!(
            "voice '{name}' uses unsupported Fortran memory order"
        )));
    }

    let shape = parse_npy_shape(header, name)?;
    let rows = match shape.as_slice() {
        [STYLE_DIM] => 1,
        [n, STYLE_DIM] | [n, 1, STYLE_DIM] => *n,
        _ => {
            return Err(CadenziaError::VoiceFormat(format!(
                "voice '{name}' has unexpected shape {shape:?}"
            )));
        }
    };

    let expected_bytes = rows.checked_mul(STYLE_DIM * 4).ok_or_else(|| {
        CadenziaError::VoiceFormat(format!("overflowing .npy payload size for '{name}'"))
    })?;
    let payload = &bytes[data_start..];
    if payload.len() < expected_bytes {
        return Err(CadenziaError::VoiceFormat(format!(
            "voice '{name}' payload truncated: expected {expected_bytes} bytes, got {}",
            payload.len()
        )));
    }

    let vectors = bytes_to_style_vectors(&payload[..expected_bytes]);
    VoiceData::new(vectors)
}

fn parse_npy_shape(header: &str, name: &str) -> Result<Vec<usize>> {
    let shape_pos = header
        .find("'shape'")
        .or_else(|| header.find("\"shape\""))
        .ok_or_else(|| {
            CadenziaError::VoiceFormat(format!("missing 'shape' in .npy header for '{name}'"))
        })?;
    let after_shape = &header[shape_pos..];
    let open = after_shape
        .find('(')
        .ok_or_else(|| CadenziaError::VoiceFormat(format!("malformed shape tuple for '{name}'")))?;
    let close = after_shape[open..]
        .find(')')
        .ok_or_else(|| CadenziaError::VoiceFormat(format!("unclosed shape tuple for '{name}'")))?;

    let inner = &after_shape[open + 1..open + close];
    let dims: Result<Vec<usize>> = inner
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>().map_err(|e| {
                CadenziaError::VoiceFormat(format!("invalid dimension '{s}' for '{name}': {e}"))
            })
        })
        .collect();
    dims
}

fn bytes_to_style_vectors(bytes: &[u8]) -> Vec<[f32; STYLE_DIM]> {
    let (chunks, _) = bytes.as_chunks::<{ STYLE_DIM * 4 }>();
    let mut vectors = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let (raw_floats, _) = chunk.as_chunks::<4>();
        let mut vec = [0.0_f32; STYLE_DIM];
        for (dst, raw) in vec.iter_mut().zip(raw_floats.iter()) {
            *dst = f32::from_le_bytes(*raw);
        }
        vectors.push(vec);
    }
    vectors
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use zip::write::SimpleFileOptions;

    use super::*;

    fn make_npy(shape: &[usize], values: &[f32]) -> Vec<u8> {
        let shape_str = if shape.len() == 1 {
            format!("({},)", shape[0])
        } else {
            let parts: Vec<String> = shape.iter().map(ToString::to_string).collect();
            format!("({})", parts.join(", "))
        };
        let mut header =
            format!("{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_str}, }}");
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');

        let mut out = Vec::new();
        out.extend_from_slice(b"\x93NUMPY");
        out.push(1);
        out.push(0);
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        for v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn parses_npz_and_blends_voices() {
        let mut buf = Cursor::new(Vec::new());
        {
            let mut zip = zip::ZipWriter::new(&mut buf);
            let opts = SimpleFileOptions::default();

            let v1 = vec![1.0_f32; 4 * STYLE_DIM];
            zip.start_file("af_heart.npy", opts).unwrap();
            zip.write_all(&make_npy(&[4, 1, STYLE_DIM], &v1)).unwrap();

            let v2 = vec![3.0_f32; 4 * STYLE_DIM];
            zip.start_file("af_bella.npy", opts).unwrap();
            zip.write_all(&make_npy(&[4, 1, STYLE_DIM], &v2)).unwrap();

            zip.finish().unwrap();
        }

        let store = VoiceStore::from_npz_bytes(buf.get_ref()).unwrap();
        assert_eq!(store.voice_names(), vec!["af_bella", "af_heart"]);

        let params = VoiceParams::new("af_heart").blend("af_bella", 0.25);
        let blended = store.resolve_style(&params, 2).unwrap();
        // 0.75 * 1.0 + 0.25 * 3.0 = 1.5
        assert!((blended[0] - 1.5).abs() < 1e-6);
        assert!((blended[255] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn rejects_invalid_params() {
        let p = VoiceParams::new("af_heart").speed(5.0);
        assert!(p.validate().is_err());

        let p2 = VoiceParams::new("af_heart").blend("af_bella", 1.5);
        assert!(p2.validate().is_err());

        assert!(VoiceParams::new("  ").validate().is_err());
        assert!(
            VoiceParams::new("af_heart")
                .blend("  ", 0.2)
                .validate()
                .is_err()
        );
        assert!(
            VoiceParams::new("af_heart")
                .pause_scale(-0.1)
                .validate()
                .is_err()
        );
        assert!(
            VoiceParams::new("af_heart")
                .pause_scale(5.5)
                .validate()
                .is_err()
        );
        assert!(
            VoiceParams::new("af_heart")
                .crossfade_ms(-1.0)
                .validate()
                .is_err()
        );
        assert!(
            VoiceParams::new("af_heart")
                .crossfade_ms(120.0)
                .validate()
                .is_err()
        );
        assert!(
            VoiceParams::new("af_heart")
                .target_rms_db(Some(0.0))
                .validate()
                .is_err()
        );
        assert!(
            VoiceParams::new("af_heart")
                .target_rms_db(Some(-80.0))
                .validate()
                .is_err()
        );
    }

    #[cfg_attr(miri, ignore)]
    #[test]
    fn voice_store_raw_f32_file_round_trip() {
        let dir = std::env::temp_dir().join(format!("cadenzia_voice_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let raw_path = dir.join("custom.bin");
        let floats = vec![2.0_f32; 2 * STYLE_DIM];
        let mut raw_bytes = Vec::with_capacity(floats.len() * 4);
        for v in floats {
            raw_bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&raw_path, &raw_bytes).unwrap();

        let bad_path = dir.join("bad.bin");
        std::fs::write(&bad_path, [1_u8, 2, 3]).unwrap();
        let empty_path = dir.join("empty.bin");
        std::fs::write(&empty_path, []).unwrap();

        let mut store = VoiceStore::new();
        assert!(store.insert_raw_f32_file("bad", &bad_path).is_err());
        assert!(store.insert_raw_f32_file("empty", &empty_path).is_err());
        store.insert_raw_f32_file("custom", &raw_path).unwrap();
        assert!(store.contains("custom"));
        assert!(!store.contains("missing"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn voice_store_blend_normalization_and_presets() {
        let mut store = VoiceStore::new();
        store.insert(
            "custom",
            VoiceData::new(vec![[2.0_f32; STYLE_DIM]; 2]).unwrap(),
        );
        assert!(store.contains("custom"));
        assert!(!store.contains("missing"));

        let d1 = VoiceData::new(vec![[1.0_f32; STYLE_DIM]; 2]).unwrap();
        assert_eq!(d1.len(), 2);
        assert!(!d1.is_empty());
        assert_eq!(d1.vector_for_token_len(99)[0], 1.0);
        assert!(VoiceData::new(Vec::new()).is_err());
        store.insert("primary", d1);

        // blend_sum = 0.8 + 0.8 = 1.6 (> 1.0): normalized by 1 / (1 + 1.6) = 1 / 2.6
        store.insert(
            "sec",
            VoiceData::new(vec![[4.0_f32; STYLE_DIM]; 1]).unwrap(),
        );
        let params = VoiceParams::new("primary")
            .blend("custom", 0.8)
            .blend("sec", 0.8);
        let blended = store.resolve_style(&params, 0).unwrap();
        let expected = 0.8_f32.mul_add(4.0, 0.8_f32.mul_add(2.0, 1.0)) / 2.6;
        assert!((blended[0] - expected).abs() < 1e-5);

        let warm = VoiceParams::warm_narrator();
        assert_eq!(warm.voice, "af_heart");
        assert_eq!(warm.effective_dialect(), Dialect::EnUs);
        assert_eq!(VoiceParams::crisp_assistant().voice, "af_sky");
        assert_eq!(VoiceParams::conversational().voice, "af_heart");
        let brit = VoiceParams::british_narrator();
        assert_eq!(brit.voice, "bm_george");
        assert_eq!(brit.effective_dialect(), Dialect::EnGb);
        assert_eq!(
            warm.dialect(Dialect::EnGb).effective_dialect(),
            Dialect::EnGb
        );
    }

    #[test]
    fn parse_npy_rejects_malformed_headers_and_overflows() {
        assert!(parse_npy_voice(b"BAD!", "x").is_err());
        assert!(VoiceStore::from_npz_bytes(b"not a zip").is_err());

        // Single 1D [STYLE_DIM] voice parses with len 1.
        let one_d = make_npy(&[STYLE_DIM], &vec![0.5_f32; STYLE_DIM]);
        let parsed = parse_npy_voice(&one_d, "one_d").unwrap();
        assert_eq!(parsed.len(), 1);

        // Truncated v2 header
        let mut trunc_v2 = b"\x93NUMPY\x02\x00".to_vec();
        trunc_v2.extend_from_slice(&[1, 0]);
        assert!(parse_npy_voice(&trunc_v2, "v2").is_err());

        // Overflowing v2 header_len = u32::MAX with usize overflow on addition check
        let mut huge_hdr = b"\x93NUMPY\x02\x00".to_vec();
        huge_hdr.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse_npy_voice(&huge_hdr, "huge_hdr").is_err());

        // Overflowing shape dimension
        let mut ovf = b"\x93NUMPY\x01\x00".to_vec();
        let hdr = format!(
            "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, 256), }}\n",
            usize::MAX
        );
        ovf.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        ovf.extend_from_slice(hdr.as_bytes());
        assert!(parse_npy_voice(&ovf, "ovf").is_err());

        // Fortran order & wrong dtype rejected
        let mut fortran = b"\x93NUMPY\x01\x00".to_vec();
        let f_hdr = "{'descr': '<f4', 'fortran_order': True, 'shape': (1, 256), }\n";
        fortran.extend_from_slice(&(f_hdr.len() as u16).to_le_bytes());
        fortran.extend_from_slice(f_hdr.as_bytes());
        assert!(parse_npy_voice(&fortran, "fortran").is_err());

        let mut bad_dtype = b"\x93NUMPY\x01\x00".to_vec();
        let d_hdr = "{'descr': '<f8', 'fortran_order': False, 'shape': (1, 256), }\n";
        bad_dtype.extend_from_slice(&(d_hdr.len() as u16).to_le_bytes());
        bad_dtype.extend_from_slice(d_hdr.as_bytes());
        assert!(parse_npy_voice(&bad_dtype, "dtype").is_err());

        // Truncated payload
        let mut trunc_pay = make_npy(&[2, STYLE_DIM], &vec![0.0_f32; STYLE_DIM]);
        assert!(parse_npy_voice(&trunc_pay, "trunc_pay").is_err());
        trunc_pay.clear();
    }
}
