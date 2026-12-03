//! Pure-Rust grapheme-to-phoneme (G2P) conversion without GPL dependencies.
//!
//! [`MisakiPhonemizer`] wraps MIT-licensed `misaki-rs` (`default-features = false`, zero `espeak-ng`)
//! with [`EnglishOovFallback`] for unseen words and automatically infers
//! [`Dialect`] (`EnUs` vs `EnGb`) from Kokoro speaker IDs unless overridden. Inline `[word](/ipa/)`
//! directives are preserved verbatim even when engine-wide IPA overrides are registered.
//!
//! # Example
//!
//! ```
//! use cadenzia::Dialect;
//!
//! assert_eq!(Dialect::from_voice_id("af_heart"), Dialect::EnUs);
//! assert_eq!(Dialect::from_voice_id("bm_george"), Dialect::EnGb);
//! ```

use std::collections::HashMap;
use std::fmt;

use misaki_rs::{G2P, Language};

use crate::error::{CadenziaError, Result};
use crate::oov::EnglishOovFallback;

/// English dialect used for phonemization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Dialect {
    /// General American English (`en-us`).
    #[default]
    EnUs,
    /// British English (`en-gb`).
    EnGb,
}

impl Dialect {
    /// Infers the dialect from a Kokoro voice identifier (British voices start with `'b'`).
    #[must_use]
    pub fn from_voice_id(voice_id: &str) -> Self {
        if voice_id.starts_with('b') {
            Self::EnGb
        } else {
            Self::EnUs
        }
    }
}

/// Extension point for converting normalized text into Kokoro-compatible IPA phonemes.
pub trait Phonemizer: Send + Sync {
    /// Converts normalized text into an IPA phoneme string for the requested dialect.
    ///
    /// # Errors
    ///
    /// Returns [`CadenziaError::Phonemizer`] if phonemization fails.
    fn phonemize(&self, text: &str, dialect: Dialect) -> Result<String>;
}

/// Pure-Rust English phonemizer backed by `misaki-rs` (MIT, zero `espeak-ng`).
pub struct MisakiPhonemizer {
    en_us: G2P,
    en_gb: G2P,
    ipa_overrides: HashMap<String, String>,
}

impl fmt::Debug for MisakiPhonemizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MisakiPhonemizer")
            .field("ipa_overrides_count", &self.ipa_overrides.len())
            .finish_non_exhaustive()
    }
}

impl MisakiPhonemizer {
    /// Initializes both US and GB English pure-Rust G2P engines with
    /// pure-Rust OOV letter-to-sound fallbacks.
    #[must_use]
    pub fn new() -> Self {
        Self {
            en_us: G2P::with_fallback(
                Language::EnglishUS,
                Some(Box::new(EnglishOovFallback::new(Dialect::EnUs))),
            ),
            en_gb: G2P::with_fallback(
                Language::EnglishGB,
                Some(Box::new(EnglishOovFallback::new(Dialect::EnGb))),
            ),
            ipa_overrides: HashMap::new(),
        }
    }

    /// Registers a direct IPA phoneme override for a specific word.
    ///
    /// Uses Misaki's inline `[word](/ipa/)` override mechanism before phonemization.
    pub fn add_ipa_override(&mut self, word: impl Into<String>, ipa: impl Into<String>) {
        self.ipa_overrides
            .insert(word.into().to_lowercase(), ipa.into());
    }

    fn apply_ipa_overrides(&self, text: &str) -> String {
        rewrite_ipa_overrides(text, &self.ipa_overrides)
    }
}

fn rewrite_ipa_overrides(text: &str, ipa_overrides: &HashMap<String, String>) -> String {
    if ipa_overrides.is_empty() {
        return text.to_owned();
    }
    let mut out = String::with_capacity(text.len());
    let mut word = String::new();
    let mut i = 0;

    let flush = |word: &mut String, out: &mut String| {
        if word.is_empty() {
            return;
        }
        let lower = word.to_lowercase();
        if let Some(ipa) = ipa_overrides.get(&lower) {
            out.push('[');
            out.push_str(word);
            out.push_str("](/");
            out.push_str(ipa.trim_matches('/'));
            out.push_str("/)");
        } else {
            out.push_str(word);
        }
        word.clear();
    };

    while let Some(ch) = text[i..].chars().next() {
        if ch == '['
            && let Some(span_len) = find_inline_ipa_span(&text[i..])
        {
            flush(&mut word, &mut out);
            out.push_str(&text[i..i + span_len]);
            i += span_len;
            continue;
        }
        if ch.is_alphanumeric() || ch == '_' || ch == '\'' {
            word.push(ch);
        } else {
            flush(&mut word, &mut out);
            out.push(ch);
        }
        i += ch.len_utf8();
    }
    flush(&mut word, &mut out);
    out
}

fn find_inline_ipa_span(slice: &str) -> Option<usize> {
    let close_bracket = slice[1..].find(']')? + 1;
    let after_bracket = &slice[close_bracket + 1..];
    if !after_bracket.starts_with('(') {
        return None;
    }
    let close_paren_rel = after_bracket[1..].find(')')? + 1;
    let target = &after_bracket[1..close_paren_rel];
    if target.len() > 1 && target.starts_with('/') && target.ends_with('/') {
        Some(close_bracket + 1 + close_paren_rel + 1)
    } else {
        None
    }
}

impl Default for MisakiPhonemizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Phonemizer for MisakiPhonemizer {
    fn phonemize(&self, text: &str, dialect: Dialect) -> Result<String> {
        let prepared = self.apply_ipa_overrides(text);
        let engine = match dialect {
            Dialect::EnUs => &self.en_us,
            Dialect::EnGb => &self.en_gb,
        };
        let (phonemes, _tokens) = engine
            .g2p(&prepared)
            .map_err(|e| CadenziaError::Phonemizer(e.to_string()))?;
        Ok(phonemes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vocab::phonemes_to_tokens;

    #[test]
    fn dialect_infers_from_voice_prefix() {
        assert_eq!(Dialect::from_voice_id("af_heart"), Dialect::EnUs);
        assert_eq!(Dialect::from_voice_id("bm_george"), Dialect::EnGb);
    }

    #[test]
    fn misaki_produces_valid_kokoro_tokens() {
        let g2p = MisakiPhonemizer::new();
        let phonemes = g2p
            .phonemize("Hello world! It costs $4.50.", Dialect::EnUs)
            .unwrap();
        assert!(phonemes.len() > 5);
        let tokens = phonemes_to_tokens(&phonemes);
        assert!(tokens.len() > 5);
    }

    #[test]
    fn oov_words_resolve_without_unknown_markers() {
        let g2p = MisakiPhonemizer::new();
        let text = "Cadenzia uses PostgreSQL, kubectl, and eBook tools with zero GPL dependencies.";
        let phonemes = g2p.phonemize(text, Dialect::EnUs).unwrap();
        assert!(
            !phonemes.contains('❓'),
            "unexpected unknown marker in '{phonemes}'"
        );
        let tokens = phonemes_to_tokens(&phonemes);
        assert!(tokens.len() > 30);

        let cadenzia = g2p.phonemize("Cadenzia", Dialect::EnUs).unwrap();
        assert!(!cadenzia.contains('❓'));
        assert!(cadenzia.contains('k') && cadenzia.contains('ɛ'));

        let gpl = g2p.phonemize("GPL", Dialect::EnUs).unwrap();
        assert!(!gpl.contains('❓') && !gpl.is_empty());

        let oov_acronym = g2p.phonemize("ZQW", Dialect::EnUs).unwrap();
        assert!(!oov_acronym.contains('❓') && oov_acronym.contains("dˈʌbᵊlju"));
    }

    #[test]
    fn normalized_real_world_prose_produces_clean_phonemes() {
        use crate::text::{DefaultNormalizer, TextNormalizer};

        let norm = DefaultNormalizer::new();
        let g2p = MisakiPhonemizer::new();
        let normalized = norm.normalize(
            "On 2026-12-02 at 9:00 AM, check https://github.com/JazzplayerL9/cadenzia — 24kHz, 16GB, -18dB, 72°F.",
        );
        let phonemes = g2p.phonemize(&normalized, Dialect::EnUs).unwrap();
        assert!(
            !phonemes.contains('❓'),
            "unexpected unknown marker in '{phonemes}' (from '{normalized}')"
        );
        let am = g2p.phonemize("9 A.M.", Dialect::EnUs).unwrap();
        assert!(!am.contains('❓') && !am.is_empty());
        let pm = g2p.phonemize("3 45 P.M.", Dialect::EnUs).unwrap();
        assert!(!pm.contains('❓') && !pm.is_empty());
    }

    #[test]
    fn ipa_overrides_preserve_existing_inline_ipa_directives() {
        let mut overrides = HashMap::new();
        overrides.insert("cadenzia".into(), "kədˈɛnziə".into());
        overrides.insert("z".into(), "zi".into());

        let prepared = rewrite_ipa_overrides(
            "Cadenzia vs [Cadenzia](/kˈʌstəm z/) and [word](/z/).",
            &overrides,
        );
        assert_eq!(
            prepared,
            "[Cadenzia](/kədˈɛnziə/) vs [Cadenzia](/kˈʌstəm z/) and [word](/z/)."
        );
    }
}
