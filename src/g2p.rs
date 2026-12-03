//! Grapheme-to-phoneme (G2P) conversion without GPL dependencies.

use std::collections::HashMap;

use misaki_rs::{G2P, Language};

use crate::error::{CadenziaError, Result};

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
    fn phonemize(&self, text: &str, dialect: Dialect) -> Result<String>;
}

/// Pure-Rust English phonemizer backed by `misaki-rs` (MIT, zero `espeak-ng`).
pub struct MisakiPhonemizer {
    en_us: G2P,
    en_gb: G2P,
    ipa_overrides: HashMap<String, String>,
}

impl MisakiPhonemizer {
    /// Initializes both US and GB English pure-Rust G2P engines.
    #[must_use]
    pub fn new() -> Self {
        Self {
            en_us: G2P::new(Language::EnglishUS),
            en_gb: G2P::new(Language::EnglishGB),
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
        if self.ipa_overrides.is_empty() {
            return text.to_string();
        }
        let mut out = String::with_capacity(text.len());
        let mut word = String::new();

        let flush = |word: &mut String, out: &mut String| {
            if word.is_empty() {
                return;
            }
            let lower = word.to_lowercase();
            if let Some(ipa) = self.ipa_overrides.get(&lower) {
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

        for ch in text.chars() {
            if ch.is_alphanumeric() || ch == '_' || ch == '\'' {
                word.push(ch);
            } else {
                flush(&mut word, &mut out);
                out.push(ch);
            }
        }
        flush(&mut word, &mut out);
        out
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
        assert!(!phonemes.is_empty());
        let tokens = phonemes_to_tokens(&phonemes);
        assert!(!tokens.is_empty());
    }
}
