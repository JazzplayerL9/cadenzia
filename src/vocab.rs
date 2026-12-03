//! Kokoro v1.0 IPA-to-token vocabulary mapping.
//!
//! Converts phoneme strings over the 114-symbol Kokoro v1.0 alphabet into unpadded token IDs
//! (`phonemes_to_tokens`) and pads sequences with leading and trailing `0` tokens clamped safely to
//! [`MAX_PHONEME_TOKENS`] (`510` inner tokens / `512` total).
//!
//! # Example
//!
//! ```
//! use cadenzia::vocab::{pad_tokens, phonemes_to_tokens};
//!
//! let tokens = phonemes_to_tokens("həlˈO");
//! let padded = pad_tokens(&tokens);
//! assert_eq!(padded.first().copied(), Some(0));
//! assert_eq!(padded.last().copied(), Some(0));
//! assert_eq!(padded.len(), tokens.len() + 2);
//! ```

/// Maximum number of unpadded phoneme tokens accepted per Kokoro forward pass.
///
/// Kokoro pads each sequence with a leading and trailing `0` token (total `<= 512`).
pub const MAX_PHONEME_TOKENS: usize = 510;

/// Unicode-sorted Kokoro v1.0 `(char, token_id)` vocabulary derived from `config.json`.
const KOKORO_VOCAB: &[(char, i64)] = &[
    (' ', 16),
    ('!', 5),
    ('"', 11),
    ('(', 12),
    (')', 13),
    (',', 3),
    ('.', 4),
    (':', 2),
    (';', 1),
    ('?', 6),
    ('A', 24),
    ('I', 25),
    ('O', 31),
    ('Q', 33),
    ('S', 35),
    ('T', 36),
    ('W', 39),
    ('Y', 41),
    ('a', 43),
    ('b', 44),
    ('c', 45),
    ('d', 46),
    ('e', 47),
    ('f', 48),
    ('h', 50),
    ('i', 51),
    ('j', 52),
    ('k', 53),
    ('l', 54),
    ('m', 55),
    ('n', 56),
    ('o', 57),
    ('p', 58),
    ('q', 59),
    ('r', 60),
    ('s', 61),
    ('t', 62),
    ('u', 63),
    ('v', 64),
    ('w', 65),
    ('x', 66),
    ('y', 67),
    ('z', 68),
    ('æ', 72),
    ('ç', 78),
    ('ð', 81),
    ('ø', 116),
    ('ŋ', 112),
    ('œ', 120),
    ('ɐ', 70),
    ('ɑ', 69),
    ('ɒ', 71),
    ('ɔ', 76),
    ('ɕ', 77),
    ('ɖ', 80),
    ('ə', 83),
    ('ɚ', 85),
    ('ɛ', 86),
    ('ɜ', 87),
    ('ɟ', 90),
    ('ɡ', 92),
    ('ɣ', 139),
    ('ɤ', 140),
    ('ɥ', 99),
    ('ɨ', 101),
    ('ɪ', 102),
    ('ɯ', 110),
    ('ɰ', 111),
    ('ɲ', 114),
    ('ɳ', 113),
    ('ɴ', 115),
    ('ɸ', 118),
    ('ɹ', 123),
    ('ɻ', 126),
    ('ɽ', 129),
    ('ɾ', 125),
    ('ʁ', 128),
    ('ʂ', 130),
    ('ʃ', 131),
    ('ʈ', 132),
    ('ʊ', 135),
    ('ʋ', 136),
    ('ʌ', 138),
    ('ʎ', 143),
    ('ʒ', 147),
    ('ʔ', 148),
    ('ʝ', 103),
    ('ʣ', 18),
    ('ʤ', 82),
    ('ʥ', 19),
    ('ʦ', 20),
    ('ʧ', 133),
    ('ʨ', 21),
    ('ʰ', 162),
    ('ʲ', 164),
    ('ˈ', 156),
    ('ˌ', 157),
    ('ː', 158),
    ('\u{0303}', 17),
    ('β', 75),
    ('θ', 119),
    ('χ', 142),
    ('ᵊ', 42),
    ('ᵝ', 22),
    ('ᵻ', 177),
    ('—', 9),
    ('“', 14),
    ('”', 15),
    ('…', 10),
    ('→', 171),
    ('↓', 169),
    ('↗', 172),
    ('↘', 173),
    ('\u{AB67}', 23),
];

/// Looks up the Kokoro v1.0 token ID for an IPA character or punctuation symbol.
#[must_use]
pub fn char_to_token(ch: char) -> Option<i64> {
    KOKORO_VOCAB
        .binary_search_by_key(&ch, |&(c, _)| c)
        .ok()
        .map(|idx| KOKORO_VOCAB[idx].1)
}

/// Converts a phoneme string into unpadded Kokoro token IDs.
///
/// Unknown characters outside the Kokoro vocabulary are skipped cleanly.
#[must_use]
pub fn phonemes_to_tokens(phonemes: &str) -> Vec<i64> {
    phonemes.chars().filter_map(char_to_token).collect()
}

/// Wraps unpadded tokens with leading and trailing `0` boundary tokens,
/// truncating safely to [`MAX_PHONEME_TOKENS`] inner tokens if exceeded.
#[must_use]
pub fn pad_tokens(tokens: &[i64]) -> Vec<i64> {
    let clamped = &tokens[..tokens.len().min(MAX_PHONEME_TOKENS)];
    let mut padded = Vec::with_capacity(clamped.len() + 2);
    padded.push(0);
    padded.extend_from_slice(clamped);
    padded.push(0);
    padded
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vocab_table_is_strictly_sorted_for_binary_search() {
        for pair in KOKORO_VOCAB.windows(2) {
            assert!(
                pair[0].0 < pair[1].0,
                "vocab order invalid: {:?} >= {:?}",
                pair[0],
                pair[1]
            );
        }
        assert_eq!(KOKORO_VOCAB.len(), 114);
    }

    #[test]
    fn maps_known_ipa_and_skips_unknown() {
        let tokens = phonemes_to_tokens("həlˈO❓");
        assert_eq!(tokens, vec![50, 83, 54, 156, 31]);
    }

    #[test]
    fn pads_and_truncates_to_max_limit() {
        let oversized = vec![43_i64; MAX_PHONEME_TOKENS + 50];
        let padded = pad_tokens(&oversized);
        assert_eq!(padded.len(), MAX_PHONEME_TOKENS + 2);
        assert_eq!(padded.first().copied(), Some(0));
        assert_eq!(padded.last().copied(), Some(0));
    }
}
