//! Kokoro v1.0 IPA-to-token vocabulary mapping.

/// Maximum number of unpadded phoneme tokens accepted per Kokoro forward pass.
///
/// Kokoro pads each sequence with a leading and trailing `0` token (total `<= 512`).
pub const MAX_PHONEME_TOKENS: usize = 510;

/// Looks up the Kokoro v1.0 token ID for an IPA character or punctuation symbol.
#[must_use]
pub const fn char_to_token(ch: char) -> Option<i64> {
    match ch {
        ';' => Some(1),
        ':' => Some(2),
        ',' => Some(3),
        '.' => Some(4),
        '!' => Some(5),
        '?' => Some(6),
        '—' => Some(9),
        '…' => Some(10),
        '"' => Some(11),
        '(' => Some(12),
        ')' => Some(13),
        '“' => Some(14),
        '”' => Some(15),
        ' ' => Some(16),
        '\u{0303}' => Some(17),
        'ʣ' => Some(18),
        'ʥ' => Some(19),
        'ʦ' => Some(20),
        'ʨ' => Some(21),
        'ᵝ' => Some(22),
        '\u{AB67}' => Some(23),
        'A' => Some(24),
        'I' => Some(25),
        'O' => Some(31),
        'Q' => Some(33),
        'S' => Some(35),
        'T' => Some(36),
        'W' => Some(39),
        'Y' => Some(41),
        'ᵊ' => Some(42),
        'a' => Some(43),
        'b' => Some(44),
        'c' => Some(45),
        'd' => Some(46),
        'e' => Some(47),
        'f' => Some(48),
        'h' => Some(50),
        'i' => Some(51),
        'j' => Some(52),
        'k' => Some(53),
        'l' => Some(54),
        'm' => Some(55),
        'n' => Some(56),
        'o' => Some(57),
        'p' => Some(58),
        'q' => Some(59),
        'r' => Some(60),
        's' => Some(61),
        't' => Some(62),
        'u' => Some(63),
        'v' => Some(64),
        'w' => Some(65),
        'x' => Some(66),
        'y' => Some(67),
        'z' => Some(68),
        'ɑ' => Some(69),
        'ɐ' => Some(70),
        'ɒ' => Some(71),
        'æ' => Some(72),
        'β' => Some(75),
        'ɔ' => Some(76),
        'ɕ' => Some(77),
        'ç' => Some(78),
        'ɖ' => Some(80),
        'ð' => Some(81),
        'ʤ' => Some(82),
        'ə' => Some(83),
        'ɚ' => Some(85),
        'ɛ' => Some(86),
        'ɜ' => Some(87),
        'ɟ' => Some(90),
        'ɡ' => Some(92),
        'ɥ' => Some(99),
        'ɨ' => Some(101),
        'ɪ' => Some(102),
        'ʝ' => Some(103),
        'ɯ' => Some(110),
        'ɰ' => Some(111),
        'ŋ' => Some(112),
        'ɳ' => Some(113),
        'ɲ' => Some(114),
        'ɴ' => Some(115),
        'ø' => Some(116),
        'ɸ' => Some(118),
        'θ' => Some(119),
        'œ' => Some(120),
        'ɹ' => Some(123),
        'ɾ' => Some(125),
        'ɻ' => Some(126),
        'ʁ' => Some(128),
        'ɽ' => Some(129),
        'ʂ' => Some(130),
        'ʃ' => Some(131),
        'ʈ' => Some(132),
        'ʧ' => Some(133),
        'ʊ' => Some(135),
        'ʋ' => Some(136),
        'ʌ' => Some(138),
        'ɣ' => Some(139),
        'ɤ' => Some(140),
        'χ' => Some(142),
        'ʎ' => Some(143),
        'ʒ' => Some(147),
        'ʔ' => Some(148),
        'ˈ' => Some(156),
        'ˌ' => Some(157),
        'ː' => Some(158),
        'ʰ' => Some(162),
        'ʲ' => Some(164),
        '↓' => Some(169),
        '→' => Some(171),
        '↗' => Some(172),
        '↘' => Some(173),
        'ᵻ' => Some(177),
        _ => None,
    }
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
