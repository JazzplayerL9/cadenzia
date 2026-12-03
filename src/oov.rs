//! Pure-Rust English out-of-vocabulary (OOV) letter-to-sound fallback (MIT, zero GPL).

use misaki_rs::fallback::{Fallback, FallbackError};

use crate::g2p::Dialect;
use crate::vocab::char_to_token;

/// Pure-Rust rule-based English OOV phonemizer implementing [`misaki_rs::Fallback`].
///
/// Handles unknown proper nouns, technical jargon, camelCase identifiers,
/// hyphenated compounds, acronyms, and alphanumeric tokens without relying
/// on `espeak-ng`.
#[derive(Debug, Clone, Copy)]
pub struct EnglishOovFallback {
    dialect: Dialect,
}

impl EnglishOovFallback {
    /// Creates a new English OOV fallback for the given dialect.
    #[must_use]
    pub const fn new(dialect: Dialect) -> Self {
        Self { dialect }
    }

    /// Converts an out-of-vocabulary English token into Kokoro-compatible IPA phonemes.
    ///
    /// Returns `None` when the input contains no pronounceable ASCII letters or digits.
    #[must_use]
    pub fn phonemize_word(&self, word: &str) -> Option<String> {
        let cleaned: String = word.chars().filter(|c| !c.is_control()).collect();
        if !cleaned.chars().any(|c| c.is_ascii_alphanumeric()) {
            return None;
        }

        let mut parts_ipa = Vec::new();
        for piece in split_compounds(&cleaned) {
            if let Some(ipa) = self.phonemize_piece(&piece)
                && !ipa.is_empty()
            {
                parts_ipa.push(ipa);
            }
        }

        if parts_ipa.is_empty() {
            return None;
        }

        let joined = parts_ipa.join(" ");
        let filtered: String = joined
            .chars()
            .filter(|&c| char_to_token(c).is_some())
            .collect();
        if filtered.trim().is_empty() {
            None
        } else {
            Some(filtered)
        }
    }

    fn phonemize_piece(&self, piece: &str) -> Option<String> {
        let trimmed =
            piece.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '\'' && c != '’');
        if trimmed.is_empty() {
            return None;
        }

        // Handle trailing possessive `'s` or `s'`.
        let (stem, possessive) = if let Some(s) = trimmed
            .strip_suffix("'s")
            .or_else(|| trimmed.strip_suffix("’s"))
            .or_else(|| trimmed.strip_suffix("'S"))
            .or_else(|| trimmed.strip_suffix("’S"))
        {
            (s, true)
        } else {
            (trimmed, false)
        };

        let alnum: String = stem.chars().filter(|c| c.is_ascii_alphanumeric()).collect();
        if alnum.is_empty() {
            return None;
        }

        let mut ipa = if alnum.bytes().all(|b| b.is_ascii_digit()) {
            spell_digits(&alnum)
        } else if alnum.bytes().any(|b| b.is_ascii_digit()) {
            self.phonemize_alnum_mix(&alnum)
        } else if is_consonant_acronym(&alnum) {
            spell_acronym(&alnum)
        } else {
            self.phonemize_alpha(&alnum)
        };

        if ipa.is_empty() {
            return None;
        }

        if possessive {
            let suffix = possessive_suffix(&ipa);
            ipa.push_str(suffix);
        }

        Some(ipa)
    }

    fn phonemize_alnum_mix(&self, s: &str) -> String {
        let mut out = Vec::new();
        let bytes = s.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let is_digit = bytes[i].is_ascii_digit();
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() == is_digit {
                i += 1;
            }
            let run = &s[start..i];
            if is_digit {
                out.push(spell_digits(run));
            } else if is_consonant_acronym(run) {
                out.push(spell_acronym(run));
            } else {
                let p = self.phonemize_alpha(run);
                if !p.is_empty() {
                    out.push(p);
                }
            }
        }
        out.join(" ")
    }

    fn phonemize_alpha(&self, word: &str) -> String {
        let lower = word.to_ascii_lowercase();
        let chars: Vec<char> = lower.chars().collect();
        if chars.is_empty() {
            return String::new();
        }
        if chars.len() == 1 {
            return letter_name(chars[0], true).to_string();
        }

        let mut segs: Vec<Segment> = Vec::new();
        let mut i = 0;
        let len = chars.len();
        let mut penult_stress_hint = false;
        let mut final_stress_hint = false;

        while i < len {
            let rem: String = chars[i..].iter().collect();

            // Multi-letter word-end suffixes.
            if i + rem.len() == len && i > 0 {
                if rem == "tion" {
                    segs.push(Segment::cons("ʃ"));
                    segs.push(Segment::vowel("ə", false));
                    segs.push(Segment::cons("n"));
                    penult_stress_hint = true;
                    break;
                }
                if rem == "sion" {
                    let prev_vowel = is_ascii_vowel(chars[i - 1]);
                    segs.push(Segment::cons(if prev_vowel { "ʒ" } else { "ʃ" }));
                    segs.push(Segment::vowel("ə", false));
                    segs.push(Segment::cons("n"));
                    penult_stress_hint = true;
                    break;
                }
                if rem == "cean" || rem == "cian" || rem == "tian" {
                    segs.push(Segment::cons("ʃ"));
                    segs.push(Segment::vowel("ə", false));
                    segs.push(Segment::cons("n"));
                    penult_stress_hint = true;
                    break;
                }
                if rem == "cious" || rem == "tious" {
                    segs.push(Segment::cons("ʃ"));
                    segs.push(Segment::vowel("ə", false));
                    segs.push(Segment::cons("s"));
                    penult_stress_hint = true;
                    break;
                }
                if rem == "cial" || rem == "tial" {
                    segs.push(Segment::cons("ʃ"));
                    segs.push(Segment::vowel("ə", false));
                    segs.push(Segment::cons("l"));
                    penult_stress_hint = true;
                    break;
                }
                if rem == "ious" || rem == "eous" {
                    segs.push(Segment::vowel("iə", false));
                    segs.push(Segment::cons("s"));
                    penult_stress_hint = true;
                    break;
                }
                if rem == "ture" {
                    segs.push(Segment::cons("ʧ"));
                    segs.push(Segment::vowel(
                        if self.dialect == Dialect::EnGb {
                            "ə"
                        } else {
                            "əɹ"
                        },
                        false,
                    ));
                    penult_stress_hint = true;
                    break;
                }
                if rem == "sure" {
                    segs.push(Segment::cons("ʒ"));
                    segs.push(Segment::vowel(
                        if self.dialect == Dialect::EnGb {
                            "ə"
                        } else {
                            "əɹ"
                        },
                        false,
                    ));
                    penult_stress_hint = true;
                    break;
                }
                if rem == "ology" {
                    segs.push(Segment::vowel("ɑ", true));
                    segs.push(Segment::cons("l"));
                    segs.push(Segment::vowel("ə", false));
                    segs.push(Segment::cons("ʤ"));
                    segs.push(Segment::vowel("i", false));
                    break;
                }
                if rem == "able" || rem == "ible" {
                    segs.push(Segment::vowel("ə", false));
                    segs.push(Segment::cons("bᵊl"));
                    break;
                }
                if rem == "ment" {
                    segs.push(Segment::cons("m"));
                    segs.push(Segment::vowel("ə", false));
                    segs.push(Segment::cons("nt"));
                    break;
                }
                if rem == "ness" {
                    segs.push(Segment::cons("n"));
                    segs.push(Segment::vowel("ə", false));
                    segs.push(Segment::cons("s"));
                    break;
                }
                if rem == "less" {
                    segs.push(Segment::cons("l"));
                    segs.push(Segment::vowel("ə", false));
                    segs.push(Segment::cons("s"));
                    break;
                }
                if rem == "ing" && segs.iter().any(|s| s.is_vowel) {
                    segs.push(Segment::vowel("ɪ", false));
                    segs.push(Segment::cons("ŋ"));
                    break;
                }
                if rem == "ity" && segs.iter().any(|s| s.is_vowel) {
                    segs.push(Segment::vowel("ɪ", false));
                    segs.push(Segment::cons("t"));
                    segs.push(Segment::vowel("i", false));
                    penult_stress_hint = true;
                    break;
                }
                if rem == "ia" && segs.iter().any(|s| s.is_vowel) {
                    segs.push(Segment::vowel("iə", false));
                    penult_stress_hint = true;
                    break;
                }
                if rem == "le" && !is_ascii_vowel(chars[i - 1]) {
                    segs.push(Segment::cons("ᵊl"));
                    break;
                }
            }

            // 4-letter clusters.
            if rem.starts_with("eigh") {
                segs.push(Segment::vowel("A", true));
                i += 4;
                continue;
            }
            if rem.starts_with("ough") {
                segs.push(Segment::vowel(self.long_o(), true));
                i += 4;
                continue;
            }
            if rem.starts_with("augh") {
                segs.push(Segment::vowel("ɔ", true));
                i += 4;
                continue;
            }

            // 3-letter clusters.
            if rem.starts_with("igh") {
                segs.push(Segment::vowel("I", true));
                i += 3;
                continue;
            }
            if rem.starts_with("tch") {
                segs.push(Segment::cons("ʧ"));
                i += 3;
                continue;
            }
            if rem.starts_with("dge") {
                segs.push(Segment::cons("ʤ"));
                i += 3;
                continue;
            }
            if rem.starts_with("sch") {
                segs.push(Segment::cons("sk"));
                i += 3;
                continue;
            }
            if rem.starts_with("air") || rem.starts_with("are") && i + 3 == len {
                segs.push(Segment::vowel(
                    if self.dialect == Dialect::EnGb {
                        "ɛː"
                    } else {
                        "ɛɹ"
                    },
                    true,
                ));
                i += 3;
                continue;
            }
            if rem.starts_with("ear") || rem.starts_with("eer") {
                segs.push(Segment::vowel(
                    if self.dialect == Dialect::EnGb {
                        "ɪə"
                    } else {
                        "ɪɹ"
                    },
                    true,
                ));
                i += 3;
                continue;
            }

            // Word-initial consonant clusters.
            if i == 0 && (rem.starts_with("kn") || rem.starts_with("gn")) {
                segs.push(Segment::cons("n"));
                i += 2;
                continue;
            }
            if i == 0 && rem.starts_with("wr") {
                segs.push(Segment::cons("ɹ"));
                i += 2;
                continue;
            }
            if i == 0 && rem.starts_with("ps") {
                segs.push(Segment::cons("s"));
                i += 2;
                continue;
            }

            // 2-letter consonant digraphs.
            if rem.starts_with("ch") {
                segs.push(Segment::cons("ʧ"));
                i += 2;
                continue;
            }
            if rem.starts_with("sh") {
                segs.push(Segment::cons("ʃ"));
                i += 2;
                continue;
            }
            if rem.starts_with("th") {
                let voiced = i > 0
                    && i + 2 < len
                    && is_ascii_vowel(chars[i - 1])
                    && is_ascii_vowel(chars[i + 2]);
                segs.push(Segment::cons(if voiced { "ð" } else { "θ" }));
                i += 2;
                continue;
            }
            if rem.starts_with("ph") {
                segs.push(Segment::cons("f"));
                i += 2;
                continue;
            }
            if rem.starts_with("wh") {
                segs.push(Segment::cons("w"));
                i += 2;
                continue;
            }
            if rem.starts_with("qu") {
                segs.push(Segment::cons("kw"));
                i += 2;
                continue;
            }
            if rem.starts_with("ck") {
                segs.push(Segment::cons("k"));
                i += 2;
                continue;
            }
            if rem.starts_with("ng") {
                segs.push(Segment::cons("ŋ"));
                i += 2;
                continue;
            }
            if rem == "mb" && i > 0 {
                segs.push(Segment::cons("m"));
                i += 2;
                continue;
            }
            if rem.starts_with("gh") {
                if i == 0 {
                    segs.push(Segment::cons("ɡ"));
                }
                i += 2;
                continue;
            }

            // R-controlled vowel pairs.
            if rem.starts_with("ar") && (i + 2 == len || !is_ascii_vowel(chars[i + 2])) {
                segs.push(Segment::vowel(
                    if self.dialect == Dialect::EnGb {
                        "ɑː"
                    } else {
                        "ɑɹ"
                    },
                    true,
                ));
                i += 2;
                continue;
            }
            if rem.starts_with("or") && (i + 2 == len || !is_ascii_vowel(chars[i + 2])) {
                segs.push(Segment::vowel(
                    if self.dialect == Dialect::EnGb {
                        "ɔː"
                    } else {
                        "ɔɹ"
                    },
                    true,
                ));
                i += 2;
                continue;
            }
            if (rem.starts_with("er") || rem.starts_with("ir") || rem.starts_with("ur"))
                && (i + 2 == len || !is_ascii_vowel(chars[i + 2]))
            {
                let unstressed_er = rem == "er" && segs.iter().any(|s| s.is_vowel);
                let ipa = if unstressed_er {
                    if self.dialect == Dialect::EnGb {
                        "ə"
                    } else {
                        "əɹ"
                    }
                } else if self.dialect == Dialect::EnGb {
                    "ɜː"
                } else {
                    "ɜɹ"
                };
                segs.push(Segment::vowel(ipa, !unstressed_er));
                i += 2;
                continue;
            }

            // Vowel digraphs.
            if rem.starts_with("ee") || rem.starts_with("ea") {
                segs.push(Segment::vowel("i", true));
                i += 2;
                continue;
            }
            if rem.starts_with("oo") {
                let short_u = i + 2 < len && matches!(chars[i + 2], 'k' | 'd');
                segs.push(Segment::vowel(if short_u { "ʊ" } else { "u" }, true));
                i += 2;
                continue;
            }
            if rem.starts_with("ai") || rem.starts_with("ay") {
                segs.push(Segment::vowel("A", true));
                i += 2;
                continue;
            }
            if rem.starts_with("oi") || rem.starts_with("oy") {
                segs.push(Segment::vowel("Y", true));
                i += 2;
                continue;
            }
            if rem.starts_with("ou") {
                segs.push(Segment::vowel("W", true));
                i += 2;
                continue;
            }
            if rem.starts_with("ow") {
                let end_o = i + 2 == len;
                segs.push(Segment::vowel(
                    if end_o { self.long_o() } else { "W" },
                    true,
                ));
                i += 2;
                continue;
            }
            if rem.starts_with("au") || rem.starts_with("aw") {
                segs.push(Segment::vowel("ɔ", true));
                i += 2;
                continue;
            }
            if rem.starts_with("ie") {
                let one_syl_end = i + 2 == len && !segs.iter().any(|s| s.is_vowel);
                segs.push(Segment::vowel(if one_syl_end { "I" } else { "i" }, true));
                i += 2;
                continue;
            }
            if rem.starts_with("ei") || rem.starts_with("ey") {
                let final_ey = rem == "ey" && segs.iter().any(|s| s.is_vowel);
                segs.push(Segment::vowel(if final_ey { "i" } else { "A" }, !final_ey));
                i += 2;
                continue;
            }
            if rem.starts_with("oa") || rem.starts_with("oe") {
                segs.push(Segment::vowel(self.long_o(), true));
                i += 2;
                continue;
            }
            if rem.starts_with("ew") || rem.starts_with("ue") || rem.starts_with("ui") {
                segs.push(Segment::vowel("u", true));
                i += 2;
                continue;
            }
            if rem.starts_with("eu") {
                segs.push(Segment::cons("j"));
                segs.push(Segment::vowel("u", true));
                i += 2;
                continue;
            }

            // Single characters.
            let ch = chars[i];
            let next = chars.get(i + 1).copied();
            let next2 = chars.get(i + 2).copied();

            // Silent word-final 'e' after consonant when another vowel exists.
            if ch == 'e' && i + 1 == len && segs.iter().any(|s| s.is_vowel) {
                i += 1;
                continue;
            }

            // Collapse doubled identical consonants (e.g. `tt` -> `t`).
            if !is_ascii_vowel(ch) && next == Some(ch) && !matches!(ch, 'c' | 'g') {
                i += 1;
                continue;
            }

            // Magic-e check: `V + C + e` (or `V + C + es`) at word end.
            let has_magic_e = is_ascii_vowel(ch)
                && next.is_some_and(|c| c.is_ascii_alphabetic() && !is_ascii_vowel(c))
                && ((next2 == Some('e') && i + 3 == len)
                    || (next2 == Some('e') && chars.get(i + 3) == Some(&'s') && i + 4 == len));

            // Open syllable before `-cea`/`-cia`/`-tia`/`-ia` (e.g. Rustacean).
            let before_palatal_suffix = i + 2 < len
                && !is_ascii_vowel(chars[i + 1])
                && matches!(
                    chars[i + 2..].iter().collect::<String>().as_str(),
                    "ia" | "ious" | "eous" | "cean" | "cian" | "tian"
                );

            match ch {
                'a' => {
                    if i + 1 == len && segs.iter().any(|s| s.is_vowel) {
                        segs.push(Segment::vowel("ə", false));
                    } else if has_magic_e || before_palatal_suffix {
                        if has_magic_e && segs.iter().any(|s| s.is_vowel) {
                            final_stress_hint = true;
                        }
                        segs.push(Segment::vowel("A", true));
                    } else {
                        segs.push(Segment::vowel("æ", false));
                    }
                }
                'e' => {
                    if has_magic_e || before_palatal_suffix {
                        if has_magic_e && segs.iter().any(|s| s.is_vowel) {
                            final_stress_hint = true;
                        }
                        segs.push(Segment::vowel("i", true));
                    } else {
                        segs.push(Segment::vowel("ɛ", false));
                    }
                }
                'i' => {
                    if has_magic_e {
                        if segs.iter().any(|s| s.is_vowel) {
                            final_stress_hint = true;
                        }
                        segs.push(Segment::vowel("I", true));
                    } else {
                        segs.push(Segment::vowel("ɪ", false));
                    }
                }
                'o' => {
                    if i + 1 == len {
                        segs.push(Segment::vowel(self.long_o(), true));
                    } else if has_magic_e || before_palatal_suffix {
                        if has_magic_e && segs.iter().any(|s| s.is_vowel) {
                            final_stress_hint = true;
                        }
                        segs.push(Segment::vowel(self.long_o(), true));
                    } else {
                        segs.push(Segment::vowel(
                            if self.dialect == Dialect::EnGb {
                                "ɒ"
                            } else {
                                "ɑ"
                            },
                            false,
                        ));
                    }
                }
                'u' => {
                    if has_magic_e {
                        if segs.iter().any(|s| s.is_vowel) {
                            final_stress_hint = true;
                        }
                        segs.push(Segment::vowel("u", true));
                    } else {
                        segs.push(Segment::vowel("ʌ", false));
                    }
                }
                'y' => {
                    if i == 0 && next.is_some_and(is_ascii_vowel) {
                        segs.push(Segment::cons("j"));
                    } else if i + 1 == len {
                        let single_syl = !segs.iter().any(|s| s.is_vowel);
                        segs.push(Segment::vowel(
                            if single_syl { "I" } else { "i" },
                            single_syl,
                        ));
                    } else {
                        segs.push(Segment::vowel("ɪ", false));
                    }
                }
                'b' => segs.push(Segment::cons("b")),
                'c' => {
                    let soft = next.is_some_and(|n| matches!(n, 'e' | 'i' | 'y'));
                    segs.push(Segment::cons(if soft { "s" } else { "k" }));
                }
                'd' => segs.push(Segment::cons("d")),
                'f' => segs.push(Segment::cons("f")),
                'g' => {
                    let soft = next.is_some_and(|n| matches!(n, 'e' | 'i' | 'y'));
                    segs.push(Segment::cons(if soft { "ʤ" } else { "ɡ" }));
                }
                'h' => segs.push(Segment::cons("h")),
                'j' => segs.push(Segment::cons("ʤ")),
                'k' => segs.push(Segment::cons("k")),
                'l' => segs.push(Segment::cons("l")),
                'm' => segs.push(Segment::cons("m")),
                'n' => segs.push(Segment::cons("n")),
                'p' => segs.push(Segment::cons("p")),
                'q' => segs.push(Segment::cons("k")),
                'r' => segs.push(Segment::cons("ɹ")),
                's' => {
                    // Word-final `-es` / `-s` after voiced vowel/sonorant -> `z`.
                    let voiced_final_s = i + 1 == len
                        && i > 0
                        && (is_ascii_vowel(chars[i - 1])
                            || matches!(
                                chars[i - 1],
                                'b' | 'd' | 'g' | 'l' | 'm' | 'n' | 'r' | 'v'
                            ));
                    segs.push(Segment::cons(if voiced_final_s { "z" } else { "s" }));
                }
                't' => segs.push(Segment::cons("t")),
                'v' => segs.push(Segment::cons("v")),
                'w' => segs.push(Segment::cons("w")),
                'x' => segs.push(Segment::cons(if i == 0 { "z" } else { "ks" })),
                'z' => segs.push(Segment::cons("z")),
                _ => {}
            }
            i += 1;
        }

        // If no vowel nuclei were emitted (e.g. "btrfs"), spell letter-by-letter.
        let vowel_indices: Vec<usize> = segs
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| s.is_vowel.then_some(idx))
            .collect();

        if vowel_indices.is_empty() {
            return spell_acronym(word);
        }

        let stressed_vowel_pos = choose_stressed_syllable(
            &lower,
            &vowel_indices,
            penult_stress_hint,
            final_stress_hint,
        );
        let stressed_seg_idx = vowel_indices[stressed_vowel_pos];

        // Reduce a plain unstressed short `æ`/`ɑ`/`ɒ` right before the primary stress to `ə`.
        if stressed_vowel_pos > 0 {
            let prev_idx = vowel_indices[stressed_vowel_pos - 1];
            if !segs[prev_idx].tense && matches!(segs[prev_idx].ipa, "æ" | "ɑ" | "ɒ") {
                segs[prev_idx].ipa = "ə";
            }
        }

        let mut out = String::new();
        for (idx, seg) in segs.iter().enumerate() {
            if idx == stressed_seg_idx {
                out.push('ˈ');
            }
            out.push_str(seg.ipa);
        }
        out
    }

    const fn long_o(&self) -> &'static str {
        match self.dialect {
            Dialect::EnUs => "O",
            Dialect::EnGb => "Q",
        }
    }
}

impl Default for EnglishOovFallback {
    fn default() -> Self {
        Self::new(Dialect::EnUs)
    }
}

impl Fallback for EnglishOovFallback {
    fn phonemize(&self, word: &str) -> Result<String, FallbackError> {
        self.phonemize_word(word)
            .ok_or_else(|| FallbackError::NoPhonemes {
                word: word.to_string(),
            })
    }
}

struct Segment {
    ipa: &'static str,
    is_vowel: bool,
    tense: bool,
}

impl Segment {
    const fn cons(ipa: &'static str) -> Self {
        Self {
            ipa,
            is_vowel: false,
            tense: false,
        }
    }

    const fn vowel(ipa: &'static str, tense: bool) -> Self {
        Self {
            ipa,
            is_vowel: true,
            tense,
        }
    }
}

fn choose_stressed_syllable(
    lower: &str,
    vowel_indices: &[usize],
    penult_hint: bool,
    final_hint: bool,
) -> usize {
    let n = vowel_indices.len();
    if n <= 1 {
        return 0;
    }
    if final_hint {
        return n - 1;
    }
    if penult_hint {
        return n - 2;
    }

    // Check common unstressed prefixes when there are at least 2 syllables.
    const PREFIXES: &[&str] = &[
        "un", "re", "de", "be", "in", "im", "ex", "dis", "mis", "sub", "pre", "pro", "con", "com",
    ];
    if n >= 3 && PREFIXES.iter().any(|p| lower.starts_with(p)) {
        return 1;
    }
    0
}

fn split_compounds(input: &str) -> Vec<String> {
    let mut out = Vec::new();
    for part in input.split(['-', '_', '/']) {
        if part.is_empty() {
            continue;
        }
        let chars: Vec<char> = part.chars().collect();
        let mut start = 0;
        for i in 1..chars.len() {
            let prev = chars[i - 1];
            let curr = chars[i];
            let next = chars.get(i + 1).copied();
            let camel_rise = prev.is_ascii_lowercase() && curr.is_ascii_uppercase();
            let acronym_end = prev.is_ascii_uppercase()
                && curr.is_ascii_uppercase()
                && next.is_some_and(|n| n.is_ascii_lowercase());
            if camel_rise || acronym_end {
                out.push(chars[start..i].iter().collect());
                start = i;
            }
        }
        out.push(chars[start..].iter().collect());
    }
    out
}

fn is_consonant_acronym(s: &str) -> bool {
    let len = s.len();
    (2..=5).contains(&len)
        && s.bytes().all(|b| b.is_ascii_uppercase())
        && !s
            .bytes()
            .any(|b| matches!(b, b'A' | b'E' | b'I' | b'O' | b'U' | b'Y'))
}

fn spell_acronym(s: &str) -> String {
    let letters: Vec<char> = s
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if letters.is_empty() {
        return String::new();
    }
    let last = letters.len() - 1;
    let parts: Vec<&str> = letters
        .iter()
        .enumerate()
        .map(|(i, &ch)| letter_name(ch, i == last))
        .collect();
    parts.join(" ")
}

fn spell_digits(s: &str) -> String {
    let parts: Vec<&str> = s
        .chars()
        .filter_map(|c| match c {
            '0' => Some("zˈɪɹO"),
            '1' => Some("wˈʌn"),
            '2' => Some("tˈu"),
            '3' => Some("θɹˈi"),
            '4' => Some("fˈɔɹ"),
            '5' => Some("fˈIv"),
            '6' => Some("sˈɪks"),
            '7' => Some("sˈɛvən"),
            '8' => Some("ˈAt"),
            '9' => Some("nˈIn"),
            _ => None,
        })
        .collect();
    parts.join(" ")
}

const fn letter_name(ch: char, stressed: bool) -> &'static str {
    match (ch, stressed) {
        ('a', false) => "A",
        ('a', true) => "ˈA",
        ('b', false) => "bi",
        ('b', true) => "bˈi",
        ('c', false) => "si",
        ('c', true) => "sˈi",
        ('d', false) => "di",
        ('d', true) => "dˈi",
        ('e', false) => "i",
        ('e', true) => "ˈi",
        ('f', false) => "ɛf",
        ('f', true) => "ˈɛf",
        ('g', false) => "ʤi",
        ('g', true) => "ʤˈi",
        ('h', false) => "Aʧ",
        ('h', true) => "ˈAʧ",
        ('i', false) => "I",
        ('i', true) => "ˈI",
        ('j', false) => "ʤA",
        ('j', true) => "ʤˈA",
        ('k', false) => "kA",
        ('k', true) => "kˈA",
        ('l', false) => "ɛl",
        ('l', true) => "ˈɛl",
        ('m', false) => "ɛm",
        ('m', true) => "ˈɛm",
        ('n', false) => "ɛn",
        ('n', true) => "ˈɛn",
        ('o', false) => "O",
        ('o', true) => "ˈO",
        ('p', false) => "pi",
        ('p', true) => "pˈi",
        ('q', false) => "kju",
        ('q', true) => "kjˈu",
        ('r', false) => "ɑɹ",
        ('r', true) => "ˈɑɹ",
        ('s', false) => "ɛs",
        ('s', true) => "ˈɛs",
        ('t', false) => "ti",
        ('t', true) => "tˈi",
        ('u', false) => "ju",
        ('u', true) => "jˈu",
        ('v', false) => "vi",
        ('v', true) => "vˈi",
        ('w', false) => "dʌbᵊlju",
        ('w', true) => "dˈʌbᵊlju",
        ('x', false) => "ɛks",
        ('x', true) => "ˈɛks",
        ('y', false) => "wI",
        ('y', true) => "wˈI",
        ('z', false) => "zi",
        ('z', true) => "zˈi",
        _ => "",
    }
}

fn possessive_suffix(stem_ipa: &str) -> &'static str {
    let last = stem_ipa.chars().last().unwrap_or(' ');
    if matches!(last, 's' | 'z' | 'ʃ' | 'ʒ' | 'ʧ' | 'ʤ') {
        "ɪz"
    } else if matches!(last, 'p' | 't' | 'k' | 'f' | 'θ') {
        "s"
    } else {
        "z"
    }
}

const fn is_ascii_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phonemizes_cadenzia_and_oov_words_using_only_valid_vocab() {
        let fb = EnglishOovFallback::new(Dialect::EnUs);

        let cadenzia = fb.phonemize("Cadenzia").unwrap();
        assert_eq!(cadenzia, "kədˈɛnziə");

        let gpl = fb.phonemize("GPL").unwrap();
        assert_eq!(gpl, "ʤi pi ˈɛl");

        for word in [
            "Cadenzia",
            "Rustacean",
            "Zajones",
            "GPL",
            "TTS",
            "PostgreSQL",
            "kubectl",
            "eBook",
            "Cadenzia's",
            "mp3",
            "btrfs",
        ] {
            let ipa = fb.phonemize(word).expect(word);
            assert!(!ipa.is_empty(), "empty IPA for {word}");
            assert!(
                ipa.chars().all(|c| char_to_token(c).is_some()),
                "invalid Kokoro token in '{ipa}' for '{word}'"
            );
        }
    }

    #[test]
    fn rejects_control_and_punctuation_only_tokens() {
        let fb = EnglishOovFallback::new(Dialect::EnUs);
        assert!(matches!(
            fb.phonemize("\0\x01\x02"),
            Err(FallbackError::NoPhonemes { .. })
        ));
        assert!(matches!(
            fb.phonemize("---"),
            Err(FallbackError::NoPhonemes { .. })
        ));
    }
}
