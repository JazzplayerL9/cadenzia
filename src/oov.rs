//! Pure-Rust English out-of-vocabulary (OOV) letter-to-sound fallback (MIT, zero GPL).
//!
//! Combines a curated modern/developer `TECH_LEXICON`, hard-`g` (`github`, `gg`, `gu`, `git*`,
//! `get*`) rules, camelCase and compound splitting, acronym spelling, and digit-aware digraph/vowel
//! letter-to-sound rules so unknown identifiers and proper nouns pronounce cleanly without
//! `espeak-ng`.
//!
//! # Example
//!
//! ```
//! use cadenzia::{Dialect, EnglishOovFallback};
//!
//! let fallback = EnglishOovFallback::new(Dialect::EnUs);
//! let ipa = fallback.phonemize_word("GitHub").expect("valid ASCII letters");
//! assert!(ipa.starts_with('ɡ'));
//! ```

use misaki_rs::fallback::{Fallback, FallbackError};

use crate::g2p::Dialect;
use crate::vocab::char_to_token;

/// Sorted modern & developer OOV lexicon using Kokoro-compatible IPA.
const TECH_LEXICON: &[(&str, &str)] = &[
    ("alsa", "ˈælsə"),
    ("clippy", "klˈɪpi"),
    ("cuda", "kˈudə"),
    ("ffmpeg", "ɛfɛfɛmpˈɛɡ"),
    ("gitea", "ɡˈɪti"),
    ("github", "ɡˈɪthʌb"),
    ("gitignore", "ɡˈɪtɪɡnɔɹ"),
    ("gitlab", "ɡˈɪtlæb"),
    ("gitops", "ɡˈɪtɑps"),
    ("graphql", "ɡɹˈæfkjuɛl"),
    ("grpc", "ʤiɑɹpisˈi"),
    ("json", "ʤˈAsən"),
    ("kubectl", "kjˈubkəntɹOl"),
    ("kubernetes", "kubəɹnˈɛtiz"),
    ("localhost", "lˈOkəl hOst"),
    ("macos", "mˈækOɛs"),
    ("nginx", "ˈɛnʤɪnɛks"),
    ("nixos", "nˈɪksOɛs"),
    ("nvme", "ɛnviɛmˈi"),
    ("oauth", "ˈOɔθ"),
    ("onnx", "ˈɑnɪks"),
    ("pipewire", "pˈIpwIəɹ"),
    ("postgre", "pˈOstɡɹɛs"),
    ("postgres", "pˈOstɡɹɛs"),
    ("postgresql", "pˈOstɡɹɛs ɛskjuˈɛl"),
    ("protobuf", "pɹˈOtObʌf"),
    ("readme", "ɹˈidmi"),
    ("regex", "ɹˈɛʤɛks"),
    ("rocm", "ɹˈɑkəm"),
    ("rustacean", "ɹʌstˈAʃən"),
    ("rustfmt", "ɹˈʌstfɔɹmæt"),
    ("serde", "sˈɜɹdi"),
    ("simd", "sˈɪmdi"),
    ("sqlite", "ɛskjuɛlˈIt"),
    ("stderr", "stˈændəɹd ɛɹəɹ"),
    ("stdin", "stˈændəɹd ɪn"),
    ("stdout", "stˈændəɹd Wt"),
    ("tokio", "tˈOkiO"),
    ("toml", "tˈɑməl"),
    ("wasm", "wˈɑzəm"),
    ("wayland", "wˈAlənd"),
    ("webassembly", "wˈɛbəsɛmbli"),
    ("wifi", "wˈIfI"),
    ("yaml", "jˈæməl"),
];

fn lookup_tech_lexicon(word_lower: &str) -> Option<&'static str> {
    TECH_LEXICON
        .binary_search_by_key(&word_lower, |&(k, _)| k)
        .ok()
        .map(|idx| TECH_LEXICON[idx].1)
}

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
    pub fn phonemize_word(self, word: &str) -> Option<String> {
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

    fn phonemize_piece(self, piece: &str) -> Option<String> {
        let trimmed =
            piece.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '\'' && c != '’');
        if trimmed.is_empty() {
            return None;
        }

        // Handle trailing possessive `'s`.
        let (stem, possessive) = trimmed
            .strip_suffix("'s")
            .or_else(|| trimmed.strip_suffix("’s"))
            .or_else(|| trimmed.strip_suffix("'S"))
            .or_else(|| trimmed.strip_suffix("’S"))
            .map_or((trimmed, false), |s| (s, true));

        let alnum: String = stem.chars().filter(char::is_ascii_alphanumeric).collect();
        if alnum.is_empty() {
            return None;
        }

        let lower = alnum.to_ascii_lowercase();
        let mut ipa = lookup_tech_lexicon(&lower).map_or_else(
            || {
                if alnum.bytes().all(|b| b.is_ascii_digit()) {
                    spell_digits(&alnum)
                } else if alnum.bytes().any(|b| b.is_ascii_digit()) {
                    self.phonemize_alnum_mix(&alnum)
                } else if is_consonant_acronym(&alnum) {
                    spell_acronym(&alnum)
                } else {
                    self.phonemize_alpha(&alnum)
                }
            },
            ToOwned::to_owned,
        );

        if ipa.is_empty() {
            return None;
        }

        if possessive {
            ipa.push_str(possessive_suffix(&ipa));
        }

        Some(ipa)
    }

    fn phonemize_alnum_mix(self, s: &str) -> String {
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

    fn phonemize_alpha(self, word: &str) -> String {
        let lower = word.to_ascii_lowercase();
        let chars: Vec<char> = lower.chars().collect();
        if chars.is_empty() {
            return String::new();
        }
        if chars.len() == 1 {
            return letter_name(chars[0], true).to_owned();
        }

        let mut segs: Vec<Segment> = Vec::new();
        let mut i = 0;
        let len = chars.len();
        let mut penult_stress_hint = false;
        let mut final_stress_hint = false;

        while i < len {
            let rem: String = chars[i..].iter().collect();

            if i > 0
                && self.try_match_end_suffix(&rem, &chars, i, &mut segs, &mut penult_stress_hint)
            {
                break;
            }

            let cluster_consumed = self.try_match_cluster(&rem, &chars, i, &mut segs);
            if cluster_consumed > 0 {
                i += cluster_consumed;
                continue;
            }

            let digraph_consumed = self.try_match_vowel_digraph(&rem, &chars, i, &mut segs);
            if digraph_consumed > 0 {
                i += digraph_consumed;
                continue;
            }

            self.push_single_char(&chars, i, &mut segs, &mut final_stress_hint);
            i += 1;
        }

        let vowel_indices: Vec<usize> = segs
            .iter()
            .enumerate()
            .filter_map(|(idx, s)| s.is_vowel.then_some(idx))
            .collect();

        if vowel_indices.is_empty() {
            return spell_acronym(word);
        }

        let stressed_pos = choose_stressed_syllable(
            &lower,
            &vowel_indices,
            penult_stress_hint,
            final_stress_hint,
        );
        let stressed_seg_idx = vowel_indices[stressed_pos];

        // Reduce a plain unstressed short `æ`/`ɑ`/`ɒ` right before the primary stress to `ə`.
        if stressed_pos > 0 {
            let prev_idx = vowel_indices[stressed_pos - 1];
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

    fn try_match_end_suffix(
        self,
        rem: &str,
        chars: &[char],
        i: usize,
        segs: &mut Vec<Segment>,
        penult_hint: &mut bool,
    ) -> bool {
        let schwa_r = if self.dialect == Dialect::EnGb {
            "ə"
        } else {
            "əɹ"
        };
        let has_prior_vowel = segs.iter().any(|s| s.is_vowel);

        match rem {
            "tion" | "cean" | "cian" | "tian" => {
                push_c_v_c(segs, "ʃ", "ə", "n");
                *penult_hint = true;
            }
            "sion" => {
                let onset = if is_ascii_vowel(chars[i - 1]) {
                    "ʒ"
                } else {
                    "ʃ"
                };
                push_c_v_c(segs, onset, "ə", "n");
                *penult_hint = true;
            }
            "cious" | "tious" => {
                push_c_v_c(segs, "ʃ", "ə", "s");
                *penult_hint = true;
            }
            "cial" | "tial" => {
                push_c_v_c(segs, "ʃ", "ə", "l");
                *penult_hint = true;
            }
            "ious" | "eous" => {
                segs.extend([Segment::vowel("iə", false), Segment::cons("s")]);
                *penult_hint = true;
            }
            "ture" => {
                segs.extend([Segment::cons("ʧ"), Segment::vowel(schwa_r, false)]);
                *penult_hint = true;
            }
            "sure" => {
                segs.extend([Segment::cons("ʒ"), Segment::vowel(schwa_r, false)]);
                *penult_hint = true;
            }
            "ology" => {
                segs.extend([
                    Segment::vowel("ɑ", true),
                    Segment::cons("l"),
                    Segment::vowel("ə", false),
                    Segment::cons("ʤ"),
                    Segment::vowel("i", false),
                ]);
            }
            "able" | "ible" => segs.extend([Segment::vowel("ə", false), Segment::cons("bᵊl")]),
            "ment" => push_c_v_c(segs, "m", "ə", "nt"),
            "ness" => push_c_v_c(segs, "n", "ə", "s"),
            "less" => push_c_v_c(segs, "l", "ə", "s"),
            "ing" if has_prior_vowel => {
                segs.extend([Segment::vowel("ɪ", false), Segment::cons("ŋ")]);
            }
            "ity" if has_prior_vowel => {
                segs.extend([
                    Segment::vowel("ɪ", false),
                    Segment::cons("t"),
                    Segment::vowel("i", false),
                ]);
                *penult_hint = true;
            }
            "ia" if has_prior_vowel => {
                segs.push(Segment::vowel("iə", false));
                *penult_hint = true;
            }
            "le" if !is_ascii_vowel(chars[i - 1]) => segs.push(Segment::cons("ᵊl")),
            _ => return false,
        }
        true
    }

    fn try_match_cluster(
        self,
        rem: &str,
        chars: &[char],
        i: usize,
        segs: &mut Vec<Segment>,
    ) -> usize {
        const FIXED_CLUSTERS: &[(&str, &str, bool)] = &[
            ("eigh", "A", true),
            ("augh", "ɔ", true),
            ("igh", "I", true),
            ("tch", "ʧ", false),
            ("dge", "ʤ", false),
            ("sch", "sk", false),
            ("ch", "ʧ", false),
            ("sh", "ʃ", false),
            ("ph", "f", false),
            ("wh", "w", false),
            ("qu", "kw", false),
            ("ck", "k", false),
            ("ng", "ŋ", false),
        ];

        let len = chars.len();
        if rem.starts_with("ough") {
            segs.push(Segment::vowel(self.long_o(), true));
            return 4;
        }
        if rem.starts_with("air") || (rem.starts_with("are") && i + 3 == len) {
            let ipa = if self.dialect == Dialect::EnGb {
                "ɛː"
            } else {
                "ɛɹ"
            };
            segs.push(Segment::vowel(ipa, true));
            return 3;
        }
        if rem.starts_with("ear") || rem.starts_with("eer") {
            let ipa = if self.dialect == Dialect::EnGb {
                "ɪə"
            } else {
                "ɪɹ"
            };
            segs.push(Segment::vowel(ipa, true));
            return 3;
        }
        if i == 0 && (rem.starts_with("kn") || rem.starts_with("gn")) {
            segs.push(Segment::cons("n"));
            return 2;
        }
        if i == 0 && rem.starts_with("wr") {
            segs.push(Segment::cons("ɹ"));
            return 2;
        }
        if i == 0 && rem.starts_with("ps") {
            segs.push(Segment::cons("s"));
            return 2;
        }
        if rem.starts_with("th") {
            let voiced = i > 0
                && i + 2 < len
                && is_ascii_vowel(chars[i - 1])
                && is_ascii_vowel(chars[i + 2]);
            segs.push(Segment::cons(if voiced { "ð" } else { "θ" }));
            return 2;
        }
        if rem == "mb" && i > 0 {
            segs.push(Segment::cons("m"));
            return 2;
        }
        if rem.starts_with("gh") {
            if i == 0 {
                segs.push(Segment::cons("ɡ"));
            }
            return 2;
        }
        if rem.starts_with("gg") {
            segs.push(Segment::cons("ɡ"));
            return 2;
        }
        if (rem.starts_with("gue") || rem.starts_with("gui") || rem.starts_with("guy"))
            && !(i > 0 && chars[i - 1] == 'n')
        {
            segs.push(Segment::cons("ɡ"));
            return 2;
        }
        for &(pat, ipa, is_vowel) in FIXED_CLUSTERS {
            if rem.starts_with(pat) {
                segs.push(if is_vowel {
                    Segment::vowel(ipa, true)
                } else {
                    Segment::cons(ipa)
                });
                return pat.len();
            }
        }
        0
    }

    fn try_match_vowel_digraph(
        self,
        rem: &str,
        chars: &[char],
        i: usize,
        segs: &mut Vec<Segment>,
    ) -> usize {
        let len = chars.len();
        let next_is_non_vowel = chars.get(i + 2).is_none_or(|&c| !is_ascii_vowel(c));

        if rem.starts_with("ar") && next_is_non_vowel {
            segs.push(Segment::vowel(
                if self.dialect == Dialect::EnGb {
                    "ɑː"
                } else {
                    "ɑɹ"
                },
                true,
            ));
            return 2;
        }
        if rem.starts_with("or") && next_is_non_vowel {
            segs.push(Segment::vowel(
                if self.dialect == Dialect::EnGb {
                    "ɔː"
                } else {
                    "ɔɹ"
                },
                true,
            ));
            return 2;
        }
        if (rem.starts_with("er") || rem.starts_with("ir") || rem.starts_with("ur"))
            && next_is_non_vowel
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
            return 2;
        }
        if rem.starts_with("ee") || rem.starts_with("ea") {
            segs.push(Segment::vowel("i", true));
            return 2;
        }
        if rem.starts_with("oo") {
            let short_u = i + 2 < len && matches!(chars[i + 2], 'k' | 'd');
            segs.push(Segment::vowel(if short_u { "ʊ" } else { "u" }, true));
            return 2;
        }
        if rem.starts_with("ai") || rem.starts_with("ay") {
            segs.push(Segment::vowel("A", true));
            return 2;
        }
        if rem.starts_with("oi") || rem.starts_with("oy") {
            segs.push(Segment::vowel("Y", true));
            return 2;
        }
        if rem.starts_with("ou") {
            segs.push(Segment::vowel("W", true));
            return 2;
        }
        if rem.starts_with("ow") {
            let end_o = i + 2 == len;
            segs.push(Segment::vowel(
                if end_o { self.long_o() } else { "W" },
                true,
            ));
            return 2;
        }
        if rem.starts_with("au") || rem.starts_with("aw") {
            segs.push(Segment::vowel("ɔ", true));
            return 2;
        }
        if rem.starts_with("ie") {
            let one_syl_end = i + 2 == len && !segs.iter().any(|s| s.is_vowel);
            segs.push(Segment::vowel(if one_syl_end { "I" } else { "i" }, true));
            return 2;
        }
        if rem.starts_with("ei") || rem.starts_with("ey") {
            let final_ey = rem == "ey" && segs.iter().any(|s| s.is_vowel);
            segs.push(Segment::vowel(if final_ey { "i" } else { "A" }, !final_ey));
            return 2;
        }
        if rem.starts_with("oa") || rem.starts_with("oe") {
            segs.push(Segment::vowel(self.long_o(), true));
            return 2;
        }
        if rem.starts_with("ew") || rem.starts_with("ue") || rem.starts_with("ui") {
            segs.push(Segment::vowel("u", true));
            return 2;
        }
        if rem.starts_with("eu") {
            segs.extend([Segment::cons("j"), Segment::vowel("u", true)]);
            return 2;
        }
        0
    }

    fn push_single_char(
        self,
        chars: &[char],
        i: usize,
        segs: &mut Vec<Segment>,
        final_hint: &mut bool,
    ) {
        let len = chars.len();
        let ch = chars[i];
        let next = chars.get(i + 1).copied();

        if ch == 'e' && i + 1 == len && segs.iter().any(|s| s.is_vowel) {
            return;
        }
        if !is_ascii_vowel(ch) && next == Some(ch) && !matches!(ch, 'c' | 'g') {
            return;
        }

        if is_ascii_vowel(ch) || ch == 'y' {
            self.push_single_vowel_or_y(chars, i, segs, final_hint);
        } else {
            push_single_consonant(chars, i, segs);
        }
    }

    fn push_single_vowel_or_y(
        self,
        chars: &[char],
        i: usize,
        segs: &mut Vec<Segment>,
        final_hint: &mut bool,
    ) {
        let len = chars.len();
        let ch = chars[i];
        let next = chars.get(i + 1).copied();
        let next2 = chars.get(i + 2).copied();

        let has_magic_e = is_ascii_vowel(ch)
            && next.is_some_and(|c| c.is_ascii_alphabetic() && !is_ascii_vowel(c))
            && ((next2 == Some('e') && i + 3 == len)
                || (next2 == Some('e') && chars.get(i + 3) == Some(&'s') && i + 4 == len));

        let before_palatal = i + 2 < len
            && !is_ascii_vowel(chars[i + 1])
            && matches!(
                chars[i + 2..].iter().collect::<String>().as_str(),
                "ia" | "ious" | "eous" | "cean" | "cian" | "tian"
            );

        let long = has_magic_e || before_palatal;
        if has_magic_e && segs.iter().any(|s| s.is_vowel) {
            *final_hint = true;
        }

        match ch {
            'a' => {
                if i + 1 == len && segs.iter().any(|s| s.is_vowel) {
                    segs.push(Segment::vowel("ə", false));
                } else if long {
                    segs.push(Segment::vowel("A", true));
                } else {
                    segs.push(Segment::vowel("æ", false));
                }
            }
            'e' => segs.push(if long {
                Segment::vowel("i", true)
            } else {
                Segment::vowel("ɛ", false)
            }),
            'i' => segs.push(if has_magic_e {
                Segment::vowel("I", true)
            } else {
                Segment::vowel("ɪ", false)
            }),
            'o' => {
                let short_o = if self.dialect == Dialect::EnGb {
                    "ɒ"
                } else {
                    "ɑ"
                };
                segs.push(if i + 1 == len || long {
                    Segment::vowel(self.long_o(), true)
                } else {
                    Segment::vowel(short_o, false)
                });
            }
            'u' => segs.push(if has_magic_e {
                Segment::vowel("u", true)
            } else {
                Segment::vowel("ʌ", false)
            }),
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
            _ => {}
        }
    }

    const fn long_o(self) -> &'static str {
        match self.dialect {
            Dialect::EnUs => "O",
            Dialect::EnGb => "Q",
        }
    }
}

fn push_c_v_c(segs: &mut Vec<Segment>, c1: &'static str, v: &'static str, c2: &'static str) {
    segs.extend([
        Segment::cons(c1),
        Segment::vowel(v, false),
        Segment::cons(c2),
    ]);
}

fn push_single_consonant(chars: &[char], i: usize, segs: &mut Vec<Segment>) {
    let len = chars.len();
    let next = chars.get(i + 1).copied();
    let soft = next.is_some_and(|n| matches!(n, 'e' | 'i' | 'y'));
    let ipa = match chars[i] {
        'b' => "b",
        'c' => {
            if soft {
                "s"
            } else {
                "k"
            }
        }
        'd' => "d",
        'f' => "f",
        'g' => {
            if soft && !is_hard_g_exception(chars, i) {
                "ʤ"
            } else {
                "ɡ"
            }
        }
        'h' => "h",
        'j' => "ʤ",
        'k' | 'q' => "k",
        'l' => "l",
        'm' => "m",
        'n' => "n",
        'p' => "p",
        'r' => "ɹ",
        's' => {
            let voiced = i + 1 == len
                && i > 0
                && (is_ascii_vowel(chars[i - 1])
                    || matches!(chars[i - 1], 'b' | 'd' | 'g' | 'l' | 'm' | 'n' | 'r' | 'v'));
            if voiced { "z" } else { "s" }
        }
        't' => "t",
        'v' => "v",
        'w' => "w",
        'x' => {
            if i == 0 {
                "z"
            } else {
                "ks"
            }
        }
        'z' => "z",
        _ => return,
    };
    segs.push(Segment::cons(ipa));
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
                word: word.to_owned(),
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
    const PREFIXES: &[&str] = &[
        "un", "re", "de", "be", "in", "im", "ex", "dis", "mis", "sub", "pre", "pro", "con", "com",
    ];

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
        let stem_lower = part
            .strip_suffix("'s")
            .or_else(|| part.strip_suffix("’s"))
            .unwrap_or(part)
            .to_ascii_lowercase();
        if lookup_tech_lexicon(&stem_lower).is_some() {
            out.push(part.to_owned());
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
        .filter(char::is_ascii_alphabetic)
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

fn is_hard_g_exception(chars: &[char], i: usize) -> bool {
    const HARD_G_STEMS: &[&str] = &[
        "git", "get", "giv", "gif", "gir", "gear", "geek", "gig", "giz", "gild", "gill", "gilt",
        "gim", "gidd", "gird", "gey", "geck",
    ];
    let tail: String = chars[i..].iter().collect();
    if HARD_G_STEMS.iter().any(|stem| tail.starts_with(stem)) {
        return true;
    }
    // `-nger` / `-rger` / `-ger` at end of stem (e.g., singer, target, tiger, anger, eager)
    i > 0 && matches!(chars[i - 1], 'n' | 'r') && (tail == "ger" || tail == "gers")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tech_lexicon_is_sorted_and_uses_only_valid_vocab() {
        for pair in TECH_LEXICON.windows(2) {
            assert!(
                pair[0].0 < pair[1].0,
                "TECH_LEXICON out of order: {:?} >= {:?}",
                pair[0].0,
                pair[1].0
            );
        }
        for &(word, ipa) in TECH_LEXICON {
            assert!(!ipa.is_empty(), "empty IPA in TECH_LEXICON for {word}");
            assert!(
                ipa.chars().all(|c| char_to_token(c).is_some()),
                "invalid Kokoro token in TECH_LEXICON '{ipa}' for '{word}'"
            );
        }
    }

    #[test]
    fn hard_g_and_tech_words_pronounce_naturally() {
        let fb = EnglishOovFallback::new(Dialect::EnUs);

        assert_eq!(fb.phonemize("github").unwrap(), "ɡˈɪthʌb");
        assert_eq!(fb.phonemize("GitHub").unwrap(), "ɡˈɪthʌb");
        assert!(fb.phonemize("gitfoo").unwrap().starts_with('ɡ'));
        assert!(fb.phonemize("logger").unwrap().contains('ɡ'));
        assert!(!fb.phonemize("logger").unwrap().contains('ʤ'));
        assert!(fb.phonemize("debugger").unwrap().contains('ɡ'));
        assert!(!fb.phonemize("debugger").unwrap().contains('ʤ'));
        assert!(fb.phonemize("guild").unwrap().starts_with('ɡ'));
        assert!(fb.phonemize("guest").unwrap().starts_with('ɡ'));
        assert_eq!(fb.phonemize("ONNX").unwrap(), "ˈɑnɪks");
        assert_eq!(fb.phonemize("Nginx").unwrap(), "ˈɛnʤɪnɛks");
        assert_eq!(fb.phonemize("Tokio").unwrap(), "tˈOkiO");
        assert_eq!(fb.phonemize("Serde").unwrap(), "sˈɜɹdi");
    }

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
