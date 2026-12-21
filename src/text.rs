//! Pure-Rust text normalization, prosody-aware chunking, and incremental stream buffering.
//!
//! [`DefaultNormalizer`] cleans markdown while protecting `[pause:...]` and `[word](/ipa/)`
//! directives, expands URLs/emails, normalizes dates, times, units, and numeric ranges, and
//! applies case-insensitive word overrides. [`chunk_text`] splits normalized text along paragraph,
//! sentence, clause, and explicit pause boundaries, while [`TextStreamBuffer`] incrementally
//! buffers streamed LLM token deltas until safe spoken boundaries arrive.
//!
//! # Example
//!
//! ```
//! use cadenzia::{DefaultNormalizer, TextNormalizer, TextStreamBuffer};
//!
//! let norm = DefaultNormalizer::new();
//! assert_eq!(
//!     norm.normalize("Released **2026-12-02** at 9:00 AM!"),
//!     "Released December 2nd, 2026 at 9 A.M.!"
//! );
//!
//! let mut buf = TextStreamBuffer::new();
//! assert!(buf.push("Dr. Smith ").is_empty());
//! assert_eq!(buf.push("arrived. Tail"), vec!["Dr. Smith arrived."]);
//! assert_eq!(buf.flush(), Some("Tail".into()));
//! ```

use std::collections::HashMap;

/// Default maximum character length per synthesized chunk so phoneme sequences
/// stay comfortably below Kokoro's 510-token context limit.
pub const DEFAULT_MAX_CHUNK_CHARS: usize = 220;

/// Maximum duration accepted by an inline `[pause:...]` directive (10 seconds).
const MAX_CUSTOM_PAUSE_MS: u32 = 10_000;

/// Extension point for normalizing raw input text before phonemization.
pub trait TextNormalizer: Send + Sync {
    /// Transforms raw input text into clean spoken-form text.
    fn normalize(&self, text: &str) -> String;
}

/// Default English-oriented text normalizer.
///
/// Cleans markdown and typography, expands URLs, emails, dates, times,
/// scientific/tech units, numeric ranges, and abbreviations, while preserving
/// inline `[pause:400ms]` directives and `[word](/ipa/)` phoneme overrides.
#[derive(Debug, Clone)]
pub struct DefaultNormalizer {
    overrides: HashMap<String, String>,
    strip_markdown: bool,
}

impl DefaultNormalizer {
    /// Creates a new normalizer with default rules (including markdown cleanup).
    #[must_use]
    pub fn new() -> Self {
        Self {
            overrides: HashMap::new(),
            strip_markdown: true,
        }
    }

    /// Enables or disables markdown stripping (enabled by default).
    #[must_use]
    pub const fn strip_markdown(mut self, enabled: bool) -> Self {
        self.strip_markdown = enabled;
        self
    }

    /// Adds a case-insensitive whole-word replacement applied during normalization.
    ///
    /// Useful for brand names, acronyms, or jargon (e.g. `"kubectl"` -> `"kube control"`).
    #[must_use]
    pub fn with_override(
        mut self,
        word: impl Into<String>,
        replacement: impl Into<String>,
    ) -> Self {
        self.add_override(word, replacement);
        self
    }

    /// Registers a case-insensitive whole-word replacement.
    pub fn add_override(&mut self, word: impl Into<String>, replacement: impl Into<String>) {
        self.overrides
            .insert(word.into().to_lowercase(), replacement.into());
    }
}

impl Default for DefaultNormalizer {
    fn default() -> Self {
        Self::new()
    }
}

impl TextNormalizer for DefaultNormalizer {
    fn normalize(&self, text: &str) -> String {
        let s = if self.strip_markdown {
            clean_markdown(text)
        } else {
            text.to_owned()
        };

        let (s, protected) = protect_directives(&s);

        // Expand URLs and emails before typography/date/unit passes touch dots or slashes.
        let s = expand_urls_and_emails(&s);
        let s = normalize_typography(&s);
        let s = expand_dates(&s);
        let s = expand_times(&s);
        let s = expand_units(&s);
        let s = expand_numeric_ranges(&s);
        let s = s.replace('–', "—");
        let s = expand_percentages(&s);
        let s = expand_standalone_ampersand(&s);
        let s = expand_latin_abbreviations(&s);

        let s = if self.overrides.is_empty() {
            s
        } else {
            apply_word_overrides(&s, &self.overrides)
        };

        restore_directives(&s, &protected)
    }
}

/// Natural pause category appended after a synthesized chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PauseKind {
    /// No artificial silence added beyond the model's natural decay.
    #[default]
    None,
    /// Brief breath pause after a comma, semicolon, colon, or em-dash.
    Clause,
    /// Standard pause after a sentence boundary.
    Sentence,
    /// Longer pause between paragraphs.
    Paragraph,
    /// Explicit inline pause specified via `[pause:400ms]` or `[pause:0.5s]`.
    Custom(u32),
}

impl PauseKind {
    /// Returns the base pause duration in milliseconds (at `pause_scale = 1.0`).
    #[must_use]
    pub const fn base_millis(self) -> f32 {
        match self {
            Self::None => 0.0,
            Self::Clause => 120.0,
            Self::Sentence => 280.0,
            Self::Paragraph => 520.0,
            Self::Custom(ms) => ms as f32,
        }
    }

    /// Returns the effective pause duration in milliseconds.
    ///
    /// Automatic pauses (`Clause`, `Sentence`, `Paragraph`) are scaled by `pause_scale`;
    /// explicit [`PauseKind::Custom`] pauses are honored verbatim.
    #[must_use]
    pub fn effective_millis(self, pause_scale: f32) -> f32 {
        match self {
            Self::Custom(ms) => ms as f32,
            other => other.base_millis() * pause_scale,
        }
    }
}

/// A speakable unit produced by [`chunk_text`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextChunk {
    /// Normalized text for this chunk.
    pub text: String,
    /// Natural pause expected after this chunk.
    pub trailing_pause: PauseKind,
}

/// Splits text into speakable chunks bounded by `max_chars`, preserving
/// paragraph, sentence, clause, and inline `[pause:...]` boundaries.
#[must_use]
pub fn chunk_text(text: &str, max_chars: usize) -> Vec<TextChunk> {
    let max_chars = max_chars.max(40);
    let mut chunks = Vec::new();

    let paragraphs = split_paragraphs(text);
    let total_paragraphs = paragraphs.len();

    for (p_idx, para) in paragraphs.into_iter().enumerate() {
        let is_last_para = p_idx + 1 == total_paragraphs;
        let segments = split_pause_directives(&para);
        let total_segments = segments.len();

        for (seg_idx, (seg_text, custom_ms)) in segments.into_iter().enumerate() {
            let trimmed = seg_text.trim();
            if trimmed.is_empty() {
                continue;
            }
            let is_last_segment = seg_idx + 1 == total_segments;
            let chunk_start = chunks.len();

            let sentences = split_sentences(trimmed);
            let total_sentences = sentences.len();

            for (s_idx, sentence) in sentences.into_iter().enumerate() {
                let is_last_sentence = s_idx + 1 == total_sentences;
                let end_pause = if is_last_sentence {
                    custom_ms.map_or_else(
                        || {
                            if is_last_segment && !is_last_para {
                                PauseKind::Paragraph
                            } else {
                                PauseKind::None
                            }
                        },
                        PauseKind::Custom,
                    )
                } else {
                    PauseKind::Sentence
                };

                if sentence.chars().count() <= max_chars {
                    chunks.push(TextChunk {
                        text: sentence,
                        trailing_pause: end_pause,
                    });
                } else {
                    split_long_sentence(&sentence, max_chars, end_pause, &mut chunks);
                }
            }

            // Ensure an explicit custom pause attaches to the last produced chunk even if
            // trailing punctuation was stripped or empty sentence edge cases occurred.
            if let Some(ms) = custom_ms
                && chunks.len() > chunk_start
                && let Some(last) = chunks.last_mut()
            {
                last.trailing_pause = PauseKind::Custom(ms);
            }
        }
    }

    chunks
}

fn split_pause_directives(paragraph: &str) -> Vec<(String, Option<u32>)> {
    let mut out = Vec::new();
    let mut last_end = 0;
    let mut i = 0;

    while let Some(ch) = paragraph[i..].chars().next() {
        if ch == '['
            && let Some(close_rel) = paragraph[i..].find(']')
        {
            let close = i + close_rel;
            let inner = &paragraph[i + 1..close];
            if let Some(ms) = parse_pause_directive(inner) {
                let before = paragraph[last_end..i].trim();
                if !before.is_empty() {
                    out.push((before.to_owned(), Some(ms)));
                }
                last_end = close + 1;
                i = last_end;
                continue;
            }
        }
        i += ch.len_utf8();
    }

    let tail = paragraph[last_end..].trim();
    if !tail.is_empty() {
        out.push((tail.to_owned(), None));
    }
    out
}

fn parse_pause_directive(inner: &str) -> Option<u32> {
    let trimmed = inner.trim();
    let (prefix, val_part) = trimmed.split_once(':')?;
    if !prefix.trim().eq_ignore_ascii_case("pause") {
        return None;
    }

    let val_lower = val_part.trim().to_ascii_lowercase();
    let ms_f = if let Some(num_str) = val_lower.strip_suffix("ms") {
        num_str.trim().parse::<f32>().ok()?
    } else {
        let num_str = val_lower.strip_suffix('s')?;
        num_str.trim().parse::<f32>().ok()? * 1000.0
    };

    if !ms_f.is_finite() || ms_f < 0.0 {
        return None;
    }
    Some((ms_f.round() as u32).min(MAX_CUSTOM_PAUSE_MS))
}

fn protect_directives(input: &str) -> (String, Vec<String>) {
    let mut out = String::with_capacity(input.len());
    let mut saved = Vec::new();
    let mut i = 0;

    while let Some(ch) = input[i..].chars().next() {
        if ch == '['
            && let Some(close_bracket_rel) = input[i + 1..].find(']')
        {
            let close_bracket = i + 1 + close_bracket_rel;
            let inner = &input[i + 1..close_bracket];
            if parse_pause_directive(inner).is_some() {
                let idx = saved.len();
                saved.push(input[i..=close_bracket].to_owned());
                push_pua_marker(&mut out, idx);
                i = close_bracket + 1;
                continue;
            }
            if input[close_bracket + 1..].starts_with('(')
                && let Some(close_paren_rel) = input[close_bracket + 2..].find(')')
            {
                let close_paren = close_bracket + 2 + close_paren_rel;
                let target = &input[close_bracket + 2..close_paren];
                if target.len() > 1 && target.starts_with('/') && target.ends_with('/') {
                    let idx = saved.len();
                    saved.push(input[i..=close_paren].to_owned());
                    push_pua_marker(&mut out, idx);
                    i = close_paren + 1;
                    continue;
                }
            }
        }
        out.push(ch);
        i += ch.len_utf8();
    }

    (out, saved)
}

fn push_pua_marker(out: &mut String, mut idx: usize) {
    out.push('\u{E010}');
    if idx == 0 {
        out.push('\u{E000}');
    } else {
        let mut digits = [0_u32; 8];
        let mut n = 0;
        while idx > 0 {
            digits[n] = (idx & 0xF) as u32;
            idx >>= 4;
            n += 1;
        }
        for d in digits[..n].iter().rev() {
            if let Some(ch) = char::from_u32(0xE000 + d) {
                out.push(ch);
            }
        }
    }
    out.push('\u{E011}');
}

fn restore_directives(input: &str, saved: &[String]) -> String {
    if saved.is_empty() {
        return input.to_owned();
    }
    let mut out = String::with_capacity(input.len() + saved.len() * 16);
    let mut chars = input.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{E010}' {
            let mut idx = 0_usize;
            let mut valid = false;
            while let Some(&next) = chars.peek() {
                if next == '\u{E011}' {
                    chars.next();
                    valid = true;
                    break;
                }
                let code = next as u32;
                if (0xE000..=0xE00F).contains(&code) {
                    idx = (idx << 4) | (code - 0xE000) as usize;
                    chars.next();
                } else {
                    break;
                }
            }
            if valid && let Some(orig) = saved.get(idx) {
                out.push_str(orig);
                continue;
            }
        }
        out.push(c);
    }
    out
}

// ---------------------------------------------------------------------------
// Markdown cleanup
// ---------------------------------------------------------------------------

fn clean_markdown(text: &str) -> String {
    let mut lines_out = Vec::new();
    let mut in_fence = false;

    for raw_line in text.lines() {
        let trimmed = raw_line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            lines_out.push(raw_line.to_owned());
            continue;
        }

        if is_horizontal_rule(trimmed) {
            lines_out.push(String::new());
            continue;
        }

        let mut line = strip_markdown_line_prefix(trimmed);
        line = strip_markdown_links_and_images(&line);
        line = strip_inline_backticks(&line);
        line = strip_markdown_emphasis(&line);
        lines_out.push(line);
    }

    lines_out.join("\n")
}

fn is_horizontal_rule(trimmed: &str) -> bool {
    if trimmed.len() < 3 {
        return false;
    }
    let non_ws: Vec<char> = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    non_ws.len() >= 3
        && matches!(non_ws[0], '-' | '*' | '_')
        && non_ws.iter().all(|&c| c == non_ws[0])
}

fn strip_markdown_line_prefix(trimmed: &str) -> String {
    // Strip ATX headings `# `, `## `, ...
    let hashes = trimmed.chars().take_while(|&c| c == '#').count();
    if (1..=6).contains(&hashes) {
        let rest = trimmed[hashes..].trim();
        if rest.is_empty() {
            return String::new();
        }
        let has_terminal = rest.ends_with(['.', '!', '?', '…', ':', ';']);
        return if has_terminal {
            rest.to_owned()
        } else {
            format!("{rest}.")
        };
    }

    // Strip blockquote `> ` markers (possibly nested)
    let mut s = trimmed;
    while let Some(after) = s.strip_prefix('>') {
        s = after.trim_start();
    }

    // Strip unordered list prefixes `- `, `* `, `+ `, `• `
    for marker in ["- ", "* ", "+ ", "• "] {
        if let Some(rest) = s.strip_prefix(marker) {
            return rest.trim_start().to_owned();
        }
    }

    s.to_owned()
}

fn strip_markdown_links_and_images(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0;

    while let Some(ch) = input[i..].chars().next() {
        let rest = &input[i..];
        let is_image = rest.starts_with("![");
        let bracket_start = if is_image {
            Some(i + 1)
        } else if ch == '[' {
            Some(i)
        } else {
            None
        };

        if let Some(b_start) = bracket_start
            && let Some(close_bracket_rel) = input[b_start + 1..].find(']')
        {
            let close_bracket = b_start + 1 + close_bracket_rel;
            let label = &input[b_start + 1..close_bracket];

            // Preserve `[pause:...]` directives untouched.
            if !is_image && parse_pause_directive(label).is_some() {
                out.push_str(&input[i..=close_bracket]);
                i = close_bracket + 1;
                continue;
            }

            if input[close_bracket + 1..].starts_with('(')
                && let Some(close_paren_rel) = input[close_bracket + 2..].find(')')
            {
                let close_paren = close_bracket + 2 + close_paren_rel;
                let target = &input[close_bracket + 2..close_paren];

                // Preserve Misaki inline IPA/feature links like `[word](/ipa/)`.
                let is_ipa_link = !is_image
                    && target.len() > 1
                    && target.starts_with('/')
                    && target.ends_with('/');
                if is_ipa_link {
                    out.push_str(&input[i..=close_paren]);
                } else {
                    out.push_str(label);
                }
                i = close_paren + 1;
                continue;
            }
        }

        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn strip_inline_backticks(input: &str) -> String {
    input.replace('`', "")
}

fn strip_markdown_emphasis(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        let ch = chars[i];
        // Strip `~~`, `***`, `**`, `*` unconditionally as markdown emphasis markers.
        if ch == '~' && i + 1 < chars.len() && chars[i + 1] == '~' {
            i += 2;
            continue;
        }
        if ch == '*' {
            i += 1;
            continue;
        }
        // Strip `_` only at non-alphanumeric boundaries so `snake_case` stays intact.
        if ch == '_' {
            let prev_alnum = i > 0 && chars[i - 1].is_alphanumeric();
            let next_alnum = i + 1 < chars.len() && chars[i + 1].is_alphanumeric();
            if !(prev_alnum && next_alnum) {
                i += 1;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }

    out
}

// ---------------------------------------------------------------------------
// URLs & Emails
// ---------------------------------------------------------------------------

fn expand_urls_and_emails(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut i = 0;

    while let Some(ch) = input[i..].chars().next() {
        if ch.is_whitespace() {
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }

        let start = i;
        while let Some(c) = input[i..].chars().next() {
            if c.is_whitespace() {
                break;
            }
            i += c.len_utf8();
        }
        let token = &input[start..i];
        out.push_str(&rewrite_url_or_email_token(token));
    }

    out
}

fn rewrite_url_or_email_token(token: &str) -> String {
    let lead_len = token
        .char_indices()
        .find(|&(_, c)| !matches!(c, '(' | '[' | '"' | '“' | '\'' | '‘'))
        .map_or(token.len(), |(idx, _)| idx);
    let prefix = &token[..lead_len];
    let rest = &token[lead_len..];

    let trail_start = rest
        .char_indices()
        .rev()
        .take_while(|&(_, c)| {
            matches!(
                c,
                '.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '"' | '”' | '\'' | '’'
            )
        })
        .last()
        .map_or(rest.len(), |(idx, _)| idx);
    let core = &rest[..trail_start];
    let suffix = &rest[trail_start..];

    let core_lower = core.to_ascii_lowercase();
    if core_lower.starts_with("http://")
        || core_lower.starts_with("https://")
        || core_lower.starts_with("www.")
    {
        return format!("{prefix}{}{suffix}", format_spoken_url(core));
    }

    if let Some((local, domain)) = core.split_once('@')
        && !local.is_empty()
        && !local.contains('@')
        && domain.contains('.')
        && domain
            .rsplit('.')
            .next()
            .is_some_and(|tld| tld.len() >= 2 && tld.chars().all(|c| c.is_ascii_alphabetic()))
    {
        let spoken_domain = domain.replace('.', " dot ");
        return format!("{prefix}{local} at {spoken_domain}{suffix}");
    }

    token.to_owned()
}

fn format_spoken_url(core: &str) -> String {
    let stripped = core
        .strip_prefix("https://")
        .or_else(|| core.strip_prefix("HTTPS://"))
        .or_else(|| core.strip_prefix("http://"))
        .or_else(|| core.strip_prefix("HTTP://"))
        .unwrap_or(core);
    let stripped = stripped
        .strip_prefix("www.")
        .or_else(|| stripped.strip_prefix("WWW."))
        .unwrap_or(stripped);

    // Drop query string and fragment to avoid reading tracking tokens aloud.
    let without_query = stripped.split(['?', '#']).next().unwrap_or(stripped);
    let mut segments = without_query.split('/');
    let host_raw = segments.next().unwrap_or("");
    let host = if let Some((h, port)) = host_raw.split_once(':')
        && !port.is_empty()
        && port.chars().all(|c| c.is_ascii_digit())
    {
        format!("{} colon {port}", h.replace('.', " dot "))
    } else {
        host_raw.replace('.', " dot ")
    };

    let mut out = host;
    let path_parts: Vec<&str> = segments.filter(|s| !s.is_empty()).take(2).collect();
    for part in path_parts {
        out.push_str(" slash ");
        out.push_str(&part.replace('.', " dot "));
    }
    out
}

// ---------------------------------------------------------------------------
// Typography
// ---------------------------------------------------------------------------

fn normalize_typography(text: &str) -> String {
    let mut s = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '’' | '‘' => s.push('\''),
            '“' | '”' => s.push('"'),
            '\u{00A0}' | '\t' => s.push(' '),
            '.' => {
                if chars.peek() == Some(&'.') {
                    let mut count = 1;
                    while chars.peek() == Some(&'.') {
                        chars.next();
                        count += 1;
                    }
                    if count >= 3 {
                        s.push('…');
                    } else {
                        for _ in 0..count {
                            s.push('.');
                        }
                    }
                } else {
                    s.push('.');
                }
            }
            '-' if chars.peek() == Some(&'-') => {
                while chars.peek() == Some(&'-') {
                    chars.next();
                }
                s.push('—');
            }
            _ => s.push(c),
        }
    }
    s
}

// ---------------------------------------------------------------------------
// Dates
// ---------------------------------------------------------------------------

fn expand_dates(input: &str) -> String {
    let s = expand_iso_and_slash_dates(input);
    expand_named_month_dates(&s)
}

fn expand_iso_and_slash_dates(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len() + 16);
    let mut i = 0;

    while i < bytes.len() {
        let prev_alnum = i > 0 && bytes[i - 1].is_ascii_alphanumeric();
        if !prev_alnum && bytes[i].is_ascii_digit() {
            // Try ISO `YYYY-MM-DD`.
            if i + 10 <= bytes.len()
                && bytes[i + 4] == b'-'
                && bytes[i + 7] == b'-'
                && bytes[i..i + 4].iter().all(u8::is_ascii_digit)
                && bytes[i + 5..i + 7].iter().all(u8::is_ascii_digit)
                && bytes[i + 8..i + 10].iter().all(u8::is_ascii_digit)
                && (i + 10 == bytes.len()
                    || (!bytes[i + 10].is_ascii_alphanumeric() && bytes[i + 10] != b'-'))
                && let (Ok(y), Ok(m), Ok(d)) = (
                    input[i..i + 4].parse::<u32>(),
                    input[i + 5..i + 7].parse::<u32>(),
                    input[i + 8..i + 10].parse::<u32>(),
                )
                && let Some(formatted) = format_date(m, d, y)
            {
                out.push_str(&formatted);
                i += 10;
                continue;
            }

            // Try `MM/DD/YYYY` (1-2 digit month, 1-2 digit day, 4 digit year).
            if let Some((consumed, formatted)) = try_parse_slash_date(&input[i..]) {
                out.push_str(&formatted);
                i += consumed;
                continue;
            }
        }

        let Some(ch) = input[i..].chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn try_parse_slash_date(slice: &str) -> Option<(usize, String)> {
    let bytes = slice.as_bytes();
    let m_end = bytes
        .iter()
        .take(2)
        .take_while(|b| b.is_ascii_digit())
        .count();
    if m_end == 0 || bytes.get(m_end) != Some(&b'/') {
        return None;
    }
    let d_start = m_end + 1;
    let d_len = bytes[d_start..]
        .iter()
        .take(2)
        .take_while(|b| b.is_ascii_digit())
        .count();
    if d_len == 0 || bytes.get(d_start + d_len) != Some(&b'/') {
        return None;
    }
    let y_start = d_start + d_len + 1;
    if y_start + 4 > bytes.len() || !bytes[y_start..y_start + 4].iter().all(u8::is_ascii_digit) {
        return None;
    }
    let end = y_start + 4;
    if end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'/') {
        return None;
    }

    let m: u32 = slice[..m_end].parse().ok()?;
    let d: u32 = slice[d_start..d_start + d_len].parse().ok()?;
    let y: u32 = slice[y_start..end].parse().ok()?;
    format_date(m, d, y).map(|s| (end, s))
}

fn format_date(month: u32, day: u32, year: u32) -> Option<String> {
    if !(1900..=2100).contains(&year) || !(1..=31).contains(&day) {
        return None;
    }
    let month_name = match month {
        1 => "January",
        2 => "February",
        3 => "March",
        4 => "April",
        5 => "May",
        6 => "June",
        7 => "July",
        8 => "August",
        9 => "September",
        10 => "October",
        11 => "November",
        12 => "December",
        _ => return None,
    };
    Some(format!("{month_name} {}, {year}", ordinal_day(day)))
}

fn expand_named_month_dates(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    let mut i = 0;

    while let Some(ch) = input[i..].chars().next() {
        let prev_alnum = i > 0
            && input[..i]
                .chars()
                .next_back()
                .is_some_and(char::is_alphanumeric);
        if !prev_alnum && let Some((consumed, expanded)) = try_match_month_day(&input[i..]) {
            out.push_str(&expanded);
            i += consumed;
            continue;
        }
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn try_match_month_day(slice: &str) -> Option<(usize, String)> {
    const MONTHS: &[(&str, &str)] = &[
        ("January", "January"),
        ("February", "February"),
        ("March", "March"),
        ("April", "April"),
        ("June", "June"),
        ("July", "July"),
        ("August", "August"),
        ("September", "September"),
        ("October", "October"),
        ("November", "November"),
        ("December", "December"),
        ("Sept.", "September"),
        ("Sept", "September"),
        ("Jan.", "January"),
        ("Feb.", "February"),
        ("Mar.", "March"),
        ("Apr.", "April"),
        ("Aug.", "August"),
        ("Sep.", "September"),
        ("Oct.", "October"),
        ("Nov.", "November"),
        ("Dec.", "December"),
        ("Jan", "January"),
        ("Feb", "February"),
        ("Mar", "March"),
        ("Apr", "April"),
        ("May", "May"),
        ("Jun", "June"),
        ("Jul", "July"),
        ("Aug", "August"),
        ("Sep", "September"),
        ("Oct", "October"),
        ("Nov", "November"),
        ("Dec", "December"),
    ];

    for &(pat, full_month) in MONTHS {
        if let Some(after_month) = slice.strip_prefix(pat) {
            if !after_month.starts_with(' ') {
                continue;
            }
            let after_space = &after_month[1..];
            let day_len = after_space
                .bytes()
                .take(2)
                .take_while(u8::is_ascii_digit)
                .count();
            if day_len == 0 {
                continue;
            }
            let after_day = &after_space[day_len..];
            // Skip if followed by `:` (time) or `.` + digit (decimal like `May 2.5`),
            // while still expanding dates at sentence end like `Dec 2.`.
            let after_bytes = after_day.as_bytes();
            let next_byte = after_bytes.first().copied();
            let is_decimal =
                next_byte == Some(b'.') && after_bytes.get(1).is_some_and(u8::is_ascii_digit);
            if next_byte == Some(b':') || is_decimal {
                continue;
            }
            // Compared as bytes: the character after the day may be several bytes long ('…',
            // '–', '→', 'é'), and a `str` slice at byte 2 inside it would panic.
            let already_ordinal = ["st", "nd", "rd", "th"].iter().any(|suf| {
                after_bytes
                    .get(..2)
                    .is_some_and(|b| b.eq_ignore_ascii_case(suf.as_bytes()))
                    && after_bytes
                        .get(2)
                        .is_none_or(|b| !b.is_ascii_alphanumeric())
            });
            if already_ordinal {
                let consumed = pat.len() + 1 + day_len;
                return Some((
                    consumed,
                    format!("{full_month} {}", &after_space[..day_len]),
                ));
            }
            if next_byte.is_some_and(|b| b.is_ascii_alphanumeric()) {
                continue;
            }
            let day: u32 = after_space[..day_len].parse().ok()?;
            if !(1..=31).contains(&day) {
                continue;
            }
            let consumed = pat.len() + 1 + day_len;
            return Some((consumed, format!("{full_month} {}", ordinal_day(day))));
        }
    }

    None
}

fn ordinal_day(day: u32) -> String {
    let suffix = if (11..=13).contains(&(day % 100)) {
        "th"
    } else {
        match day % 10 {
            1 => "st",
            2 => "nd",
            3 => "rd",
            _ => "th",
        }
    };
    format!("{day}{suffix}")
}

// ---------------------------------------------------------------------------
// Times
// ---------------------------------------------------------------------------

fn expand_times(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len() + 16);
    let mut i = 0;

    while let Some(ch) = input[i..].chars().next() {
        let prev_alnum = i > 0 && bytes[i - 1].is_ascii_alphanumeric();
        if !prev_alnum
            && bytes[i].is_ascii_digit()
            && let Some((consumed, spoken)) = try_parse_time(&input[i..])
        {
            out.push_str(&spoken);
            i += consumed;
            continue;
        }
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn try_parse_time(slice: &str) -> Option<(usize, String)> {
    let bytes = slice.as_bytes();
    let h_len = bytes
        .iter()
        .take(2)
        .take_while(|b| b.is_ascii_digit())
        .count();
    if h_len == 0 || bytes.get(h_len) != Some(&b':') {
        return None;
    }
    let m_start = h_len + 1;
    if m_start + 2 > bytes.len()
        || !bytes[m_start].is_ascii_digit()
        || !bytes[m_start + 1].is_ascii_digit()
    {
        return None;
    }
    let after_min_idx = m_start + 2;
    if bytes
        .get(after_min_idx)
        .is_some_and(|b| b.is_ascii_digit() || *b == b':')
    {
        return None;
    }

    let hour: u32 = slice[..h_len].parse().ok()?;
    let min: u32 = slice[m_start..after_min_idx].parse().ok()?;
    if min >= 60 {
        return None;
    }

    let rest = &slice[after_min_idx..];
    let rest_trimmed_offset = usize::from(rest.starts_with(' '));
    let meridiem_slice = &rest[rest_trimmed_offset..];

    if let Some((mer_len, is_pm)) = parse_meridiem(meridiem_slice) {
        if !(1..=12).contains(&hour) {
            return None;
        }
        let mer = if is_pm { "P.M." } else { "A.M." };
        let spoken = match min {
            0 => format!("{hour} {mer}"),
            1..=9 => format!("{hour} oh {min} {mer}"),
            _ => format!("{hour} {min} {mer}"),
        };
        return Some((after_min_idx + rest_trimmed_offset + mer_len, spoken));
    }

    // 24-hour time `HH:MM` (require valid hour 0..=23 and boundary after MM).
    if bytes
        .get(after_min_idx)
        .is_some_and(u8::is_ascii_alphabetic)
    {
        return None;
    }
    if hour > 23 {
        return None;
    }
    // Avoid hijacking ratios like `1:20` where single-digit hour has no leading 0 and no AM/PM?
    // Keep 2-digit hours (e.g. `14:30`, `08:05`) or `0:MM`..`23:MM`.
    if h_len == 2 {
        let spoken = match min {
            0 => format!("{hour} hundred"),
            1..=9 => format!("{hour} oh {min}"),
            _ => format!("{hour} {min}"),
        };
        return Some((after_min_idx, spoken));
    }

    None
}

fn parse_meridiem(s: &str) -> Option<(usize, bool)> {
    const PATS: &[(&str, bool)] = &[("a.m.", false), ("p.m.", true), ("am", false), ("pm", true)];
    let lower = s.to_ascii_lowercase();
    for &(pat, is_pm) in PATS {
        if lower.starts_with(pat) {
            let after = s.as_bytes().get(pat.len()).copied();
            if after.is_none_or(|b| !b.is_ascii_alphanumeric()) {
                return Some((pat.len(), is_pm));
            }
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Units, temperatures & decibels
// ---------------------------------------------------------------------------

struct UnitSpec {
    suffix: &'static str,
    singular: &'static str,
    plural: &'static str,
    allow_space: bool,
    allow_sign: bool,
}

const UNITS: &[UnitSpec] = &[
    // Longest suffixes first so `kHz` matches before `Hz`, `Gbps` before `GB`, etc.
    UnitSpec {
        suffix: "dBFS",
        singular: "decibel full scale",
        plural: "decibels full scale",
        allow_space: true,
        allow_sign: true,
    },
    UnitSpec {
        suffix: "kbps",
        singular: "kilobit per second",
        plural: "kilobits per second",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "Mbps",
        singular: "megabit per second",
        plural: "megabits per second",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "Gbps",
        singular: "gigabit per second",
        plural: "gigabits per second",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "kHz",
        singular: "kilohertz",
        plural: "kilohertz",
        allow_space: true,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "MHz",
        singular: "megahertz",
        plural: "megahertz",
        allow_space: true,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "GHz",
        singular: "gigahertz",
        plural: "gigahertz",
        allow_space: true,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "mph",
        singular: "mile per hour",
        plural: "miles per hour",
        allow_space: true,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "Hz",
        singular: "hertz",
        plural: "hertz",
        allow_space: true,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "dB",
        singular: "decibel",
        plural: "decibels",
        allow_space: true,
        allow_sign: true,
    },
    UnitSpec {
        suffix: "KB",
        singular: "kilobyte",
        plural: "kilobytes",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "MB",
        singular: "megabyte",
        plural: "megabytes",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "GB",
        singular: "gigabyte",
        plural: "gigabytes",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "TB",
        singular: "terabyte",
        plural: "terabytes",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "ns",
        singular: "nanosecond",
        plural: "nanoseconds",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "us",
        singular: "microsecond",
        plural: "microseconds",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "µs",
        singular: "microsecond",
        plural: "microseconds",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "ms",
        singular: "millisecond",
        plural: "milliseconds",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "mm",
        singular: "millimeter",
        plural: "millimeters",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "cm",
        singular: "centimeter",
        plural: "centimeters",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "km",
        singular: "kilometer",
        plural: "kilometers",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "ft",
        singular: "foot",
        plural: "feet",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "mg",
        singular: "milligram",
        plural: "milligrams",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "kg",
        singular: "kilogram",
        plural: "kilograms",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "ml",
        singular: "milliliter",
        plural: "milliliters",
        allow_space: false,
        allow_sign: false,
    },
    UnitSpec {
        suffix: "°F",
        singular: "degree Fahrenheit",
        plural: "degrees Fahrenheit",
        allow_space: true,
        allow_sign: true,
    },
    UnitSpec {
        suffix: "°C",
        singular: "degree Celsius",
        plural: "degrees Celsius",
        allow_space: true,
        allow_sign: true,
    },
    UnitSpec {
        suffix: "°",
        singular: "degree",
        plural: "degrees",
        allow_space: true,
        allow_sign: true,
    },
];

fn expand_units(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 32);
    let mut i = 0;

    while let Some(ch) = input[i..].chars().next() {
        let prev = input[..i].chars().next_back();
        let can_start = prev.is_none_or(|c| !c.is_alphanumeric());
        if can_start && let Some((consumed, spoken)) = try_match_unit(&input[i..]) {
            out.push_str(&spoken);
            i += consumed;
            continue;
        }
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn try_match_unit(slice: &str) -> Option<(usize, String)> {
    let bytes = slice.as_bytes();
    let (sign_str, num_start) = match bytes.first() {
        Some(b'-') => ("minus ", 1),
        Some(b'+') => ("plus ", 1),
        _ => ("", 0),
    };

    let num_len = scan_number(&slice[num_start..]);
    if num_len == 0 {
        return None;
    }
    let num_str = &slice[num_start..num_start + num_len];
    let after_num_idx = num_start + num_len;
    let rest = &slice[after_num_idx..];

    let (space_len, unit_slice) = rest
        .strip_prefix(' ')
        .map_or((0, rest), |after_sp| (1, after_sp));

    for spec in UNITS {
        if space_len > 0 && !spec.allow_space {
            continue;
        }
        if !sign_str.is_empty() && !spec.allow_sign {
            continue;
        }
        if let Some(after_unit) = unit_slice.strip_prefix(spec.suffix) {
            if after_unit.chars().next().is_some_and(char::is_alphanumeric) {
                continue;
            }
            let is_singular = num_str == "1" || num_str == "1.0";
            let unit_word = if is_singular {
                spec.singular
            } else {
                spec.plural
            };
            let consumed = after_num_idx + space_len + spec.suffix.len();
            return Some((consumed, format!("{sign_str}{num_str} {unit_word}")));
        }
    }

    None
}

fn scan_number(s: &str) -> usize {
    let bytes = s.as_bytes();
    let int_len = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
    if int_len == 0 {
        return 0;
    }
    if bytes.get(int_len) == Some(&b'.') && bytes.get(int_len + 1).is_some_and(u8::is_ascii_digit) {
        let frac_len = bytes[int_len + 1..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count();
        int_len + 1 + frac_len
    } else {
        int_len
    }
}

// ---------------------------------------------------------------------------
// Numeric ranges & basic symbol expansions
// ---------------------------------------------------------------------------

fn expand_numeric_ranges(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    let mut i = 0;

    while let Some(ch) = input[i..].chars().next() {
        let prev = input[..i].chars().next_back();
        let can_start = prev.is_none_or(|c| !c.is_alphanumeric() && c != '-');
        if can_start {
            let n1_len = scan_number(&input[i..]);
            if n1_len > 0 {
                let after_n1 = &input[i + n1_len..];
                let dash_len = if after_n1.starts_with('-') {
                    1
                } else if after_n1.starts_with('–') {
                    '–'.len_utf8()
                } else {
                    0
                };
                if dash_len > 0 {
                    let n2_start = i + n1_len + dash_len;
                    let n2_len = scan_number(&input[n2_start..]);
                    let end = n2_start + n2_len;
                    if n2_len > 0
                        && input[end..]
                            .chars()
                            .next()
                            .is_none_or(|c| !c.is_alphanumeric() && c != '-' && c != '–')
                    {
                        out.push_str(&input[i..i + n1_len]);
                        out.push_str(" to ");
                        out.push_str(&input[n2_start..end]);
                        i = end;
                        continue;
                    }
                }
            }
        }
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn expand_percentages(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 16);
    let chars: Vec<char> = input.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if c == '%' && i > 0 && chars[i - 1].is_ascii_digit() {
            out.push_str(" percent");
        } else {
            out.push(c);
        }
    }
    out
}

fn expand_standalone_ampersand(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    let chars: Vec<char> = input.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        let prev_ws = i == 0 || chars[i - 1].is_whitespace();
        let next_ws = i + 1 == chars.len() || chars[i + 1].is_whitespace();
        if c == '&' && prev_ws && next_ws {
            out.push_str("and");
        } else {
            out.push(c);
        }
    }
    out
}

fn expand_latin_abbreviations(input: &str) -> String {
    input
        .replace("e.g.,", "for example,")
        .replace("e.g.", "for example")
        .replace("i.e.,", "that is,")
        .replace("i.e.", "that is")
        .replace("etc.", "et cetera")
        .replace(" vs. ", " versus ")
}

fn apply_word_overrides(input: &str, overrides: &HashMap<String, String>) -> String {
    let mut out = String::with_capacity(input.len());
    let mut word = String::new();

    let flush = |word: &mut String, out: &mut String| {
        if word.is_empty() {
            return;
        }
        let lower = word.to_lowercase();
        if let Some(rep) = overrides.get(&lower) {
            out.push_str(rep);
        } else {
            out.push_str(word);
        }
        word.clear();
    };

    for ch in input.chars() {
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

// ---------------------------------------------------------------------------
// Paragraph / sentence / clause chunking
// ---------------------------------------------------------------------------

fn split_paragraphs(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !current.is_empty() {
                out.push(std::mem::take(&mut current));
            }
        } else {
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(trimmed);
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

fn split_sentences(paragraph: &str) -> Vec<String> {
    let mut sentences = Vec::new();
    let mut start = 0;
    let bytes = paragraph.as_bytes();
    let mut i = 0;

    while let Some(ch) = paragraph[i..].chars().next() {
        let ch_len = ch.len_utf8();
        let end = i + ch_len;

        let is_terminator = matches!(ch, '.' | '!' | '?' | '…');
        if is_terminator {
            // Consume any trailing closing quotes/parens attached to the terminator.
            let mut close_end = end;
            while let Some(next_ch) = paragraph[close_end..].chars().next() {
                if matches!(next_ch, '"' | '\'' | ')' | '”' | '’') {
                    close_end += next_ch.len_utf8();
                } else {
                    break;
                }
            }

            let followed_by_boundary =
                close_end == bytes.len() || paragraph[close_end..].starts_with(char::is_whitespace);

            let is_decimal = ch == '.'
                && i > 0
                && bytes[i - 1].is_ascii_digit()
                && end < bytes.len()
                && bytes[end].is_ascii_digit();

            let is_abbrev = ch == '.' && ends_with_abbreviation(&paragraph[start..end]);

            if followed_by_boundary && !is_decimal && !is_abbrev {
                let piece = paragraph[start..close_end].trim();
                if !piece.is_empty() {
                    sentences.push(piece.to_owned());
                }
                start = close_end;
                while let Some(ws) = paragraph[start..].chars().next() {
                    if ws.is_whitespace() {
                        start += ws.len_utf8();
                    } else {
                        break;
                    }
                }
                i = start;
                continue;
            }
        }
        i = end;
    }

    let tail = paragraph[start..].trim();
    if !tail.is_empty() {
        sentences.push(tail.to_owned());
    }
    sentences
}

fn ends_with_abbreviation(prefix: &str) -> bool {
    const ABBREVS: &[&str] = &[
        "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "rev.", "gen.", "col.", "lt.",
        "sgt.", "capt.", "hon.", "pres.", "gov.", "inc.", "ltd.", "corp.", "co.", "vs.", "etc.",
        "al.", "fig.", "no.", "vol.", "jan.", "feb.", "mar.", "apr.", "aug.", "sept.", "sep.",
        "oct.", "nov.", "dec.",
    ];
    let word = prefix
        .rsplit(|c: char| c.is_whitespace() || c == '(' || c == '"' || c == '“')
        .next()
        .unwrap_or("")
        .to_lowercase();

    if ABBREVS.contains(&word.as_str()) {
        return true;
    }

    // Initialisms like "U.S." or "A.I." or "A.M." or single-letter initials "J.",
    // excluding ellipses like "Wait...".
    let letters_only: String = word.chars().filter(|c| c.is_alphabetic()).collect();
    !letters_only.is_empty()
        && (letters_only.len() == 1 || (!word.contains("..") && word.matches('.').count() >= 2))
}

fn split_long_sentence(
    sentence: &str,
    max_chars: usize,
    end_pause: PauseKind,
    out: &mut Vec<TextChunk>,
) {
    let mut pieces: Vec<(&str, PauseKind)> = Vec::new();
    let mut start = 0;

    for (idx, ch) in sentence.char_indices() {
        if matches!(ch, ',' | ';' | ':' | '—') {
            let end = idx + ch.len_utf8();
            let rest = &sentence[end..];
            // Don't split inside numbers like `1,250` or times like `10:30`
            let is_numeric_sep = idx > 0
                && sentence[..idx].ends_with(|c: char| c.is_ascii_digit())
                && rest.starts_with(|c: char| c.is_ascii_digit());
            if !is_numeric_sep && (rest.is_empty() || rest.starts_with(char::is_whitespace)) {
                let slice = sentence[start..end].trim();
                if !slice.is_empty() {
                    pieces.push((slice, PauseKind::Clause));
                }
                start = end;
            }
        }
    }
    let tail = sentence[start..].trim();
    if !tail.is_empty() {
        pieces.push((tail, end_pause));
    } else if let Some(last) = pieces.last_mut() {
        last.1 = end_pause;
    }

    // Coalesce consecutive short clauses up to `max_chars` so we don't chop every comma.
    let mut buf = String::new();
    let mut buf_pause = PauseKind::None;

    for (piece, pause) in pieces {
        let piece_len = piece.chars().count();
        let buf_len = buf.chars().count();
        let combined = if buf.is_empty() {
            piece_len
        } else {
            buf_len + 1 + piece_len
        };

        if !buf.is_empty() && combined > max_chars {
            out.push(TextChunk {
                text: std::mem::take(&mut buf),
                trailing_pause: buf_pause,
            });
        }

        if piece_len > max_chars {
            if !buf.is_empty() {
                out.push(TextChunk {
                    text: std::mem::take(&mut buf),
                    trailing_pause: buf_pause,
                });
            }
            split_by_words(piece, max_chars, pause, out);
            buf_pause = PauseKind::None;
        } else {
            if !buf.is_empty() {
                buf.push(' ');
            }
            buf.push_str(piece);
            buf_pause = pause;
        }
    }

    if !buf.is_empty() {
        out.push(TextChunk {
            text: buf,
            trailing_pause: buf_pause,
        });
    }
}

fn split_by_words(text: &str, max_chars: usize, end_pause: PauseKind, out: &mut Vec<TextChunk>) {
    let mut buf = String::new();
    for word in text.split_whitespace() {
        let word_len = word.chars().count();
        let buf_len = buf.chars().count();
        if !buf.is_empty() && buf_len + 1 + word_len > max_chars {
            out.push(TextChunk {
                text: std::mem::take(&mut buf),
                trailing_pause: PauseKind::None,
            });
        }
        if !buf.is_empty() {
            buf.push(' ');
        }
        buf.push_str(word);
    }
    if !buf.is_empty() {
        out.push(TextChunk {
            text: buf,
            trailing_pause: end_pause,
        });
    }
}

// ---------------------------------------------------------------------------
// Incremental token/fragment stream buffer
// ---------------------------------------------------------------------------

/// Accumulates streamed text fragments (such as LLM token deltas) and emits
/// complete, speakable clauses or sentences as soon as safe boundaries arrive.
#[derive(Debug, Clone)]
pub struct TextStreamBuffer {
    pending: String,
    max_chunk_chars: usize,
}

impl TextStreamBuffer {
    /// Creates an incremental stream buffer using [`DEFAULT_MAX_CHUNK_CHARS`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            pending: String::new(),
            max_chunk_chars: DEFAULT_MAX_CHUNK_CHARS,
        }
    }

    /// Creates an incremental stream buffer with a custom maximum clause length.
    #[must_use]
    pub const fn with_max_chunk_chars(max_chars: usize) -> Self {
        let bounded = if max_chars < 40 { 40 } else { max_chars };
        Self {
            pending: String::new(),
            max_chunk_chars: bounded,
        }
    }

    /// Appends a streamed text fragment and drains any ready-to-speak segments.
    ///
    /// Incomplete sentences, trailing decimals or abbreviations, and split
    /// `[pause:...]` / `[word](/ipa/)` directives remain buffered until
    /// confirmed by subsequent tokens or [`TextStreamBuffer::flush`].
    pub fn push(&mut self, fragment: &str) -> Vec<String> {
        self.pending.push_str(fragment);
        let mut emitted = Vec::new();

        while let Some((emit_end, drain_end)) = self.next_boundary() {
            let segment = self.pending[..emit_end].trim();
            if !segment.is_empty() {
                emitted.push(segment.to_owned());
            }
            self.pending.drain(..drain_end);
        }

        emitted
    }

    /// Flushes and clears any remaining buffered text.
    pub fn flush(&mut self) -> Option<String> {
        let raw = std::mem::take(&mut self.pending);
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_owned())
        }
    }

    /// Returns the currently buffered, not-yet-emitted text.
    #[must_use]
    pub fn pending(&self) -> &str {
        &self.pending
    }

    /// Returns `true` when no text is currently buffered.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// Discards all buffered text without emitting it.
    pub fn clear(&mut self) {
        self.pending.clear();
    }

    fn next_boundary(&self) -> Option<(usize, usize)> {
        if let Some(boundary) = find_stream_sentence_or_paragraph_end(&self.pending) {
            return Some(boundary);
        }
        if self.pending.chars().count() >= self.max_chunk_chars {
            return find_stream_clause_end(&self.pending, self.max_chunk_chars);
        }
        None
    }
}

impl Default for TextStreamBuffer {
    fn default() -> Self {
        Self::new()
    }
}

fn find_stream_sentence_or_paragraph_end(text: &str) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut bracket_depth = 0_usize;
    let mut i = 0;

    while let Some(ch) = text[i..].chars().next() {
        if ch == '[' {
            bracket_depth += 1;
            i += ch.len_utf8();
            continue;
        }
        if ch == ']' {
            bracket_depth = bracket_depth.saturating_sub(1);
            i += ch.len_utf8();
            continue;
        }
        if bracket_depth > 0 {
            i += ch.len_utf8();
            continue;
        }

        if let Some(break_end) = paragraph_break_len(&text[i..]) {
            return Some((i, consume_whitespace_from(text, i + break_end)));
        }

        let end = i + ch.len_utf8();
        if matches!(ch, '.' | '!' | '?' | '…')
            && let Some(close_end) = valid_stream_terminator(text, bytes, i, end, ch)
        {
            return Some((close_end, consume_whitespace_from(text, close_end)));
        }
        i = end;
    }

    None
}

fn paragraph_break_len(slice: &str) -> Option<usize> {
    if slice.starts_with("\r\n\r\n") {
        Some(4)
    } else if slice.starts_with("\n\n") {
        Some(2)
    } else {
        None
    }
}

fn consume_whitespace_from(text: &str, mut idx: usize) -> usize {
    while let Some(ws) = text[idx..].chars().next() {
        if ws.is_whitespace() {
            idx += ws.len_utf8();
        } else {
            break;
        }
    }
    idx
}

fn valid_stream_terminator(
    text: &str,
    bytes: &[u8],
    i: usize,
    end: usize,
    ch: char,
) -> Option<usize> {
    let mut close_end = end;
    while let Some(next_ch) = text[close_end..].chars().next() {
        if matches!(next_ch, '"' | '\'' | ')' | '”' | '’') {
            close_end += next_ch.len_utf8();
        } else {
            break;
        }
    }

    // Wait for whitespace after the terminator so incomplete fragments like "3." wait.
    if !text[close_end..].starts_with(char::is_whitespace) {
        return None;
    }

    let is_decimal = ch == '.'
        && i > 0
        && bytes[i - 1].is_ascii_digit()
        && end < bytes.len()
        && bytes[end].is_ascii_digit();
    if is_decimal {
        return None;
    }

    if ch == '.' && ends_with_stream_abbreviation(&text[..end]) {
        return None;
    }

    Some(close_end)
}

fn ends_with_stream_abbreviation(prefix: &str) -> bool {
    let word = prefix
        .rsplit(|c: char| c.is_whitespace() || c == '(' || c == '"' || c == '“')
        .next()
        .unwrap_or("");
    if word.contains("://") || word.contains('/') {
        return false;
    }
    ends_with_abbreviation(prefix)
}

fn find_stream_clause_end(text: &str, max_chars: usize) -> Option<(usize, usize)> {
    let limit_byte = text
        .char_indices()
        .nth(max_chars)
        .map_or(text.len(), |(idx, _)| idx);

    let mut bracket_depth = 0_usize;
    let mut last_clause: Option<usize> = None;
    let mut last_ws: Option<usize> = None;

    for (idx, ch) in text[..limit_byte].char_indices() {
        if ch == '[' {
            bracket_depth += 1;
            continue;
        }
        if ch == ']' {
            bracket_depth = bracket_depth.saturating_sub(1);
            continue;
        }
        if bracket_depth > 0 {
            continue;
        }

        if ch.is_whitespace() {
            if !text[..idx].trim().is_empty() {
                last_ws = Some(idx);
            }
            continue;
        }

        if matches!(ch, ',' | ';' | ':' | '—' | '–') {
            let end = idx + ch.len_utf8();
            let rest = &text[end..];
            let is_numeric_sep = idx > 0
                && text[..idx].ends_with(|c: char| c.is_ascii_digit())
                && rest.starts_with(|c: char| c.is_ascii_digit());
            if !is_numeric_sep
                && rest.starts_with(char::is_whitespace)
                && !text[..end].trim().is_empty()
            {
                last_clause = Some(end);
            }
        }
    }

    let split_at = last_clause.or(last_ws)?;
    Some((split_at, consume_whitespace_from(text, split_at)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizer_cleans_symbols_and_overrides() {
        let norm = DefaultNormalizer::new().with_override("kubectl", "kube control");
        let out = norm.normalize("Run kubectl -- it’s 99.5% faster & cleaner, e.g. locally.");
        assert_eq!(
            out,
            "Run kube control — it's 99.5 percent faster and cleaner, for example locally."
        );
    }

    #[test]
    fn normalizer_cleans_markdown_and_preserves_ipa_and_pause() {
        let norm = DefaultNormalizer::new();
        let md = "# Heading One\n\n> **Bold** _italic_ `my_snake_var` [link](https://example.com) ![img alt](a.png)\n- Bullet item [word](/wˈɜɹd/) [pause:400ms]\n---";
        let out = norm.normalize(md);
        assert_eq!(
            out,
            "Heading One.\n\nBold italic my_snake_var link img alt\nBullet item [word](/wˈɜɹd/) [pause:400ms]\n"
        );
    }

    #[test]
    fn normalizer_expands_urls_and_emails() {
        let norm = DefaultNormalizer::new();
        let out = norm.normalize(
            "Visit https://github.com/JazzplayerL9/cadenzia?tab=readme or email hello@cadenzia.dev.",
        );
        assert_eq!(
            out,
            "Visit github dot com slash JazzplayerL9 slash cadenzia or email hello at cadenzia dot dev."
        );
    }

    #[test]
    fn normalizer_expands_dates_and_times() {
        let norm = DefaultNormalizer::new();
        assert_eq!(
            norm.normalize("Released 2026-12-02 and 12/02/2026, or Dec 2, 2026."),
            "Released December 2nd, 2026 and December 2nd, 2026, or December 2nd, 2026."
        );
        assert_eq!(
            norm.normalize("The release is Dec 2. Version May 2.5 stays."),
            "The release is December 2nd. Version May 2.5 stays."
        );
        assert_eq!(
            norm.normalize("Meetings at 9:00 AM, 3:05pm, 3:45 PM, and 14:30."),
            "Meetings at 9 A.M., 3 oh 5 P.M., 3 45 P.M., and 14 30."
        );
    }

    #[test]
    fn normalizer_expands_units_and_ranges() {
        let norm = DefaultNormalizer::new();
        assert_eq!(
            norm.normalize(
                "24kHz, 16GB vs 1GB, 50ms vs 1ms, -18dB, 72°F, 22°C, 100Mbps, 65mph, pages 10-20."
            ),
            "24 kilohertz, 16 gigabytes vs 1 gigabyte, 50 milliseconds vs 1 millisecond, minus 18 decibels, 72 degrees Fahrenheit, 22 degrees Celsius, 100 megabits per second, 65 miles per hour, pages 10 to 20."
        );
    }

    #[test]
    fn chunker_parses_inline_pause_directives() {
        let chunks = chunk_text(
            "[pause:200ms] Hello [pause:400ms] world! [pause:0.5s] End.",
            220,
        );
        assert_eq!(
            chunks,
            vec![
                TextChunk {
                    text: "Hello".into(),
                    trailing_pause: PauseKind::Custom(400),
                },
                TextChunk {
                    text: "world!".into(),
                    trailing_pause: PauseKind::Custom(500),
                },
                TextChunk {
                    text: "End.".into(),
                    trailing_pause: PauseKind::None,
                },
            ]
        );
    }

    #[test]
    fn chunker_respects_abbreviations_and_decimals() {
        let text = "Dr. Smith paid $4.50 on Main St. for 2.5 liters.\n\nNext paragraph here!";
        let chunks = chunk_text(text, 220);
        assert_eq!(chunks.len(), 2);
        assert_eq!(
            chunks[0],
            TextChunk {
                text: "Dr. Smith paid $4.50 on Main St. for 2.5 liters.".into(),
                trailing_pause: PauseKind::Paragraph,
            }
        );
        assert_eq!(
            chunks[1],
            TextChunk {
                text: "Next paragraph here!".into(),
                trailing_pause: PauseKind::None,
            }
        );
    }

    #[test]
    fn chunker_splits_long_sentences_at_clauses() {
        let text = "When the engine starts up cleanly, it normalizes the text, resolves phonemes in pure Rust, and streams crisp audio without touching GPL libraries.";
        let chunks = chunk_text(text, 70);
        assert!(chunks.len() >= 2);
        assert!(chunks.iter().all(|c| c.text.chars().count() <= 70));
        assert_eq!(chunks.last().unwrap().trailing_pause, PauseKind::None);
    }

    #[test]
    fn text_stream_buffer_emits_sentences_from_token_fragments() {
        let mut buf = TextStreamBuffer::new();
        assert_eq!(buf.push("Dr."), Vec::<String>::new());
        assert_eq!(buf.push(" Smith"), Vec::<String>::new());
        assert_eq!(buf.push(" visited "), Vec::<String>::new());
        assert_eq!(buf.push("https://github.com/test."), Vec::<String>::new());

        let emitted1 = buf.push(" Then he smiled! Final");
        assert_eq!(
            emitted1,
            vec![
                "Dr. Smith visited https://github.com/test.",
                "Then he smiled!"
            ]
        );
        assert_eq!(buf.pending(), "Final");

        assert_eq!(buf.push(" tail"), Vec::<String>::new());
        assert_eq!(buf.flush(), Some("Final tail".into()));
        assert!(buf.is_empty());
        assert_eq!(buf.flush(), None);
    }

    #[test]
    fn text_stream_buffer_preserves_split_directives_and_flushes_long_clauses() {
        let mut buf = TextStreamBuffer::with_max_chunk_chars(45);
        assert_eq!(buf.push("Hello [pause:0.5"), Vec::<String>::new());
        assert_eq!(buf.push("s] world, "), Vec::<String>::new());
        let emitted = buf.push("how are things going today?");
        assert_eq!(emitted, vec!["Hello [pause:0.5s] world,"]);
        assert_eq!(buf.flush(), Some("how are things going today?".into()));

        // Ellipses should terminate and emit cleanly once followed by whitespace.
        let mut ellipsis = TextStreamBuffer::new();
        assert_eq!(ellipsis.push("Wait... "), vec!["Wait..."]);
        assert!(ellipsis.is_empty());
        ellipsis.push("Keep going");
        ellipsis.clear();
        assert!(ellipsis.is_empty());
    }

    /// A month and day (or any other pattern) followed by a character of several bytes ('…',
    /// '–', '→', an emoji, 'é') is normalized, never a panic: the ordinal check once sliced the
    /// text at byte 2, inside such a character.
    #[test]
    fn a_character_of_several_bytes_after_a_date_or_any_pattern_never_panics() {
        let norm = DefaultNormalizer::new();
        assert_eq!(
            norm.normalize("Calibration due Dec 31..."),
            "Calibration due December 31st…"
        );
        assert_eq!(
            norm.normalize("Run window Jun 1–5"),
            "Run window June 1st—5"
        );
        assert_eq!(norm.normalize("May 3→"), "May 3rd→");
        assert_eq!(norm.normalize("Dec 2nd…"), "December 2nd…");
        let heads = [
            "Dec 31",
            "Jun 1",
            "May 3",
            "Dec. 2",
            "Dec 2nd",
            "12:30",
            "9:00 AM",
            "5 km",
            "3-5",
            "50%",
            "a & b",
            "e.g",
            "i.e.",
            "10 kHz",
            "$5",
            "1st",
            "2026-12-02",
            "12/02/2026",
            "3.5 V",
            "5V",
            "10mA",
            "1,000",
            "-3",
            "http://a.b",
            "a@b.c",
            "**b**",
            "`c`",
            "[p](q)",
            "...",
            "--",
            "1/2",
            "10 °C",
            "5 µs",
            "A1_B1",
        ];
        let tails = ["…", "–", "→", "😀", "é", "µ", "°", "—", "’", "...", "--"];
        let mut panicked = Vec::new();
        for h in heads {
            for t in tails {
                for s in [format!("{h}{t}"), format!("{h} {t}")] {
                    if std::panic::catch_unwind(|| norm.normalize(&s)).is_err() {
                        panicked.push(s);
                    }
                }
            }
        }
        assert_eq!(panicked, Vec::<String>::new());
    }
}
