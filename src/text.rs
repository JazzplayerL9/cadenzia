//! Text normalization and prosody-aware chunking.

use std::collections::HashMap;

/// Default maximum character length per synthesized chunk so phoneme sequences
/// stay comfortably below Kokoro's 510-token context limit.
pub const DEFAULT_MAX_CHUNK_CHARS: usize = 220;

/// Extension point for normalizing raw input text before phonemization.
pub trait TextNormalizer: Send + Sync {
    /// Transforms raw input text into clean spoken-form text.
    fn normalize(&self, text: &str) -> String;
}

/// Default English-oriented text normalizer.
///
/// Cleans typography, expands common abbreviations and symbols that trip up
/// phoneme conversion, and applies optional word-level pronunciation overrides.
#[derive(Debug, Clone, Default)]
pub struct DefaultNormalizer {
    overrides: HashMap<String, String>,
}

impl DefaultNormalizer {
    /// Creates a new normalizer with default rules.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a case-insensitive whole-word replacement applied during normalization.
    ///
    /// Useful for brand names, acronyms, or jargon (e.g. `"kubectl"` -> `"kube control"`).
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

impl TextNormalizer for DefaultNormalizer {
    fn normalize(&self, text: &str) -> String {
        let mut s = String::with_capacity(text.len());
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '’' | '‘' => s.push('\''),
                '“' | '”' => s.push('"'),
                '–' => s.push('—'),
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

        // Expand percentages like `50%` or `3.5%` -> `50 percent`
        let s = expand_percentages(&s);
        // Expand standalone `&` -> `and` (while leaving `AT&T` untouched)
        let s = expand_standalone_ampersand(&s);
        // Expand abbreviations that cause awkward sentence breaks
        let s = expand_latin_abbreviations(&s);

        if self.overrides.is_empty() {
            s
        } else {
            apply_word_overrides(&s, &self.overrides)
        }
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
/// paragraph, sentence, and clause boundaries for natural cadence.
#[must_use]
pub fn chunk_text(text: &str, max_chars: usize) -> Vec<TextChunk> {
    let max_chars = max_chars.max(40);
    let mut chunks = Vec::new();

    let paragraphs = split_paragraphs(text);
    let total_paragraphs = paragraphs.len();

    for (p_idx, para) in paragraphs.into_iter().enumerate() {
        let is_last_para = p_idx + 1 == total_paragraphs;
        let sentences = split_sentences(&para);
        let total_sentences = sentences.len();

        for (s_idx, sentence) in sentences.into_iter().enumerate() {
            let is_last_sentence = s_idx + 1 == total_sentences;
            let end_pause = if is_last_sentence {
                if is_last_para {
                    PauseKind::None
                } else {
                    PauseKind::Paragraph
                }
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
    }

    chunks
}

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

    while i < bytes.len() {
        let ch = paragraph[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        let end = i + ch_len;

        let is_terminator = matches!(ch, '.' | '!' | '?' | '…');
        if is_terminator {
            // Consume any trailing closing quotes/parens attached to the terminator.
            let mut close_end = end;
            while close_end < bytes.len() {
                let next_ch = paragraph[close_end..].chars().next().unwrap();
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
                    sentences.push(piece.to_string());
                }
                start = close_end;
                while start < bytes.len() {
                    let ws = paragraph[start..].chars().next().unwrap();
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
        sentences.push(tail.to_string());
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

    // Initialisms like "U.S." or "A.I." or single-letter middle initials "J."
    let letters_only: String = word.chars().filter(|c| c.is_alphabetic()).collect();
    !letters_only.is_empty() && (letters_only.len() == 1 || word.matches('.').count() >= 2)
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
}
