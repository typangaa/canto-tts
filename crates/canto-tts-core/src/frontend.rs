//! Text frontend: Cantonese G2P (Jyutping), phoneme tokens, text preparation,
//! and SentencePiece-based phoneme encoding.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{anyhow, Context, Result};

// ---------------------------------------------------------------------------
// Jyutping parsing (port of cantophon)
// ---------------------------------------------------------------------------

/// Onsets sorted longest-first; ties keep this declaration order.
const ONSETS: &[&str] = &[
    "ng", "gw", "kw", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "w", "z", "c", "s",
    "j",
];

const RIMES: &[&str] = &[
    "a",
    "aa",
    "aai",
    "aau",
    "aam",
    "aan",
    "aang",
    "aap",
    "aat",
    "aak",
    "ai",
    "au",
    "am",
    "an",
    "ang",
    "ap",
    "at",
    "ak",
    "e",
    "ei",
    "eu",
    "em",
    "eng",
    "ep",
    "et",
    "ek",
    "i",
    "iu",
    "im",
    "in",
    "ing",
    "ip",
    "it",
    "ik",
    "o",
    "oi",
    "ou",
    "om",
    "on",
    "ong",
    "op",
    "ot",
    "ok",
    "oe",
    "oeng",
    "oet",
    "oek",
    "eoi",
    "eon",
    "eot",
    "u",
    "ui",
    "un",
    "ung",
    "ut",
    "uk",
    "yu",
    "yun",
    "yut",
    "m",
    "ng",
];

/// Syllables that are themselves rimes (no onset).
const SYLLABIC: &[&str] = &["m", "ng"];

/// Split a toneless Jyutping syllable into an optional onset and a rime.
pub fn parse_syllable(s: &str) -> Option<(Option<&'static str>, &'static str)> {
    for &sym in SYLLABIC {
        if s == sym {
            return Some((None, sym));
        }
    }
    for &on in ONSETS {
        // longest-first ordering is guaranteed by ONSETS construction
        if let Some(rest) = s.strip_prefix(on) {
            for &r in RIMES {
                if rest == r {
                    return Some((Some(on), r));
                }
            }
        }
    }
    for &r in RIMES {
        if s == r {
            return Some((None, r));
        }
    }
    None
}

/// Check `^[a-z]+[1-6]$` by hand: all chars except the last are ASCII a-z
/// (at least one such char), and the last char is '1'..='6'.
fn syllable_re_matches(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.len() < 2 {
        return false;
    }
    let tone = *bytes.last().unwrap();
    if !(b'1'..=b'6').contains(&tone) {
        return false;
    }
    bytes[..bytes.len() - 1]
        .iter()
        .all(|&b| b.is_ascii_lowercase())
}

/// Convert a single toned Jyutping syllable to phoneme tokens, or `None` if
/// it does not match the expected pattern.
pub fn syllable_to_tokens(jyut: &str) -> Option<Vec<String>> {
    if !syllable_re_matches(jyut) {
        return None;
    }
    let byte_len = jyut.len();
    let (body, tone) = jyut.split_at(byte_len - 1);
    let (onset, rime) = parse_syllable(body)?;
    let mut out = Vec::with_capacity(3);
    if let Some(on) = onset {
        out.push(format!("<o-{on}>"));
    }
    out.push(format!("<r-{rime}>"));
    out.push(format!("<t{tone}>"));
    Some(out)
}

/// Convert a whitespace-separated Jyutping string to phoneme tokens.
/// Unparseable tokens are kept raw.
pub fn jyutping_to_tokens(jyutping: &str) -> Vec<String> {
    let mut out = Vec::new();
    for tok in jyutping.split_whitespace() {
        match syllable_to_tokens(tok) {
            Some(ph) => out.extend(ph),
            None => out.push(tok.to_string()),
        }
    }
    out
}

/// Convert a whitespace-separated Jyutping string to space-joined phoneme tokens.
pub fn jyutping_to_string(jyutping: &str) -> String {
    jyutping_to_tokens(jyutping).join(" ")
}

// ---------------------------------------------------------------------------
// Text preparation (port of base.py safe_prepare_text)
// ---------------------------------------------------------------------------

const SENTENCE_END: &[char] = &['。', '！', '？', '.', '!', '?', '；', ';'];

/// Normalize whitespace and ensure the text ends with a sentence terminator.
pub fn safe_prepare_text(text: &str) -> Result<String> {
    let mut t = text.trim().replace('\n', " ").replace('\r', " ");
    while t.contains("  ") {
        t = t.replace("  ", " ");
    }
    if t.is_empty() {
        return Err(anyhow!("Text prompt cannot be empty."));
    }
    let last = t.chars().next_back().unwrap();
    if !SENTENCE_END.contains(&last) {
        t.push('。');
    }
    Ok(t)
}

// ---------------------------------------------------------------------------
// Phoneme encoder (port of onnx_backend.py _PhonemeEncoder)
// ---------------------------------------------------------------------------

pub struct PhonemeEncoder {
    added: HashMap<String, i32>,
    pattern: Option<regex::Regex>,
    sp: sentencepiece::SentencePieceProcessor,
}

impl PhonemeEncoder {
    /// Load `added_tokens.json` and `tokenizer.model` from `model_dir`.
    pub fn load(model_dir: &Path) -> Result<Self> {
        let added_path = model_dir.join("added_tokens.json");
        let raw = std::fs::read_to_string(&added_path)
            .with_context(|| format!("failed to read {}", added_path.display()))?;
        let added_map: HashMap<String, i32> = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse {}", added_path.display()))?;

        let model_path = model_dir.join("tokenizer.model");
        let sp = sentencepiece::SentencePieceProcessor::open(&model_path)
            .map_err(|e| anyhow!(e.to_string()))
            .with_context(|| format!("failed to open {}", model_path.display()))?;

        // Sort by character length descending, then lexicographically.
        let mut added_sorted: Vec<&String> = added_map.keys().collect();
        added_sorted.sort_by(|a, b| {
            let lb = a.chars().count();
            let la = b.chars().count();
            la.cmp(&lb).then_with(|| a.cmp(b))
        });

        let pattern = if added_sorted.is_empty() {
            None
        } else {
            let alts: Vec<String> = added_sorted.iter().map(|t| regex::escape(t)).collect();
            Some(
                regex::Regex::new(&format!("({})", alts.join("|")))
                    .context("failed to build added-token regex")?,
            )
        };

        Ok(Self {
            added: added_map,
            pattern,
            sp,
        })
    }

    /// Encode text to token ids: plain segments go through SentencePiece,
    /// matched added tokens map directly to their ids.
    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let Some(pattern) = &self.pattern else {
            let pieces = self
                .sp
                .encode(text)
                .map_err(|e| anyhow!(e.to_string()))?;
            return Ok(pieces.into_iter().map(|p| p.id as i32).collect());
        };

        let mut ids: Vec<i32> = Vec::new();
        let mut last = 0usize;
        for m in pattern.find_iter(text) {
            if m.start() > last {
                let plain = &text[last..m.start()];
                if !plain.is_empty() {
                    let pieces = self
                        .sp
                        .encode(plain)
                        .map_err(|e| anyhow!(e.to_string()))?;
                    ids.extend(pieces.into_iter().map(|p| p.id as i32));
                }
            }
            if let Some(id) = self.added.get(m.as_str()) {
                ids.push(*id);
            }
            last = m.end();
        }
        if last < text.len() {
            let plain = &text[last..];
            if !plain.is_empty() {
                let pieces = self
                    .sp
                    .encode(plain)
                    .map_err(|e| anyhow!(e.to_string()))?;
                ids.extend(pieces.into_iter().map(|p| p.id as i32));
            }
        }
        Ok(ids)
    }
}

// ---------------------------------------------------------------------------
// Frontend
// ---------------------------------------------------------------------------

pub struct Frontend {
    g2p: canto_g2p::Pipeline,
    encoder: PhonemeEncoder,
}

impl Frontend {
    /// Load the G2P pipeline and phoneme encoder.
    pub fn load(model_dir: &Path, g2p_data_dir: &Path) -> Result<Self> {
        let g2p = canto_g2p::Pipeline::from_dir_opts(g2p_data_dir, true)
            .map_err(|e| anyhow!(e.to_string()))?;
        let encoder = PhonemeEncoder::load(model_dir)?;
        Ok(Self { g2p, encoder })
    }

    /// Convert text to whitespace-separated Jyutping.
    pub fn jyutping(&self, text: &str) -> String {
        self.g2p.convert(text)
    }

    /// Convert text to space-joined phoneme tokens.
    pub fn phonemize(&self, text: &str) -> String {
        jyutping_to_string(&self.jyutping(text))
    }

    /// Phonemize and prepare (normalize + ensure sentence terminator).
    pub fn prepare(&self, text: &str) -> Result<String> {
        safe_prepare_text(&self.phonemize(text))
    }

    /// Prepare text and encode it to token ids.
    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        self.encoder.encode(&self.prepare(text)?)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_syllable_to_tokens_with_onset() {
        assert_eq!(
            syllable_to_tokens("ngo5"),
            Some(vec!["<o-ng>".to_string(), "<r-o>".to_string(), "<t5>".to_string()])
        );
    }

    #[test]
    fn test_syllable_to_tokens_syllabic() {
        assert_eq!(
            syllable_to_tokens("m4"),
            Some(vec!["<r-m>".to_string(), "<t4>".to_string()])
        );
    }

    #[test]
    fn test_syllable_invalid() {
        assert_eq!(syllable_to_tokens("send"), None);
    }

    #[test]
    fn test_safe_prepare_text() {
        assert_eq!(safe_prepare_text("a\n\nb").unwrap(), "a b。");
        assert!(safe_prepare_text("").is_err());
        assert!(safe_prepare_text("   \n ").is_err());
    }

    #[test]
    fn test_jyutping_to_string() {
        assert_eq!(
            jyutping_to_string("ngo5 hou2"),
            "<o-ng> <r-o> <t5> <o-h> <r-ou> <t2>"
        );
    }
}