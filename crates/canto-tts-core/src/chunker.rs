//! Sentence chunking for long inputs.
//!
//! The model is trained on utterance-length text and its autoregressive decoder drifts or
//! truncates on long paragraphs, so the engine synthesises sentence-sized chunks and joins
//! the audio. Rules:
//!
//! * a chunk boundary follows sentence-end punctuation (`。！？!?；;…`, and `.` when it ends a
//!   word, i.e. is followed by whitespace or the end of the text) or a newline; the
//!   punctuation stays with its sentence (closing quotes/brackets too);
//! * fragments with fewer than [`MIN_CHUNK_ALNUM`] letters/characters are merged into a
//!   neighbour (as long as the result stays within `max_chunk_chars`);
//! * a sentence longer than `max_chunk_chars` is split further after `，、：,:`, then at
//!   whitespace, and as a last resort hard-split at `max_chunk_chars` (preferring a CJK/ASCII
//!   transition and never inside an ASCII word unless one word alone exceeds the cap), so no
//!   text is ever left over-long;
//! * merged chunks are slices of the original text, so the original spacing is preserved;
//! * a `.` is not a sentence end after a common abbreviation (`Mr`, `Dr`, `U.S`, `e.g`, ...);
//! * text that ends up as a single chunk is returned **unchanged** (not even trimmed), so a
//!   single sentence takes exactly the same path as before chunking existed.

/// Default cap on the characters of one chunk.
pub const DEFAULT_MAX_CHUNK_CHARS: usize = 80;
/// Fragments with fewer alphanumeric characters than this are merged into a neighbour.
pub const MIN_CHUNK_ALNUM: usize = 4;

const SENTENCE_END: &[char] = &['。', '！', '？', '!', '?', '；', ';', '…'];
const CLOSERS: &[char] = &[
    '」', '』', '”', '’', '）', ')', '】', '》', '"', '\'', '〉', '］', ']',
];
const SOFT_BREAK: &[char] = &['，', '、', '：', ',', ':'];

/// Abbreviations (lower case, without the final dot) after which `.` does not end a sentence.
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "st", "u.s", "u.k", "e.g", "i.e", "etc", "vs",
];

fn alnum_count(s: &str) -> usize {
    s.chars().filter(|c| c.is_alphanumeric()).count()
}

fn is_tiny(s: &str) -> bool {
    alnum_count(s) < MIN_CHUNK_ALNUM
}

/// Byte range into the source text.
type Span = (usize, usize);

fn chars_in(text: &str, sp: Span) -> usize {
    text[sp.0..sp.1].chars().count()
}

/// Shrink `sp` to exclude surrounding whitespace; `None` when nothing is left.
fn trim_span(text: &str, sp: Span) -> Option<Span> {
    let s = &text[sp.0..sp.1];
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    let lead = s.len() - s.trim_start().len();
    Some((sp.0 + lead, sp.0 + lead + t.len()))
}

/// Is the `.` run starting at char index `i` the end of a sentence?
fn dot_ends_sentence(chars: &[(usize, char)], i: usize) -> bool {
    let mut j = i;
    while j < chars.len() && chars[j].1 == '.' {
        j += 1;
    }
    let mut k = j;
    while k < chars.len() && CLOSERS.contains(&chars[k].1) {
        k += 1;
    }
    let at_boundary = chars.get(k).map(|x| x.1.is_whitespace()).unwrap_or(true);
    if !at_boundary {
        return false;
    }
    if j - i == 1 {
        // the token before the dot, e.g. "U.S" or "Dr"
        let mut b = i;
        while b > 0 && (chars[b - 1].1.is_alphanumeric() || chars[b - 1].1 == '.') {
            b -= 1;
        }
        let token: String = chars[b..i]
            .iter()
            .map(|x| x.1.to_ascii_lowercase())
            .collect();
        if ABBREVIATIONS.contains(&token.as_str()) {
            return false;
        }
    }
    true
}

/// Split `text` into sentence chunks. `max_chunk_chars == 0` means no length cap.
/// Returns an empty vector for text without anything speakable.
pub fn split_text(text: &str, max_chunk_chars: usize) -> Vec<String> {
    if alnum_count(text) == 0 {
        return Vec::new();
    }
    let max = if max_chunk_chars == 0 {
        usize::MAX
    } else {
        max_chunk_chars
    };

    // 1. sentences
    let mut sentences: Vec<Span> = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut start = 0usize; // byte offset
    let mut i = 0usize;
    while i < chars.len() {
        let (pos, c) = chars[i];
        if c == '\n' || c == '\r' {
            sentences.push((start, pos));
            // swallow the whole line break run
            while i < chars.len() && (chars[i].1 == '\n' || chars[i].1 == '\r') {
                i += 1;
            }
            start = chars.get(i).map(|x| x.0).unwrap_or(text.len());
            continue;
        }
        let is_end = if c == '.' {
            dot_ends_sentence(&chars, i)
        } else {
            SENTENCE_END.contains(&c)
        };
        if is_end {
            // absorb following terminators and closing quotes/brackets
            let mut j = i + 1;
            while j < chars.len() {
                let d = chars[j].1;
                if SENTENCE_END.contains(&d) || d == '.' || CLOSERS.contains(&d) {
                    j += 1;
                } else {
                    break;
                }
            }
            let end = chars.get(j).map(|x| x.0).unwrap_or(text.len());
            sentences.push((start, end));
            start = end;
            i = j;
            continue;
        }
        i += 1;
    }
    if start < text.len() {
        sentences.push((start, text.len()));
    }

    // 2. trim, split oversize sentences
    let mut pieces: Vec<Span> = Vec::new();
    for sp in sentences {
        let Some(sp) = trim_span(text, sp) else {
            continue;
        };
        if chars_in(text, sp) > max {
            pieces.extend(split_long(text, sp, max));
        } else {
            pieces.push(sp);
        }
    }

    // 3. merge tiny / unspeakable fragments into neighbours (as slices of the source)
    let mut out: Vec<Span> = Vec::new();
    let mut carry: Option<usize> = None; // start of leading fragments with nothing speakable
    for p in pieces {
        if alnum_count(&text[p.0..p.1]) == 0 {
            match out.last_mut() {
                Some(last) => last.1 = p.1,
                None => {
                    carry.get_or_insert(p.0);
                }
            }
            continue;
        }
        let p = match carry.take() {
            Some(c) => (c, p.1),
            None => p,
        };
        match out.last_mut() {
            Some(last) if is_tiny(&text[last.0..last.1]) && fits(text, *last, p, max) => {
                last.1 = p.1;
            }
            _ => out.push(p),
        }
    }
    if out.len() > 1 {
        let n = out.len();
        if is_tiny(&text[out[n - 1].0..out[n - 1].1]) && fits(text, out[n - 2], out[n - 1], max) {
            let last = out.pop().expect("len > 1");
            out[n - 2].1 = last.1;
        }
    }

    if out.len() <= 1 {
        return vec![text.to_string()];
    }
    out.into_iter()
        .map(|sp| text[sp.0..sp.1].to_string())
        .collect()
}

/// Would the merged span `a..b` (including whatever lies between them) stay within `max`?
fn fits(text: &str, a: Span, b: Span, max: usize) -> bool {
    chars_in(text, (a.0, b.1)) <= max
}

/// Split one over-long sentence span: at soft punctuation first, then at whitespace, and
/// finally hard at `max` characters. Every returned span is within `max` characters, except
/// a single ASCII token longer than `max` (which is cut at `max` as the last resort).
fn split_long(text: &str, sp: Span, max: usize) -> Vec<Span> {
    let s = &text[sp.0..sp.1];
    // parts end right after a soft break character
    let mut parts: Vec<Span> = Vec::new();
    let mut start = sp.0;
    for (pos, c) in s.char_indices() {
        if SOFT_BREAK.contains(&c) {
            let end = sp.0 + pos + c.len_utf8();
            parts.push((start, end));
            start = end;
        }
    }
    if start < sp.1 {
        parts.push((start, sp.1));
    }
    let mut packed: Vec<Span> = Vec::new();
    for p in parts {
        match packed.last_mut() {
            Some(last) if chars_in(text, (last.0, p.1)) <= max => last.1 = p.1,
            _ => packed.push(p),
        }
    }
    // still too long and has spaces (English): pack words
    let mut words_done: Vec<Span> = Vec::new();
    for p in packed {
        let Some(p) = trim_span(text, p) else {
            continue;
        };
        if chars_in(text, p) <= max || !text[p.0..p.1].contains(char::is_whitespace) {
            words_done.push(p);
            continue;
        }
        let mut acc: Option<Span> = None;
        for w in words(text, p) {
            match acc {
                None => acc = Some(w),
                Some(a) if chars_in(text, (a.0, w.1)) <= max => acc = Some((a.0, w.1)),
                Some(a) => {
                    words_done.push(a);
                    acc = Some(w);
                }
            }
        }
        words_done.extend(acc);
    }
    // last resort: anything still over-long has no break point
    let mut out: Vec<Span> = Vec::new();
    for p in words_done {
        if chars_in(text, p) <= max {
            out.push(p);
        } else {
            hard_split(text, p, max, &mut out);
        }
    }
    out
}

/// Whitespace-separated word spans inside `sp`.
fn words(text: &str, sp: Span) -> Vec<Span> {
    let mut out = Vec::new();
    let mut ws: Option<usize> = None;
    for (pos, c) in text[sp.0..sp.1].char_indices() {
        let pos = sp.0 + pos;
        if c.is_whitespace() {
            if let Some(s) = ws.take() {
                out.push((s, pos));
            }
        } else if ws.is_none() {
            ws = Some(pos);
        }
    }
    if let Some(s) = ws {
        out.push((s, sp.1));
    }
    out
}

fn is_ascii_word_char(c: char) -> bool {
    c.is_ascii_alphanumeric()
}

/// Hard-split `sp` (no usable break point) into pieces of at most `max` characters, on
/// character boundaries. Prefers a cut at a CJK/ASCII transition in the second half of the
/// window, and never cuts inside an ASCII word unless that word alone is longer than `max`.
fn hard_split(text: &str, sp: Span, max: usize, out: &mut Vec<Span>) {
    let max = max.max(1);
    let mut start = sp.0;
    while start < sp.1 {
        let idx: Vec<(usize, char)> = text[start..sp.1]
            .char_indices()
            .take(max + 1)
            .map(|(p, c)| (start + p, c))
            .collect();
        if idx.len() <= max {
            out.push((start, sp.1));
            break;
        }
        // cut k = number of chars in the piece; boundary k lies before idx[k]
        let mut cut = max;
        let transition = (max.div_ceil(2).max(1)..=max)
            .rev()
            .find(|&k| idx[k - 1].1.is_ascii() != idx[k].1.is_ascii());
        if let Some(k) = transition {
            cut = k;
        } else if is_ascii_word_char(idx[cut - 1].1) && is_ascii_word_char(idx[cut].1) {
            let mut k = cut;
            while k > 0 && is_ascii_word_char(idx[k - 1].1) {
                k -= 1;
            }
            if k > 0 {
                cut = k;
            }
        }
        let end = idx[cut].0;
        out.push((start, end));
        start = end;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(t: &str) -> Vec<String> {
        split_text(t, DEFAULT_MAX_CHUNK_CHARS)
    }

    #[test]
    fn single_sentence_is_untouched() {
        for t in [
            "你好嗎？",
            "  你好嗎？ ",
            "今日天氣好好",
            "你好嗎？\n",
            "Hello world.",
        ] {
            assert_eq!(split(t), vec![t.to_string()], "{t:?}");
        }
    }

    #[test]
    fn cantonese_sentences() {
        let v = split("今日天氣好好。我哋去公園行下！你覺得點樣？");
        assert_eq!(
            v,
            vec!["今日天氣好好。", "我哋去公園行下！", "你覺得點樣？"]
        );
    }

    #[test]
    fn english_and_mixed() {
        let v = split("Hello there my friend. How are you doing today? Fine!");
        assert_eq!(
            v,
            vec![
                "Hello there my friend.",
                "How are you doing today?",
                "Fine!"
            ]
        );
        let v = split("我今日用咗 iPhone 15 Pro. 真係好用！下次再買。");
        assert_eq!(
            v,
            vec!["我今日用咗 iPhone 15 Pro.", "真係好用！", "下次再買。"]
        );
        // '.' inside a number or URL is not a sentence end
        assert_eq!(split("版本 3.14 已經推出"), vec!["版本 3.14 已經推出"]);
    }

    #[test]
    fn tiny_fragments_merge() {
        let v = split("好！我哋今日去海洋公園玩。");
        assert_eq!(v, vec!["好！我哋今日去海洋公園玩。"]);
        let v = split("我哋今日去海洋公園玩。好。");
        assert_eq!(v, vec!["我哋今日去海洋公園玩。好。"]);
        let v = split("今日天氣好好。我哋去公園行下。哈！");
        assert_eq!(v, vec!["今日天氣好好。", "我哋去公園行下。哈！"]);
    }

    #[test]
    fn punctuation_stays_and_ellipsis() {
        let v = split("真係咁嘅嗎……我唔信。你再講多次？！好啦。");
        assert_eq!(v, vec!["真係咁嘅嗎……", "我唔信。你再講多次？！好啦。"]);
        let v = split("他說：「今日好熱。」然後走咗。");
        assert_eq!(v, vec!["他說：「今日好熱。」", "然後走咗。"]);
    }

    #[test]
    fn newlines_split() {
        let v = split("第一行有啲字\n\n第二行都有啲字\r\n第三行亦然");
        assert_eq!(v, vec!["第一行有啲字", "第二行都有啲字", "第三行亦然"]);
    }

    #[test]
    fn long_sentence_splits_at_commas() {
        let s =
            "我哋今日早上先去咗街市買餸，跟住返屋企煮飯，之後再同朋友出去行街，最後先至返嚟瞓覺。";
        let v = split_text(s, 20);
        assert!(v.len() > 1, "{v:?}");
        assert!(v.iter().all(|c| c.chars().count() <= 20), "{v:?}");
        assert_eq!(v.concat(), s);
        assert!(v[0].ends_with('，'));
    }

    #[test]
    fn long_english_splits_at_words() {
        let s = "this is a rather long english sentence without any commas at all";
        let v = split_text(s, 25);
        assert!(
            v.len() >= 3 && v.iter().all(|c| c.chars().count() <= 25),
            "{v:?}"
        );
    }

    #[test]
    fn unbreakable_text_is_hard_split_not_truncated() {
        let long = "一".repeat(100);
        let v = split_text(&long, 20);
        assert_eq!(v.len(), 5, "{v:?}");
        assert!(v.iter().all(|c| c.chars().count() == 20));
        assert_eq!(v.concat(), long);
        // never cuts inside an ASCII word, prefers the CJK/ASCII transition
        let t = format!("{}iPhone{}", "好".repeat(15), "嘅".repeat(30));
        let v = split_text(&t, 20);
        assert_eq!(v.concat(), t);
        assert!(v.iter().all(|c| c.chars().count() <= 20), "{v:?}");
        assert!(v.iter().any(|c| c.contains("iPhone")), "{v:?}");
        // a single ASCII token longer than max is cut at max
        let w = "a".repeat(50);
        let v = split_text(&w, 20);
        assert_eq!(v.concat(), w);
        assert!(v.iter().all(|c| c.chars().count() <= 20), "{v:?}");
        // multibyte boundaries stay valid with a tiny cap
        let v = split_text("你好嗎我係阿明", 1);
        assert_eq!(v.concat(), "你好嗎我係阿明");
    }

    #[test]
    fn dot_after_closer_and_abbreviations() {
        let v = split("He said \"it is done.\" Then he left the building.");
        assert_eq!(
            v,
            vec!["He said \"it is done.\"", "Then he left the building."]
        );
        let t = "She lives in the U.S. now. He works for Dr. Smith today. See e.g. this one.";
        let v = split(t);
        assert_eq!(
            v,
            vec![
                "She lives in the U.S. now.",
                "He works for Dr. Smith today.",
                "See e.g. this one."
            ]
        );
        let v = split("Mr. Lee and Mrs. Chan left. Fine, thanks.");
        assert_eq!(v, vec!["Mr. Lee and Mrs. Chan left.", "Fine, thanks."]);
    }

    #[test]
    fn merged_chunks_keep_original_spacing() {
        let t = "1. 第一點係咁樣。第二點係咁樣。";
        let v = split(t);
        assert_eq!(v, vec!["1. 第一點係咁樣。", "第二點係咁樣。"]);
        let t = "OK.  Next one is long enough here.";
        let v = split(t);
        assert_eq!(v, vec![t]);
        let t = "好！  我哋今日去海洋公園玩。";
        assert_eq!(split(t), vec![t]);
    }

    #[test]
    fn fits_is_inclusive() {
        // 5 + 5 chars exactly at the cap: the tiny first fragment merges
        let v = split_text("好！我哋今日去海洋公園。你好嗎？", 6);
        assert!(v.iter().all(|c| c.chars().count() <= 6), "{v:?}");
    }

    #[test]
    fn nothing_speakable_and_no_cap() {
        assert!(split("。。。 \n").is_empty());
        assert!(split("").is_empty());
        let t = "第一句有字。第二句有字。第三句有字。";
        assert_eq!(split_text(t, 0).len(), 3);
    }
}
