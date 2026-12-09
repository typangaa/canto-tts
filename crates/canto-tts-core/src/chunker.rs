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
//! * a sentence longer than `max_chunk_chars` is split further after `，、：,:` and then at
//!   whitespace; text without any such break point is left whole;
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

fn alnum_count(s: &str) -> usize {
    s.chars().filter(|c| c.is_alphanumeric()).count()
}

fn is_tiny(s: &str) -> bool {
    alnum_count(s) < MIN_CHUNK_ALNUM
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
    let mut sentences: Vec<&str> = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut start = 0usize; // byte offset
    let mut i = 0usize;
    while i < chars.len() {
        let (pos, c) = chars[i];
        if c == '\n' || c == '\r' {
            sentences.push(&text[start..pos]);
            // swallow the whole line break run
            while i < chars.len() && (chars[i].1 == '\n' || chars[i].1 == '\r') {
                i += 1;
            }
            start = chars.get(i).map(|x| x.0).unwrap_or(text.len());
            continue;
        }
        let mut is_end = SENTENCE_END.contains(&c);
        if c == '.' {
            let mut j = i;
            while j < chars.len() && chars[j].1 == '.' {
                j += 1;
            }
            is_end = chars.get(j).map(|x| x.1.is_whitespace()).unwrap_or(true);
        }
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
            sentences.push(&text[start..end]);
            start = end;
            i = j;
            continue;
        }
        i += 1;
    }
    if start < text.len() {
        sentences.push(&text[start..]);
    }

    // 2. trim, split oversize sentences
    let mut pieces: Vec<String> = Vec::new();
    for s in sentences {
        let s = s.trim();
        if s.is_empty() {
            continue;
        }
        if s.chars().count() > max {
            pieces.extend(split_long(s, max));
        } else {
            pieces.push(s.to_string());
        }
    }

    // 3. merge tiny / unspeakable fragments into neighbours
    let mut out: Vec<String> = Vec::new();
    let mut carry = String::new(); // leading fragment with nothing speakable, goes to the next piece
    for p in pieces {
        if alnum_count(&p) == 0 {
            match out.last_mut() {
                Some(last) => last.push_str(&p),
                None => carry.push_str(&p),
            }
            continue;
        }
        let p = if carry.is_empty() {
            p
        } else {
            join(&std::mem::take(&mut carry), &p)
        };
        match out.last_mut() {
            Some(last) if is_tiny(last) && fits(last, &p, max) => {
                let merged = join(last, &p);
                *last = merged;
            }
            _ => out.push(p),
        }
    }
    if out.len() > 1 {
        let n = out.len();
        if is_tiny(&out[n - 1]) && fits(&out[n - 2], &out[n - 1], max) {
            let last = out.pop().expect("len > 1");
            let merged = join(&out[n - 2], &last);
            out[n - 2] = merged;
        }
    }

    if out.len() <= 1 {
        return vec![text.to_string()];
    }
    out
}

fn fits(a: &str, b: &str, max: usize) -> bool {
    a.chars().count() + b.chars().count() < max
}

/// Concatenate two chunks, with a space only where both sides are plain ASCII text.
fn join(a: &str, b: &str) -> String {
    let ascii_a = a.chars().next_back().is_some_and(|c| c.is_ascii());
    let ascii_b = b.chars().next().is_some_and(|c| c.is_ascii());
    if ascii_a && ascii_b {
        format!("{a} {b}")
    } else {
        format!("{a}{b}")
    }
}

/// Split one over-long sentence: at soft punctuation first, then at whitespace.
fn split_long(s: &str, max: usize) -> Vec<String> {
    // parts end right after a soft break character
    let mut parts: Vec<&str> = Vec::new();
    let mut start = 0usize;
    for (pos, c) in s.char_indices() {
        if SOFT_BREAK.contains(&c) {
            let end = pos + c.len_utf8();
            parts.push(&s[start..end]);
            start = end;
        }
    }
    if start < s.len() {
        parts.push(&s[start..]);
    }
    let mut packed: Vec<String> = Vec::new();
    for p in parts {
        match packed.last_mut() {
            Some(last) if last.chars().count() + p.chars().count() <= max => last.push_str(p),
            _ => packed.push(p.to_string()),
        }
    }
    // still too long and has spaces (English): pack words
    let mut out: Vec<String> = Vec::new();
    for p in packed {
        if p.chars().count() <= max || !p.contains(char::is_whitespace) {
            out.push(p);
            continue;
        }
        let mut acc = String::new();
        for w in p.split_whitespace() {
            if acc.is_empty() {
                acc.push_str(w);
            } else if acc.chars().count() + 1 + w.chars().count() <= max {
                acc.push(' ');
                acc.push_str(w);
            } else {
                out.push(std::mem::take(&mut acc));
                acc.push_str(w);
            }
        }
        if !acc.is_empty() {
            out.push(acc);
        }
    }
    out.into_iter()
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect()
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
    fn long_english_splits_at_words_and_unbreakable_stays() {
        let s = "this is a rather long english sentence without any commas at all";
        let v = split_text(s, 25);
        assert!(
            v.len() >= 3 && v.iter().all(|c| c.chars().count() <= 25),
            "{v:?}"
        );
        let long = "一".repeat(100);
        assert_eq!(split_text(&long, 20), vec![long.clone()]);
    }

    #[test]
    fn nothing_speakable_and_no_cap() {
        assert!(split("。。。 \n").is_empty());
        assert!(split("").is_empty());
        let t = "第一句有字。第二句有字。第三句有字。";
        assert_eq!(split_text(t, 0).len(), 3);
    }
}
