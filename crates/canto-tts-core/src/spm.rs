//! Pure-Rust SentencePiece BPE tokenizer (inference only).
//!
//! Reads a `tokenizer.model` protobuf directly and reproduces `SentencePieceProcessor.encode`
//! for `model_type=BPE` with `byte_fallback`, including the compiled normalizer
//! (`precompiled_charsmap`, a Darts double-array trie), dummy prefix, whitespace removal and
//! user-defined symbols.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};

const T_NORMAL: u32 = 1;
const T_UNKNOWN: u32 = 2;
const T_CONTROL: u32 = 3;
const T_USER: u32 = 4;
const T_BYTE: u32 = 6;

// ---------------------------------------------------------------------------
// Minimal protobuf reader
// ---------------------------------------------------------------------------

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

enum Field<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
    Other,
}

impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Self { b, pos: 0 }
    }
    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        let mut shift = 0;
        loop {
            let byte = *self
                .b
                .get(self.pos)
                .ok_or_else(|| anyhow!("truncated varint"))?;
            self.pos += 1;
            v |= ((byte & 0x7f) as u64) << shift;
            if byte & 0x80 == 0 {
                return Ok(v);
            }
            shift += 7;
            if shift > 63 {
                bail!("varint too long");
            }
        }
    }
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).filter(|e| *e <= self.b.len());
        let end = end.ok_or_else(|| anyhow!("truncated field"))?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    /// Next (field number, value), or None at the end.
    fn next(&mut self) -> Result<Option<(u32, Field<'a>)>> {
        if self.pos >= self.b.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let num = (key >> 3) as u32;
        let f = match key & 7 {
            0 => Field::Varint(self.varint()?),
            1 => {
                self.take(8)?;
                Field::Other
            }
            2 => {
                let n = self.varint()? as usize;
                Field::Bytes(self.take(n)?)
            }
            5 => {
                let s = self.take(4)?;
                Field::Fixed32(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            }
            w => bail!("unsupported wire type {w}"),
        };
        Ok(Some((num, f)))
    }
}

// ---------------------------------------------------------------------------
// Normalizer
// ---------------------------------------------------------------------------

struct Normalizer {
    trie: Vec<u32>,
    pool: Vec<u8>,
    add_dummy_prefix: bool,
    remove_extra_whitespaces: bool,
    escape_whitespaces: bool,
}

impl Normalizer {
    fn from_charsmap(blob: &[u8]) -> Result<(Vec<u32>, Vec<u8>)> {
        if blob.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if blob.len() < 4 {
            bail!("charsmap too short");
        }
        let n = u32::from_le_bytes([blob[0], blob[1], blob[2], blob[3]]) as usize;
        if 4 + n > blob.len() || !n.is_multiple_of(4) {
            bail!("corrupt charsmap");
        }
        let trie = blob[4..4 + n]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok((trie, blob[4 + n..].to_vec()))
    }

    /// Longest key in the Darts double-array that prefixes `key`: (value, length).
    fn longest_prefix(&self, key: &[u8]) -> Option<(usize, usize)> {
        let t = &self.trie;
        if t.is_empty() {
            return None;
        }
        let offset = |u: u32| ((u >> 10) << ((u & 0x200) >> 6)) as usize;
        let mut pos = 0usize;
        let mut u = t[0];
        pos ^= offset(u);
        let mut best = None;
        for (i, &c) in key.iter().enumerate() {
            pos ^= c as usize;
            u = *t.get(pos)?;
            if u & 0x8000_00ff != c as u32 {
                break;
            }
            pos ^= offset(u);
            if (u >> 8) & 1 == 1 {
                let leaf = *t.get(pos)?;
                best = Some(((leaf & 0x7fff_ffff) as usize, i + 1));
            }
        }
        best
    }

    fn normalize(&self, input: &str, user: &UserMatcher) -> String {
        let bytes = input.as_bytes();
        let mut out = String::with_capacity(input.len() + 4);
        let mut i = 0;
        while i < bytes.len() {
            if let Some(len) = user.longest(&bytes[i..]) {
                out.push_str(&input[i..i + len]);
                i += len;
                continue;
            }
            match self.longest_prefix(&bytes[i..]) {
                Some((val, len)) => {
                    let s = &self.pool[val..];
                    let end = s.iter().position(|&b| b == 0).unwrap_or(s.len());
                    out.push_str(&String::from_utf8_lossy(&s[..end]));
                    i += len;
                }
                None => {
                    let ch = input[i..].chars().next().unwrap();
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
        }
        let mut res = String::with_capacity(out.len() + 4);
        if self.remove_extra_whitespaces {
            // Collapse runs of spaces and strip both ends.
            for w in out.split(' ').filter(|w| !w.is_empty()) {
                if !res.is_empty() {
                    res.push(' ');
                }
                res.push_str(w);
            }
        } else {
            res = out;
        }
        if res.is_empty() {
            return res;
        }
        if self.add_dummy_prefix {
            res.insert(0, ' ');
        }
        if self.escape_whitespaces {
            res = res.replace(' ', "\u{2581}");
        }
        res
    }
}

struct UserMatcher {
    pieces: Vec<String>,
}

impl UserMatcher {
    fn longest(&self, s: &[u8]) -> Option<usize> {
        self.pieces
            .iter()
            .filter(|p| s.starts_with(p.as_bytes()))
            .map(|p| p.len())
            .max()
    }
}

// ---------------------------------------------------------------------------
// BPE
// ---------------------------------------------------------------------------

#[derive(PartialEq)]
struct Cand {
    score: f32,
    left: usize,
    right: usize,
    len: usize,
}
impl Eq for Cand {}
impl Ord for Cand {
    fn cmp(&self, o: &Self) -> Ordering {
        self.score
            .partial_cmp(&o.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| o.left.cmp(&self.left))
    }
}
impl PartialOrd for Cand {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

pub struct SentencePiece {
    /// Mergeable pieces (normal + user-defined): piece -> (id, score).
    pieces: HashMap<String, (i32, f32)>,
    user: UserMatcher,
    bytes: [i32; 256],
    unk_id: i32,
    byte_fallback: bool,
    norm: Normalizer,
}

impl SentencePiece {
    pub fn open(path: &Path) -> Result<Self> {
        let data =
            std::fs::read(path).with_context(|| format!("failed to read {}", path.display()))?;
        Self::from_bytes(&data)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let mut pieces = HashMap::new();
        let mut user = Vec::new();
        let mut bytes = [-1i32; 256];
        let mut unk_id = 0;
        let mut model_type = 1u64; // unigram default
        let mut byte_fallback = false;
        let mut charsmap: &[u8] = &[];
        let (mut dummy, mut rmws, mut escape) = (true, true, true);

        let mut r = Reader::new(data);
        let mut id = 0i32;
        while let Some((num, f)) = r.next()? {
            match (num, f) {
                (1, Field::Bytes(b)) => {
                    let (mut p, mut score, mut ty) = (String::new(), 0f32, T_NORMAL);
                    let mut pr = Reader::new(b);
                    while let Some((n, f)) = pr.next()? {
                        match (n, f) {
                            (1, Field::Bytes(s)) => p = String::from_utf8(s.to_vec())?,
                            (2, Field::Fixed32(v)) => score = f32::from_bits(v),
                            (3, Field::Varint(v)) => ty = v as u32,
                            _ => {}
                        }
                    }
                    match ty {
                        T_UNKNOWN => unk_id = id,
                        T_CONTROL => {}
                        T_BYTE => {
                            if let Some(h) = p.strip_prefix("<0x").and_then(|s| s.strip_suffix('>'))
                            {
                                bytes[u8::from_str_radix(h, 16)? as usize] = id;
                            }
                        }
                        T_USER => {
                            user.push(p.clone());
                            pieces.insert(p, (id, score));
                        }
                        2..=6 if ty != T_NORMAL => {} // unused etc.: not mergeable
                        _ => {
                            pieces.insert(p, (id, score));
                        }
                    }
                    id += 1;
                }
                (2, Field::Bytes(b)) => {
                    let mut tr = Reader::new(b);
                    while let Some((n, f)) = tr.next()? {
                        match (n, f) {
                            (3, Field::Varint(v)) => model_type = v,
                            (35, Field::Varint(v)) => byte_fallback = v != 0,
                            _ => {}
                        }
                    }
                }
                (3, Field::Bytes(b)) => {
                    let mut nr = Reader::new(b);
                    while let Some((n, f)) = nr.next()? {
                        match (n, f) {
                            (2, Field::Bytes(c)) => charsmap = c,
                            (3, Field::Varint(v)) => dummy = v != 0,
                            (4, Field::Varint(v)) => rmws = v != 0,
                            (5, Field::Varint(v)) => escape = v != 0,
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        if model_type != 2 {
            bail!("unsupported SentencePiece model_type {model_type} (only BPE)");
        }
        let (trie, pool) = Normalizer::from_charsmap(charsmap)?;
        Ok(Self {
            pieces,
            user: UserMatcher { pieces: user },
            bytes,
            unk_id,
            byte_fallback,
            norm: Normalizer {
                trie,
                pool,
                add_dummy_prefix: dummy,
                remove_extra_whitespaces: rmws,
                escape_whitespaces: escape,
            },
        })
    }

    /// Equivalent of Python `sp.encode(text)` (ids only).
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let s = self.norm.normalize(text, &self.user);
        if s.is_empty() {
            return Vec::new();
        }
        // Initial symbols: one per char, user-defined symbols are atomic and frozen.
        let sb = s.as_bytes();
        let mut syms: Vec<(usize, usize, bool)> = Vec::new(); // (start, end, frozen)
        let mut i = 0;
        while i < sb.len() {
            let (len, frozen) = match self.user.longest(&sb[i..]) {
                Some(l) => (l, true),
                None => (s[i..].chars().next().unwrap().len_utf8(), false),
            };
            syms.push((i, i + len, frozen));
            i += len;
        }
        let n = syms.len();
        let mut prev: Vec<isize> = (0..n as isize).map(|k| k - 1).collect();
        let mut next: Vec<isize> = (0..n as isize)
            .map(|k| if k + 1 < n as isize { k + 1 } else { -1 })
            .collect();
        let mut heap = BinaryHeap::new();

        let push =
            |heap: &mut BinaryHeap<Cand>, syms: &[(usize, usize, bool)], l: isize, r: isize| {
                if l < 0 || r < 0 {
                    return;
                }
                let (a, b) = (syms[l as usize], syms[r as usize]);
                if a.2 || b.2 {
                    return;
                }
                if let Some(&(_, score)) = self.pieces.get(&s[a.0..b.1]) {
                    heap.push(Cand {
                        score,
                        left: l as usize,
                        right: r as usize,
                        len: b.1 - a.0,
                    });
                }
            };
        for k in 1..n as isize {
            push(&mut heap, &syms, k - 1, k);
        }
        while let Some(c) = heap.pop() {
            let (a, b) = (syms[c.left], syms[c.right]);
            if a.0 == a.1 || b.0 == b.1 || (a.1 - a.0) + (b.1 - b.0) != c.len {
                continue; // stale
            }
            syms[c.left].1 = b.1;
            syms[c.right] = (b.1, b.1, false);
            let nr = next[c.right];
            next[c.left] = nr;
            if nr >= 0 {
                prev[nr as usize] = c.left as isize;
            }
            push(&mut heap, &syms, prev[c.left], c.left as isize);
            push(&mut heap, &syms, c.left as isize, nr);
        }

        let mut ids = Vec::new();
        let mut k = 0isize;
        while k >= 0 {
            let (a, b, _) = syms[k as usize];
            let p = &s[a..b];
            match self.pieces.get(p) {
                Some(&(id, _)) => ids.push(id),
                None if self.byte_fallback && p.bytes().all(|x| self.bytes[x as usize] >= 0) => {
                    ids.extend(p.bytes().map(|x| self.bytes[x as usize]));
                }
                None => ids.push(self.unk_id),
            }
            k = next[k as usize];
        }
        ids
    }
}
