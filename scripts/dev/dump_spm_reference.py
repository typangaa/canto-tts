"""Dump a fuzz-style SentencePiece reference (strings + Python sp.encode ids).

Usage: python scripts/dev/dump_spm_reference.py <model_dir> <out.json>
"""
import json
import random
import sys
import unicodedata
from pathlib import Path

import sentencepiece as spm

model_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
sp = spm.SentencePieceProcessor(model_file=str(model_dir / "tokenizer.model"))
rnd = random.Random(20261209)

words = ("the quick brown fox jumps over lazy dog Hello World OK Python Rust ONNX TTS Cantonese "
         "don't can't I'm you're it's we'll NASA iPhone McDonald's O'Neil naïve café résumé "
         "Zürich São Paulo Ångström").split()
urls = ["https://example.com/a?b=1&c=2#x", "http://localhost:8080/api/v1", "www.google.com",
        "ftp://files.host.org/pub/file.tar.gz", "foo.bar@example.co.uk", "a_b-c+d@mail.com"]
nums = ["0", "42", "3.14159", "1,234,567", "99.9%", "-17", "+3", "1e10", "0x1F", "2026-12-09",
        "12:30", "$5.99", "€100", "¥1000", "100%", "½", "①②③", "1/2", "10^3", "007"]
punct = list("!?,.;:'\"()[]{}<>-_/\\|@#$%^&*+=~`") + list("！？，。；：、「」『』（）【】《》〈〉—…～·・“”‘’")
cjk = ["你好", "香港", "粵語", "今日天氣好好", "我哋去食飯", "日本語", "ひらがな", "カタカナ", "한국어",
       "漢字", "𠮷野家", "𪚥", "喺", "嘅", "咗", "嘢", "冇", "唔係", "龘", "㐀"]
emoji = ["😀", "🎉", "👍🏽", "❤️", "🇭🇰", "👨‍👩‍👧‍👦", "🤖", "🐱", "✨", "☃", "🏳️‍🌈", "🔥🔥🔥"]
rare = ["\U0001F9FF", "​", "‍", "﻿", "\u0000", "\u0001", "\u007f", "\u0085", "­",
        "", "\U000f0000", "\U0010fffd", "ꙮ", "ᚠᚢᚦ", "𓀀", "Ꜳ", "ﷺ", "ﬃ", "ǆ", "ℌ", "㌀", "㍿",
        " ", " ", " ", " ", " ", " ", " ", " ", " ",
        " ", "　", "\t", "\n", "\r", "\x0b", "\x0c", "᠎", "؜", "‎", "‏"]
fullwidth = ["Ｈｅｌｌｏ", "ＡＢＣ１２３", "ｔｅｓｔ！", "ＯＫ", "ｈｔｔｐ：／／ｅｘ．ｃｏｍ", "ｱｲｳｴｵ", "ｶﾞ", "㈱", "㎏", "℃",
             "ﾊﾟﾋﾟﾌﾟ"]
combining = ["é", "ä", "ñ", "́", "ố", "ก็", "है", "각", "각",
             "Å", "Å", "ﬁ", "é", "ǖ", "ǖ"]
user_def = [p.piece for p in __import__("sentencepiece.sentencepiece_model_pb2", fromlist=["x"]).ModelProto.FromString(
    (model_dir / "tokenizer.model").read_bytes()).pieces if p.type == 4]
specials = ["<0x41>", "<unk>", "<s>", "</s>", "<pad>", "▁", "▁▁", "▁hello", "a▁b"] + user_def
spaces = [" ", "  ", "   ", " ", "   ", "\t", " \t ", "　", " ", "\n", " \n "]

pool = words + urls + nums + punct + cjk + emoji + rare + fullwidth + combining + specials
items = []
items += pool + [w.upper() for w in words] + [w.lower() for w in words] + [w.title() for w in words]
items += [" ", "", "  ", " OK ", "OK", "  hello  world  ", "hello world", "a\tb", "\ta", "b\t", "a\nb"]
items += [s + w + s2 for w in ["OK", "hello", "你好"] for s in spaces for s2 in ["", " ", "　"]]
items += [" ".join(rnd.choice(words) for _ in range(rnd.randint(2, 12))) + rnd.choice(["", ".", "!", "?", " "])
          for _ in range(150)]
items += [rnd.choice(words) + rnd.choice(["-", "_", "/", ".", ",", "'", "’"]) + rnd.choice(words) for _ in range(80)]
items += [rnd.choice(nums) + rnd.choice(["", " ", "%", "px", "kg"]) + rnd.choice(words) for _ in range(60)]
# random concatenations of anything, with random spacing
sep = ["", "", " ", " ", "  ", " ", "\t", "　"]
for _ in range(600):
    n = rnd.randint(2, 6)
    items.append("".join(rnd.choice(pool) + rnd.choice(sep) for _ in range(n)))
# random unicode scalars (forces byte fallback / unknowns)
def rc():
    r = rnd.random()
    lo, hi = rnd.choice([(0x20, 0x7e), (0xa0, 0x24f), (0x370, 0x52f), (0x900, 0xdff), (0x1e00, 0x1fff),
                         (0x2000, 0x2bff), (0x3000, 0x33ff), (0x4e00, 0x9fff), (0xa000, 0xd7a3),
                         (0xf900, 0xfffd), (0x10000, 0x1ffff), (0x20000, 0x2ffff)])
    c = chr(rnd.randint(lo, hi))
    return c if not (0xd800 <= ord(c) <= 0xdfff) else "x"
for _ in range(400):
    items.append("".join(rc() for _ in range(rnd.randint(1, 15))))
for _ in range(200):
    items.append(unicodedata.normalize(rnd.choice(["NFD", "NFKD", "NFC"]), rnd.choice(words) + rnd.choice(pool)))

items = list(dict.fromkeys(items))
rows = [{"text": t, "ids": sp.encode(t)} for t in items]
out.write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print(len(rows), "rows,", sum(len(r["ids"]) for r in rows), "ids ->", out)
