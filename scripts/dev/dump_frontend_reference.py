#!/usr/bin/env python3
"""Dump frontend reference data (g2p -> phoneme -> prepared text -> token ids)
for the Rust frontend parity test.

Usage: dump_frontend_reference.py <model_dir> [out.json]
"""
import json
import sys
from pathlib import Path

import canto_hk_g2p
from canto_tts.backends.base import safe_prepare_text
from canto_tts.backends.onnx_backend import _PhonemeEncoder
from canto_tts.core.cantophon import jyutping_to_string

SENTENCES = [
    "你好，今日天氣好好。",
    "我哋 send email 先",
    "我係香港人，我鍾意食點心。",
    "佢話聽日會落雨，記得帶遮。",
    "唔該晒！",
    "點解你咁遲先到㗎？",
    "「我唔知喎」，佢話。",
    "呢個價錢係 128 蚊，好抵啊",
    "電話號碼係 98765432。",
    "今日係2026年12月8號",
    "第一行\n第二行\r\n第三行",
    "好",
    "哦",
    "OK",
    "我部 iPhone 壞咗，要拎去 Apple Store 修理。",
    "Hello world, 你今日點呀?",
    "食咗飯未？",
    "我喺屋企睇緊電視 😀",
    "佢隻貓好得意；我好鍾意佢。",
    "咁樣唔係幾好喎……",
    "多謝晒，下次再嚟啦",
    "  前後有空格   同埋   多重空格  ",
    "喂，你而家喺邊度呀？我喺公司，一陣間返嚟。",
    "香港特別行政區政府宣布新措施",
    "行為係好重要，行路都要小心。",
    "六月十三日，廿三個人。",
    "我想買 3 個蘋果同 2 個橙",
    "今晚食乜嘢好呢？不如去茶餐廳啦！",
    "𠮷野家嘅牛丼好食",
    "BB 瞓覺喇，唔好嘈住佢",
    "我個 laptop 好慢，要 restart 先得",
    "呢本書好正，值得一睇。",
    "（笑）真係唔該晒你。",
    "其實我都唔知點算好，不過慢慢嚟吧。",
    "Wi-Fi 密碼係 abc123",
    "你識唔識講廣東話？識少少。",
    "朋友約咗我星期日去飲茶",
    "快啲啦，要遲到喇！",
    "嘩，咁貴！",
    "a",
]


def main() -> None:
    model_dir = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("frontend_ref.json")
    g2p = canto_hk_g2p.Pipeline()
    enc = _PhonemeEncoder(model_dir)
    rows = []
    for text in SENTENCES:
        jyut = g2p.convert(text)
        phoneme = jyutping_to_string(jyut)
        try:
            prepared = safe_prepare_text(phoneme)
        except ValueError:
            prepared = None
        ids = enc.encode(prepared) if prepared is not None else None
        rows.append({"text": text, "jyutping": jyut, "phoneme": phoneme,
                     "prepared": prepared, "ids": ids})
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
