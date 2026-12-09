#!/usr/bin/env python3
"""Dump voice-clone request rows (default baked voice) for the Rust parity test.

Usage: dump_request_rows_reference.py <model_dir> [out.json]
"""
import json
import sys
from pathlib import Path

from canto_tts.backends.base import safe_prepare_text
from canto_tts.backends.onnx_backend import _PhonemeEncoder, _ort_cpu_runtime_module
from canto_tts.core.cantophon import text_to_string

SENTENCES = ["你好，今日天氣好好。", "我哋 send email 先", "食咗飯未？"]


def main() -> None:
    model_dir = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("request_rows_ref.json")
    rt = _ort_cpu_runtime_module().OrtCpuRuntime(model_dir=model_dir, thread_count=1)
    enc = _PhonemeEncoder(model_dir)
    codes = rt.manifest["default_voice"]["prompt_audio_codes"]
    rows = []
    for text in SENTENCES:
        ids = enc.encode(safe_prepare_text(text_to_string(text)))
        req = rt.build_voice_clone_request_rows(codes, ids)
        rows.append({"text": text, "text_ids": ids,
                     "input_ids": req["inputIds"], "attention_mask": req["attentionMask"]})
    out.write_text(json.dumps(rows), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
