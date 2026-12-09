#!/usr/bin/env python3
"""Dump generation-loop references (frames + consumed uniforms) for the Rust parity test.

For 3 sentences x 3 sample modes (greedy / fixed / full) runs the Python OrtCpuRuntime with
thread_count=1, logs every rng.random() draw and saves <out_dir>/<case>.json.

Usage: dump_generate_reference.py <model_dir> [out_dir] [--threads N] [--only case,case]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from canto_tts.backends.base import safe_prepare_text
from canto_tts.backends.onnx_backend import _PhonemeEncoder, _ort_cpu_runtime_module
from canto_tts.core.cantophon import text_to_string

SENTENCES = {
    "short": "食咗飯未？",
    "medium": "我哋今日去海洋公園玩，好開心呀。",
    "english": "我哋 send email 先",
}
MODES = ["greedy", "fixed", "full"]

# SDK defaults (OnnxBackend.synthesize)
PARAMS = dict(
    max_new_frames=375,
    text_temperature=0.3,
    text_top_p=1.0,
    text_top_k=50,
    audio_temperature=0.9,
    audio_top_p=0.9,
    audio_top_k=25,
    audio_repetition_penalty=1.0,
)


class LoggingRng:
    def __init__(self, seed: int):
        self._rng = np.random.default_rng(seed)
        self.draws: list[float] = []

    def random(self):
        v = self._rng.random()
        self.draws.append(float(v))
        return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir", nargs="?", default="/tmp/pilot/d1/ref/gen")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    only = set(filter(None, args.only.split(",")))

    rt = _ort_cpu_runtime_module().OrtCpuRuntime(model_dir=Path(args.model_dir), thread_count=args.threads)
    enc = _PhonemeEncoder(Path(args.model_dir))
    codes = rt.manifest["default_voice"]["prompt_audio_codes"]
    for name, text in SENTENCES.items():
        ids = enc.encode(safe_prepare_text(text_to_string(text)))
        rows = rt.build_voice_clone_request_rows(codes, ids)
        for mode in MODES:
            case = f"{name}_{mode}"
            if only and case not in only:
                continue
            rt.manifest["generation_defaults"].update(
                sample_mode=mode, do_sample=mode != "greedy", **PARAMS
            )
            rt.rng = LoggingRng(1234)
            t0 = time.perf_counter()
            frames = rt.generate_audio_frames(rows)
            dt = time.perf_counter() - t0
            rec = {
                "case": case,
                "text": text,
                "text_token_ids": ids,
                "sample_mode": mode,
                "params": PARAMS,
                "frames": frames,
                "uniforms": rt.rng.draws,
                "py_seconds": dt,
                "threads": args.threads,
            }
            (out_dir / f"{case}.json").write_text(json.dumps(rec), encoding="utf-8")
            print(f"{case}: {len(frames)} frames, {len(rt.rng.draws)} uniforms, {dt:.2f}s "
                  f"({len(frames) / dt:.2f} frames/s, threads={args.threads})", flush=True)


if __name__ == "__main__":
    main()
