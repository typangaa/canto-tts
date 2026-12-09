#!/usr/bin/env python3
"""Dump codec references for the Rust parity test (tests/codec_parity.rs).

Writes into <out_dir> (default /tmp/pilot/d1/ref/codec):
  decode.json + decode_ch{0,1}.f32 + decode.wav : Python codec_decode of the frames in
      <gen_dir>/medium_fixed.json (from dump_generate_reference.py) and the WAV written by _write_wav.
  encode.json + ref_*.wav : reference clips (a Python-synthesized 48 kHz stereo clip, plus mono 48k,
      24k and 16k versions) and the codes OnnxBackend.encode_reference_audio returns for each.

Usage: dump_codec_reference.py <model_dir> [out_dir] [--gen-dir DIR]
"""
import argparse
import json
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from canto_tts.backends.onnx_backend import OnnxBackend, _write_wav


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out_dir", nargs="?", default="/tmp/pilot/d1/ref/codec")
    ap.add_argument("--gen-dir", default="/tmp/pilot/d1/ref/gen")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    be = OnnxBackend(args.model_dir, thread_count=1)
    rt = be._runtime
    sr = int(rt.codec_meta["codec_config"]["sample_rate"])

    # ---- decode ----
    rec = json.loads((Path(args.gen_dir) / "medium_fixed.json").read_text())
    frames = rec["frames"]
    chans, n = rt.decode_full_audio(frames)
    for i, c in enumerate(chans):
        np.asarray(c, dtype=np.float32).tofile(out / f"decode_ch{i}.f32")
    merged = np.stack([np.asarray(c, dtype=np.float32) for c in chans], axis=1)
    _write_wav(out / "decode.wav", merged, sr)
    (out / "decode.json").write_text(json.dumps({"frames": frames, "samples": int(n), "channels": len(chans), "sample_rate": sr}))

    # ---- encode ----
    stereo = merged  # (samples, 2) float32 @ 48k, as synthesized by the model
    clips = {"stereo48": stereo, "mono48": stereo.mean(axis=1, keepdims=True).astype(np.float32)}
    for target in (24000, 16000):
        d = gcd(target, sr)
        clips[f"mono{target // 1000}"] = resample_poly(clips["mono48"], target // d, sr // d, axis=0).astype(np.float32)
    res = {}
    for name, wav in clips.items():
        rate = {"stereo48": sr, "mono48": sr, "mono24": 24000, "mono16": 16000}[name]
        path = out / f"ref_{name}.wav"
        _write_wav(path, wav, rate)
        codes = be.encode_reference_audio(path)
        res[name] = {"path": str(path), "codes": codes}
        print(name, rate, len(codes), "code frames")
    (out / "encode.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main()
