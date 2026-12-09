#!/usr/bin/env python3
"""Capture ONNX Runtime feed dicts and outputs for prefill and first decode_step calls.

This script monkey-patches `onnxruntime.InferenceSession.run` to intercept the FIRST call
to each of the two key TTS sessions (prefill and decode_step) during a single synthesis,
saving all inputs/outputs as .npy files plus a meta.json manifest. A Rust test can later
replay these captured tensors to check its ONNX Runtime outputs numerically match.

Usage example:
    python scripts/dev/dump_ort_reference.py --model-dir onnx_weights --out /tmp/spike_ref
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import onnxruntime as ort


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Capture ONNX Runtime inputs/outputs for prefill and decode_step sessions."
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Path to the ONNX bundle directory (containing browser_poc_manifest.json etc.)",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output directory for captured .npy files and meta.json",
    )
    parser.add_argument(
        "--text",
        default="多謝晒，今日天氣幾好。",
        help="Text to synthesize (default: '多謝晒，今日天氣幾好。')",
    )
    parser.add_argument(
        "--max-new-frames",
        type=int,
        default=2,
        help="Maximum new frames to generate (default: 2, we only need first decode step)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="Number of ONNX Runtime threads (default: 4)",
    )
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Storage for captured session data
    captures: Dict[str, Dict[str, Any]] = {}
    orig_run = ort.InferenceSession.run

    def patched_run(
        self: ort.InferenceSession,
        output_names: Optional[List[str]],
        input_feed: Dict[str, np.ndarray],
        run_options: Optional[Any] = None,
    ) -> List[np.ndarray]:
        """Intercept session.run to capture prefill and decode_step calls."""
        fname = os.path.basename(self._model_path)

        # Determine tag based on model filename
        if fname == "moss_tts_prefill.onnx":
            tag = "prefill"
        elif fname == "moss_tts_decode_step.onnx":
            tag = "decode_step"
        else:
            tag = None

        # Call original run first
        outputs = orig_run(self, output_names, input_feed, run_options)

        # Capture if this is a target session and not yet captured
        if tag is not None and tag not in captures:
            # Resolve output names
            resolved_output_names = output_names if output_names is not None else [
                o.name for o in self.get_outputs()
            ]

            # Create subdirectory for this tag
            tag_dir = out_dir / tag
            tag_dir.mkdir(parents=True, exist_ok=True)

            capture_meta: Dict[str, Any] = {
                "session_file": fname,
                "inputs": [],
                "outputs": [],
            }

            # Save all inputs
            for name, arr in input_feed.items():
                npy_path = tag_dir / f"in_{name}.npy"
                np.save(str(npy_path), np.ascontiguousarray(arr))
                capture_meta["inputs"].append({
                    "name": name,
                    "dtype": str(arr.dtype),
                    "shape": list(arr.shape),
                    "file": f"{tag}/in_{name}.npy",
                })

            # Save all outputs
            for idx, out_name in enumerate(resolved_output_names):
                arr = outputs[idx]
                npy_path = tag_dir / f"out_{out_name}.npy"
                np.save(str(npy_path), np.ascontiguousarray(arr))
                capture_meta["outputs"].append({
                    "name": out_name,
                    "dtype": str(arr.dtype),
                    "shape": list(arr.shape),
                    "file": f"{tag}/out_{out_name}.npy",
                })

            captures[tag] = capture_meta

        return outputs

    # Install the patched run method BEFORE constructing the backend
    ort.InferenceSession.run = patched_run

    try:
        # Import and construct the backend (this will create sessions)
        from canto_tts.backends.onnx_backend import OnnxBackend

        backend = OnnxBackend(args.model_dir, thread_count=args.threads)

        # Synthesize with greedy mode to ensure deterministic behavior
        sample_path = str(out_dir / "sample.wav")
        backend.synthesize(
            args.text,
            sample_path,
            sample_mode="greedy",
            max_new_frames=args.max_new_frames,
        )
    finally:
        # Restore original run method
        ort.InferenceSession.run = orig_run

    # Validate that both captures were made
    missing_tags = []
    for required_tag in ("prefill", "decode_step"):
        if required_tag not in captures:
            missing_tags.append(required_tag)

    if missing_tags:
        print(
            f"ERROR: Missing capture(s) for: {', '.join(missing_tags)}\n"
            f"This likely means the synthesis did not reach those sessions.",
            file=sys.stderr,
        )
        return 1

    # Write meta.json
    meta = {
        "text": args.text,
        "sample_mode": "greedy",
        "onnxruntime_version": ort.__version__,
        "captures": captures,
    }
    meta_path = out_dir / "meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # Print summary
    print(f"\nCaptured ONNX Runtime reference data to: {out_dir}")
    for tag in ("prefill", "decode_step"):
        cap = captures[tag]
        print(f"  {tag}: {len(cap['inputs'])} inputs, {len(cap['outputs'])} outputs")

    return 0


if __name__ == "__main__":
    sys.exit(main())
