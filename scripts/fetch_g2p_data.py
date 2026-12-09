#!/usr/bin/env python3
"""Fetch the canto-hk-g2p data files bundled as a Tauri resource.

Downloads the manylinux x86_64 wheel of canto-hk-g2p from PyPI, verifies its
SHA-256 digest, and extracts the platform-independent data files (the wheel is
large mainly because of unused optional extras) into
desktop/src-tauri/resources/g2p-data.

Stdlib only; Python >= 3.9.
"""

import argparse
import hashlib
import io
import json
import os
import sys
import urllib.error
import urllib.request
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DEST = os.path.join(REPO_ROOT, "desktop", "src-tauri", "resources", "g2p-data")


def die(msg):
    print("error: {}".format(msg), file=sys.stderr)
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default="2.6.1", help="canto-hk-g2p version to fetch")
    parser.add_argument("--dest", default=DEFAULT_DEST, help="destination directory for the data files")
    args = parser.parse_args()

    meta_url = "https://pypi.org/pypi/canto-hk-g2p/{}/json".format(args.version)
    req = urllib.request.Request(meta_url, headers={"User-Agent": "canto-tts-fetch-g2p"})
    try:
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError) as e:
        die("failed to fetch package metadata from {}: {}".format(meta_url, e))

    entry = None
    for candidate in data.get("urls", []):
        if candidate.get("packagetype") != "bdist_wheel":
            continue
        filename = candidate.get("filename", "")
        if "manylinux" in filename and "x86_64" in filename:
            entry = candidate
            break
    if entry is None:
        die("no manylinux x86_64 bdist_wheel found for canto-hk-g2p {}".format(args.version))

    wheel_url = entry["url"]
    expected_sha256 = entry.get("digests", {}).get("sha256", "")
    req = urllib.request.Request(wheel_url, headers={"User-Agent": "canto-tts-fetch-g2p"})
    try:
        with urllib.request.urlopen(req) as resp:
            wheel_bytes = resp.read()
    except (urllib.error.URLError, OSError) as e:
        die("failed to download {}: {}".format(wheel_url, e))

    actual_sha256 = hashlib.sha256(wheel_bytes).hexdigest()
    if actual_sha256 != expected_sha256:
        die(
            "SHA-256 mismatch for {}: expected {}, got {}".format(
                wheel_url, expected_sha256, actual_sha256
            )
        )

    try:
        zf = zipfile.ZipFile(io.BytesIO(wheel_bytes))
    except zipfile.BadZipFile as e:
        die("downloaded file is not a valid zip archive: {}".format(e))

    os.makedirs(args.dest, exist_ok=True)
    count = 0
    total_bytes = 0
    for member in zf.infolist():
        if member.is_dir() or not member.filename.startswith("canto_hk_g2p/data/"):
            continue
        basename = os.path.basename(member.filename)
        target = os.path.join(args.dest, basename)
        with zf.open(member) as src, open(target, "wb") as dst:
            while True:
                chunk = src.read(1024 * 1024)
                if not chunk:
                    break
                dst.write(chunk)
                total_bytes += len(chunk)
        count += 1

    if count == 0:
        die("no data files found under canto_hk_g2p/data/ in the wheel")

    print(
        "extracted {} files, {:.1f} MB to {}".format(count, total_bytes / (1024 * 1024), args.dest)
    )


if __name__ == "__main__":
    main()
