# CantoTTS Desktop

Native Tauri desktop app for CantoTTS Cantonese text-to-speech. The speech engine is the in-process Rust crate `crates/canto-tts-core` — there is no Python or sidecar process involved.

## Prerequisites

- Node.js 20+
- Rust stable toolchain
- Tauri system dependencies: https://tauri.app/start/prerequisites/
- Python 3 (for the g2p data fetch script only; stdlib-only, no pip packages)

## Development

```bash
cd desktop && npm ci
python3 ../scripts/fetch_g2p_data.py   # downloads the g2p data bundled as a Tauri resource into src-tauri/resources/g2p-data
npx tauri dev
```

## Build

```bash
npx tauri build
```

## Model download

On first launch the app downloads the ~730 MB model from HuggingFace (`typangaa/canto-tts-nano`) into the app data directory. A HuggingFace token can be set in the Settings tab (needed for gated access or higher rate limits).

## Optional dev overrides

- `CANTO_MODEL_DIR` — use a local model directory and skip the download.
- `CANTO_G2P_DATA` — use a local g2p data directory instead of the bundled resource.

## Releasing

1. Bump version in these four files:
   - `desktop/src-tauri/tauri.conf.json`
   - `desktop/package.json`
   - `desktop/package-lock.json` (root and `packages[""]` entries)
   - `desktop/src-tauri/Cargo.toml`
2. Merge to main, then tag and push:
   ```bash
   git tag desktop-v<version> && git push origin desktop-v<version>
   ```
3. CI builds Linux (deb/AppImage/rpm), macOS arm64, Windows (msi/nsis) into a DRAFT GitHub release including `latest.json`. Publish the draft to make it the updater target.

**Dry run:** Actions → "CantoTTS Desktop..." → Run workflow with release unchecked uploads build artifacts only.

**Note:** `v*` tags are for the Python package on PyPI only.
