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
