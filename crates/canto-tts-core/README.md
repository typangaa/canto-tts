# canto-tts-core

Rust-native engine for [canto-tts](https://github.com/typangaa/canto-tts): Cantonese (HK)
text-to-speech on ONNX Runtime, with a Cantonese G2P frontend, SentencePiece tokenizer,
voice cloning from a short reference clip, and a desktop-friendly API (typed errors,
cancellation, progress, sentence chunking). No Python at run time.

The building blocks (`frontend`, `spm`, `manifest`, `session`, `generate`, `sampling`, `rng`,
`codec`, `audio`) are parity-tested against the Python implementation; `engine` is the layer
meant for applications.

## API overview

| Item | Purpose |
|------|---------|
| `EngineConfig { model_dir, g2p_data_dir, threads, spinning, shared_thread_pool }` | how to load; `EngineConfig::new(model_dir, g2p_dir)` has sane defaults |
| `CantoTts::load(&cfg) -> Result<CantoTts, EngineError>` | load model + frontend; `CantoTts` is `Send + Sync` |
| `tts.phonemize(text)` | text to phoneme string |
| `tts.encode_reference(path) -> VoiceRef` | encode a reference clip once (wav, mp3, flac, ogg/vorbis, aac, m4a; **Opus is not supported** and is rejected by name); `VoiceRef` is a cheap `Arc` handle |
| `tts.synthesize(&SynthRequest, &SynthControl) -> SynthOutput` | the one synthesis call |
| `SynthRequest { text, voice, params, seed, quality, chunking }` | `SynthRequest::new(text)` fills defaults |
| `SynthControl { cancel: CancelToken, progress }` | cancellation + progress callback |
| `SynthOutput { audio, seed, chunks, truncated, wall_s }` | audio (48 kHz stereo f32, per the codec metadata: `sample_rate` 48000, `channels` 2), the seed actually used, per-chunk report |
| `EngineError` | `Cancelled`, `EmptyText`, `InvalidOptions`, `UnsupportedAudio`, `ReferenceTooShort`, `EmptyGeneration`, `Model`, `Io`, `Ort` |

Behaviour worth knowing:

* **Chunking** (default on): text is split at sentence ends (`。！？!?；;…`, newlines, `.` before
  whitespace), tiny fragments are merged into neighbours, sentences over `max_chunk_chars`
  (80) are split at commas, then at spaces, and finally hard at `max_chunk_chars` (preferring
  a CJK/ASCII transition, never inside an ASCII word), so nothing is left over-long. Merged
  chunks keep the original spacing; `.` after `Mr`/`Dr`/`U.S`/`e.g`/... is not a sentence end. A single sentence is passed through untouched, so it behaves
  exactly like a plain single call. Chunks are joined with `silence_ms` (150) of silence. One
  RNG stream (the seed) runs through the whole call.
* **Quality** `DurationFilter { max_attempts }` runs per chunk: up to N draws, keep the one
  whose duration is closest to the phoneme-length expectation, stop at the first draw inside
  0.5-1.8x. An empty draw counts as a failed draw. Not allowed with `SampleMode::Greedy`.
* **Cancellation** is checked every frame and between draws/chunks; `synthesize` then returns
  `Err(Cancelled)` within a frame or two.
* **Progress** fires at phase changes and after every frame. `(chunk, draw)` never decreases,
  `frame` never decreases within a draw. The callback runs on the synthesis thread while the
  model is locked: keep it quick. Calling `synthesize` / `encode_reference` from it returns
  `InvalidOptions` (it would deadlock); `phonemize` is fine. A panicking callback is caught
  and silenced for the rest of that call; the engine stays usable. **With `panic = "abort"`
  a callback panic aborts the whole process**, so keep the callback panic-free and, in an
  app, run `synthesize` via `spawn_blocking` and handle the `JoinError` (with unwinding
  panics enabled). Poisoned locks are recovered (the sessions carry no state between calls).
* **Concurrency**: one engine = one set of ONNX sessions, so `synthesize` calls are serialised.
  Share one `Arc<CantoTts>`. (ONNX Runtime allows a single environment per process; it is
  created on the first `load` and reused by later ones, so reloading a model is fine, but the
  shared thread-pool size/spinning are fixed by the first load: **restart the process to
  change the shared pool**. A later `load` that asks for a shared pool with different
  `threads`/`spinning` gets independent per-session pools instead and a warning on stderr.)
* **Idle CPU**: by default all sessions share one ONNX thread pool with spinning disabled, so
  the process does not burn CPU between calls.

```rust
use canto_tts_core::engine::*;

let tts = CantoTts::load(&EngineConfig::new("onnx_weights", "g2p-data"))?;
let voice = tts.encode_reference("my_voice.mp3".as_ref())?; // once, reuse for a batch

let mut req = SynthRequest::new("今日天氣好好。我哋去公園行下！");
req.voice = Voice::Reference(voice);
req.quality = Quality::duration_filter();
req.seed = Some(42);

let ctl = SynthControl {
    progress: Some(std::sync::Arc::new(|p| eprintln!("{:?} {}/{}", p.phase, p.chunk + 1, p.n_chunks))),
    ..SynthControl::default()
};
let out = tts.synthesize(&req, &ctl)?;
out.audio.write_wav("out.wav".as_ref())?;
println!("seed {} truncated {}", out.seed, out.truncated);
# Ok::<(), EngineError>(())
```

## CLI

```
cargo build --release --features cli
canto-tts --model-dir onnx_weights --g2p-data g2p-data -o out.wav --quality duration-filter \
          --ref voice.mp3 --report-json report.json "長段文字……"
```

Flags: `--model-dir/--g2p-data` (env `CANTO_MODEL_DIR` / `CANTO_G2P_DATA`), `-o`, `--ref`,
`--mode fixed|full|greedy`, `--seed`, `--quality none|duration-filter`, `--attempts`,
`--threads`, `--spin` (let ONNX worker threads busy-wait; faster, burns idle CPU),
`--per-session-pools` (one thread pool per session instead of the shared pool), `--no-chunk`,
`--silence-ms`, `--phonemize`, `--report-json`. Ctrl-C cancels
cleanly (a second Ctrl-C quits at once).

## Using from Tauri (D2)

* Keep **one** `Arc<CantoTts>` in Tauri's managed state (`app.manage(...)`); load it once at
  start-up (about a second) inside `spawn_blocking`.
* `load` and `synthesize` block for seconds: call them through
  `tauri::async_runtime::spawn_blocking`, never directly in a command's async body.
* Pass a `SynthControl` whose `progress` closure emits a Tauri event
  (`app.emit("tts-progress", payload)`); `Progress` is `Copy`, map it to a serde struct in the
  app. Keep the closure cheap (it is called per frame, about 12 per second of audio).
* Cancel: store the `CancelToken` per job in state; a `cancel_tts` command calls
  `token.cancel()`. `synthesize` then returns `EngineError::Cancelled`.
* AAC/M4A clips: encoder priming is trimmed (1024 frames assumed when the file does not report it); clips whose sample rate or channel count changes mid-stream are rejected.
* Encode a reference voice once with `encode_reference` and keep the `VoiceRef` (cheap clone)
  for the batch.
* Ship the **g2p data directory** and the **model directory** (`onnx_weights`) as bundled
  resources (`tauri.conf.json` -> `bundle.resources`) and resolve them with
  `app.path().resolve(..., BaseDirectory::Resource)` to build the `EngineConfig`.

```rust
let tts: Arc<CantoTts> = state.tts.clone();
let token = CancelToken::new();
state.jobs.lock().unwrap().insert(job_id, token.clone());
let app2 = app.clone();
let out = tauri::async_runtime::spawn_blocking(move || {
    let ctl = SynthControl {
        cancel: token,
        progress: Some(Arc::new(move |p| { let _ = app2.emit("tts-progress", ProgressDto::from(*p)); })),
    };
    tts.synthesize(&req, &ctl)
})
.await??;
```

## Tests

```
cargo test                      # unit tests; env-gated tests skip
cargo test --features cli
# with the model (use --release):
CANTO_MODEL_DIR=... CANTO_G2P_DATA=... CANTO_REF_DIR=... cargo test --release
```

`CANTO_REF_DIR` holds the Python reference dumps (`gen/`, `codec/`); parity tests skip when it
or the model is missing. `audio_decode` also needs `ffmpeg` on `PATH`.
