//! High-level engine: text (+ optional reference voice) -> audio.
//!
//! Mirrors `CantoTTS.synthesize` / `OnnxBackend.synthesize` / `quality.duration_filter_synthesize`
//! and adds what a desktop app needs on top: typed errors, cancellation, progress, sentence
//! chunking, reusable voice handles and a thread-safe handle ([`CantoTts`] is `Send + Sync`).
//!
//! ```no_run
//! use canto_tts_core::engine::*;
//! # fn main() -> Result<(), EngineError> {
//! let tts = CantoTts::load(&EngineConfig::new("onnx_weights", "g2p-data"))?;
//! let out = tts.synthesize(&SynthRequest::new("你好，歡迎使用粵語語音合成。"), &SynthControl::default())?;
//! out.audio.write_wav("out.wav".as_ref())?;
//! # Ok(()) }
//! ```

use std::cell::Cell;
use std::ops::ControlFlow;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::audio::Audio;
use crate::audio_in::read_audio;
use crate::chunker::{split_text, DEFAULT_MAX_CHUNK_CHARS};
use crate::codec::{decode_to_audio, encode_reference_samples};
use crate::frontend::{safe_prepare_text, Frontend};
use crate::generate::{generate_frames, GenerationParams, SampleMode};
use crate::manifest::ModelBundle;
use crate::quality::{expected_duration_seconds, run_duration_filter, DEFAULT_MAX_ATTEMPTS};
use crate::rng::SeededRng;
use crate::session::{SessionOptions, Sessions};

pub use crate::error::EngineError;
use crate::error::Result;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// How to load the engine.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// ONNX bundle directory (`browser_poc_manifest.json`, `tokenizer.model`, ...).
    pub model_dir: PathBuf,
    /// `canto-hk-g2p` data directory.
    pub g2p_data_dir: PathBuf,
    /// ONNX Runtime intra-op threads (size of the shared pool). Default 4.
    pub threads: usize,
    /// Let ONNX Runtime worker threads busy-wait between ops. Default `false`: a little
    /// slower per frame in the best case, but no idle CPU burn between calls.
    pub spinning: bool,
    /// Share one thread pool between all ONNX sessions (default) instead of one pool each.
    pub shared_thread_pool: bool,
}

impl EngineConfig {
    pub fn new(model_dir: impl Into<PathBuf>, g2p_data_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            g2p_data_dir: g2p_data_dir.into(),
            threads: 4,
            spinning: false,
            shared_thread_pool: true,
        }
    }
}

// ---------------------------------------------------------------------------
// Request / control / output types
// ---------------------------------------------------------------------------

/// Draw selection strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Quality {
    /// A single draw.
    #[default]
    None,
    /// Up to `max_attempts` draws per chunk, keep the one closest to the phoneme-length
    /// expectation (window 0.5-1.8, early stop, least-bad fallback).
    DurationFilter { max_attempts: usize },
}

impl Quality {
    pub fn duration_filter() -> Self {
        Quality::DurationFilter {
            max_attempts: DEFAULT_MAX_ATTEMPTS,
        }
    }
}

/// Encoded reference voice: prompt codes behind an `Arc`, so cloning is free. Encode once
/// with [`CantoTts::encode_reference`] and reuse it for a whole batch.
#[derive(Debug, Clone)]
pub struct VoiceRef(Arc<VoiceRefInner>);

#[derive(Debug)]
struct VoiceRefInner {
    codes: Vec<Vec<i32>>,
    source: Option<PathBuf>,
}

impl VoiceRef {
    /// Prompt audio codes, `[frames][num_quantizers]`.
    pub fn codes(&self) -> &[Vec<i32>] {
        &self.0.codes
    }
    pub fn n_frames(&self) -> usize {
        self.0.codes.len()
    }
    /// File the voice was encoded from.
    pub fn source(&self) -> Option<&Path> {
        self.0.source.as_deref()
    }
}

/// Which voice to speak with.
#[derive(Debug, Clone, Default)]
pub enum Voice {
    /// The default voice baked into the model bundle.
    #[default]
    Default,
    Reference(VoiceRef),
}

/// Sentence chunking of long text (see [`crate::chunker`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunking {
    pub enabled: bool,
    /// Silence inserted between chunks, in milliseconds.
    pub silence_ms: u32,
    /// Cap on the characters of one chunk (0 = no cap).
    pub max_chunk_chars: usize,
}

impl Default for Chunking {
    fn default() -> Self {
        Self {
            enabled: true,
            silence_ms: 150,
            max_chunk_chars: DEFAULT_MAX_CHUNK_CHARS,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SynthRequest {
    pub text: String,
    pub voice: Voice,
    pub params: GenerationParams,
    /// RNG seed; time-derived when `None` (the used seed is reported in [`SynthOutput::seed`]).
    pub seed: Option<u64>,
    pub quality: Quality,
    pub chunking: Chunking,
}

impl SynthRequest {
    /// Default voice, default parameters, chunking on, no quality filter.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            voice: Voice::Default,
            params: GenerationParams::default(),
            seed: None,
            quality: Quality::None,
            chunking: Chunking::default(),
        }
    }
}

/// Cooperative cancellation flag; clones share the same flag.
#[derive(Debug, Clone, Default)]
pub struct CancelToken(Arc<AtomicBool>);

impl CancelToken {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
    /// Clear the flag so the token can be reused.
    pub fn reset(&self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Chunk text -> tokens -> request rows.
    Preparing,
    /// Autoregressive frame generation.
    Generating,
    /// Codec decoding of the generated frames.
    Decoding,
    /// The whole request is finished.
    Done,
}

/// Progress snapshot. Indices are 0-based. `(chunk, draw)` never decreases; within one
/// `(chunk, draw)` the `frame` count never decreases. `frame` is the number of frames
/// generated so far; `max_frames` the per-draw cap. `max_draws` is the draw budget of a chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    pub chunk: usize,
    pub n_chunks: usize,
    pub draw: usize,
    pub max_draws: usize,
    pub frame: usize,
    pub max_frames: usize,
    pub phase: Phase,
}

pub type ProgressFn = Arc<dyn Fn(&Progress) + Send + Sync>;

/// Cancellation and progress reporting for one `synthesize` call.
#[derive(Clone, Default)]
pub struct SynthControl {
    pub cancel: CancelToken,
    /// Called at phase changes and after every generated frame. It runs on the synthesis
    /// thread while the model sessions are locked: keep it fast. Calling `synthesize` or
    /// `encode_reference` from it returns [`EngineError::InvalidOptions`] instead of
    /// deadlocking (`phonemize` is fine). A panic is caught and silences further callbacks of
    /// that call (with `panic = "abort"` it aborts the process instead).
    pub progress: Option<ProgressFn>,
}

impl SynthControl {
    pub fn with_cancel(cancel: CancelToken) -> Self {
        Self {
            cancel,
            progress: None,
        }
    }
}

/// Per-chunk bookkeeping.
#[derive(Debug, Clone)]
pub struct ChunkReport {
    pub text: String,
    pub phoneme: String,
    /// Duration of the kept draw, seconds.
    pub duration_s: f64,
    /// Phoneme-length expectation, seconds.
    pub expected_s: f64,
    /// Draws taken for this chunk.
    pub draws: usize,
    /// The kept draw hit `max_new_frames` (probably cut off).
    pub truncated: bool,
}

#[derive(Debug, Clone)]
pub struct SynthOutput {
    pub audio: Audio,
    /// Seed actually used (also when it was time-derived).
    pub seed: u64,
    pub chunks: Vec<ChunkReport>,
    /// Any chunk hit `max_new_frames`.
    pub truncated: bool,
    pub wall_s: f64,
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

type RefKey = (PathBuf, u128, u64);

/// Seconds of reference audio ever used by the codec (it truncates to this).
const REF_MAX_SECONDS: f64 = 30.0;

pub struct CantoTts {
    frontend: Frontend,
    bundle: ModelBundle,
    sessions: Mutex<Sessions>,
    ref_cache: Mutex<Option<(RefKey, VoiceRef)>>,
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<CantoTts>();
    assert_send_sync::<VoiceRef>();
    assert_send_sync::<SynthControl>();
};

/// Lock a mutex, recovering from poisoning: the guarded state (ONNX sessions, a cache entry)
/// is stateless between calls, so a panic in another call cannot have left it inconsistent.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

thread_local! {
    /// Set while a progress callback runs on this thread; the engine refuses re-entrant calls
    /// (they would deadlock on the sessions lock).
    static IN_PROGRESS_CB: Cell<bool> = const { Cell::new(false) };
}

fn reject_reentrancy() -> Result<()> {
    if IN_PROGRESS_CB.with(Cell::get) {
        return Err(EngineError::InvalidOptions(
            "engine called from its own progress callback".into(),
        ));
    }
    Ok(())
}

/// Resets [`IN_PROGRESS_CB`] on drop, also when the callback unwinds.
struct CbGuard;

impl CbGuard {
    fn enter() -> Self {
        IN_PROGRESS_CB.with(|c| c.set(true));
        CbGuard
    }
}

impl Drop for CbGuard {
    fn drop(&mut self) {
        IN_PROGRESS_CB.with(|c| c.set(false));
    }
}

/// Progress emitter that survives panicking callbacks.
struct Sink<'a> {
    cb: Option<&'a ProgressFn>,
    dead: bool,
    last: Option<Progress>,
}

impl Sink<'_> {
    fn emit(&mut self, p: Progress) {
        self.last = Some(p);
        if self.dead {
            return;
        }
        if let Some(cb) = self.cb {
            let _guard = CbGuard::enter();
            if catch_unwind(AssertUnwindSafe(|| cb(&p))).is_err() {
                self.dead = true;
            }
        }
    }
}

impl CantoTts {
    pub fn load(cfg: &EngineConfig) -> Result<Self> {
        let bundle = ModelBundle::load(&cfg.model_dir)?;
        let frontend = Frontend::load(&cfg.model_dir, &cfg.g2p_data_dir)?;
        let sessions = Sessions::load_with(
            &bundle,
            &SessionOptions {
                intra_threads: cfg.threads,
                spinning: cfg.spinning,
                shared_pool: cfg.shared_thread_pool,
            },
        )?;
        Ok(Self {
            frontend,
            bundle,
            sessions: Mutex::new(sessions),
            ref_cache: Mutex::new(None),
        })
    }

    pub fn bundle(&self) -> &ModelBundle {
        &self.bundle
    }

    pub fn frontend(&self) -> &Frontend {
        &self.frontend
    }

    /// Sample rate of the produced audio.
    pub fn sample_rate(&self) -> u32 {
        self.bundle.codec_meta.codec_config.sample_rate
    }

    /// Text -> space-joined phoneme tokens (the string used for duration expectations).
    pub fn phonemize(&self, text: &str) -> Result<String> {
        Ok(self.frontend.phonemize(text))
    }

    /// Encode a reference clip (wav, mp3, flac, ogg/vorbis, aac, m4a) to a reusable voice.
    /// A one-entry cache keyed by (path, mtime, size) makes repeated calls free.
    pub fn encode_reference(&self, path: &Path) -> Result<VoiceRef> {
        reject_reentrancy()?;
        let key: Option<RefKey> = std::fs::metadata(path).ok().map(|m| {
            let mtime = m
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            (path.to_path_buf(), mtime, m.len())
        });
        if let (Some(k), Some((ck, v))) = (&key, lock(&self.ref_cache).as_ref()) {
            if ck == k {
                return Ok(v.clone());
            }
        }
        // decode outside the sessions lock (can take a while for long mp3s)
        let (chans, sr) = read_audio(path, REF_MAX_SECONDS)?;
        let codes = {
            let mut sessions = lock(&self.sessions);
            encode_reference_samples(&mut sessions, &self.bundle, chans, sr)?
        };
        let voice = VoiceRef(Arc::new(VoiceRefInner {
            codes,
            source: Some(path.to_path_buf()),
        }));
        if let Some(k) = key {
            *lock(&self.ref_cache) = Some((k, voice.clone()));
        }
        Ok(voice)
    }

    /// Synthesize `req.text`; see [`SynthRequest`] / [`SynthControl`].
    ///
    /// Calls on one engine are serialised (one set of ONNX sessions); the lock is released
    /// between chunks and draws, so a cancelled call frees the engine promptly.
    pub fn synthesize(&self, req: &SynthRequest, ctl: &SynthControl) -> Result<SynthOutput> {
        reject_reentrancy()?;
        let t0 = Instant::now();
        if req.quality != Quality::None && req.params.sample_mode == SampleMode::Greedy {
            return Err(EngineError::InvalidOptions(
                "quality modes redraw and keep the best candidate, which cannot help with \
                 sample_mode='greedy' (deterministic, every redraw is identical); use quality \
                 none with greedy, or pick another mode"
                    .into(),
            ));
        }
        if !req.text.chars().any(char::is_alphanumeric) {
            return Err(EngineError::EmptyText);
        }
        let texts: Vec<String> = if req.chunking.enabled {
            split_text(&req.text, req.chunking.max_chunk_chars)
        } else {
            vec![req.text.clone()]
        };
        let n_chunks = texts.len();

        let prompt_codes: &[Vec<i32>] = match &req.voice {
            Voice::Default => self
                .bundle
                .manifest
                .default_voice
                .prompt_audio_codes
                .as_slice(),
            Voice::Reference(v) => v.codes(),
        };

        let seed = req.seed.unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x5eed)
        });
        let mut rng = SeededRng::new(seed);
        let max_draws = match req.quality {
            Quality::None => 1,
            Quality::DurationFilter { max_attempts } => max_attempts.max(1),
        };
        let max_frames = req.params.max_new_frames;
        let mut sink = Sink {
            cb: ctl.progress.as_ref(),
            dead: false,
            last: None,
        };
        let check_cancel = || -> Result<()> {
            if ctl.cancel.is_cancelled() {
                Err(EngineError::Cancelled)
            } else {
                Ok(())
            }
        };

        let sr = self.sample_rate();
        let mut joined: Option<Audio> = None;
        let mut reports: Vec<ChunkReport> = Vec::with_capacity(n_chunks);

        for (ci, text) in texts.iter().enumerate() {
            check_cancel()?;
            let prog = |draw: usize, frame: usize, phase: Phase| Progress {
                chunk: ci,
                n_chunks,
                draw,
                max_draws,
                frame,
                max_frames,
                phase,
            };
            sink.emit(prog(0, 0, Phase::Preparing));
            let phoneme = self.frontend.phonemize(text);
            let expected = expected_duration_seconds(&phoneme);
            let token_ids = self
                .frontend
                .encoder()
                .encode(&safe_prepare_text(&phoneme)?)?;
            let rows = self
                .bundle
                .build_voice_clone_request_rows(prompt_codes, &token_ids)?;

            let selection = run_duration_filter(
                expected,
                max_draws,
                req.quality != Quality::None,
                |draw| -> Result<Option<(f64, (Audio, usize))>> {
                    check_cancel()?;
                    sink.emit(prog(draw, 0, Phase::Generating));
                    let mut sessions = lock(&self.sessions);
                    let mut on_frame = |i: usize, _f: &[i32]| {
                        sink.emit(prog(draw, i + 1, Phase::Generating));
                        if ctl.cancel.is_cancelled() {
                            ControlFlow::Break(())
                        } else {
                            ControlFlow::Continue(())
                        }
                    };
                    let frames = generate_frames(
                        &mut sessions,
                        &self.bundle,
                        &rows,
                        &req.params,
                        &mut rng,
                        Some(&mut on_frame),
                    )?;
                    check_cancel()?;
                    if frames.is_empty() {
                        return Ok(None);
                    }
                    sink.emit(prog(draw, frames.len(), Phase::Decoding));
                    let audio = decode_to_audio(&mut sessions, &self.bundle, &frames)?;
                    Ok(Some((audio.duration_seconds(), (audio, frames.len()))))
                },
            )?
            .ok_or(EngineError::EmptyGeneration { chunk: ci })?;

            let (audio, n_frames) = selection.best;
            reports.push(ChunkReport {
                text: text.clone(),
                phoneme,
                duration_s: audio.duration_seconds(),
                expected_s: expected,
                draws: selection.durations.len(),
                truncated: n_frames >= max_frames,
            });
            joined = Some(match joined {
                None => audio,
                Some(mut acc) => {
                    let gap =
                        (sr as u64 * req.chunking.silence_ms as u64 / 1000) as usize * acc.channels;
                    acc.interleaved.resize(acc.interleaved.len() + gap, 0.0);
                    acc.interleaved.extend_from_slice(&audio.interleaved);
                    acc
                }
            });
        }
        let audio = joined.ok_or(EngineError::EmptyText)?;
        if let Some(last) = sink.last {
            sink.emit(Progress {
                phase: Phase::Done,
                ..last
            });
        }
        let truncated = reports.iter().any(|r| r.truncated);
        Ok(SynthOutput {
            audio,
            seed,
            chunks: reports,
            truncated,
            wall_s: t0.elapsed().as_secs_f64(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lock_recovers_from_poisoning() {
        let m = Arc::new(Mutex::new(5u32));
        let m2 = Arc::clone(&m);
        let _ = std::thread::spawn(move || {
            let _g = m2.lock().unwrap();
            panic!("poison");
        })
        .join();
        assert!(m.is_poisoned());
        assert_eq!(*lock(&m), 5);
    }

    #[test]
    fn reentrancy_flag_is_scoped_to_callback() {
        assert!(reject_reentrancy().is_ok());
        let cb: ProgressFn = Arc::new(|_| {
            assert!(matches!(
                reject_reentrancy(),
                Err(EngineError::InvalidOptions(_))
            ));
        });
        let mut sink = Sink {
            cb: Some(&cb),
            dead: false,
            last: None,
        };
        sink.emit(Progress {
            chunk: 0,
            n_chunks: 1,
            draw: 0,
            max_draws: 1,
            frame: 0,
            max_frames: 1,
            phase: Phase::Preparing,
        });
        assert!(!sink.dead);
        assert!(reject_reentrancy().is_ok());
    }
}
