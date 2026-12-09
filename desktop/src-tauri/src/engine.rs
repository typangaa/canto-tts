//! Native TTS engine state, lifecycle management, synthesis, and binary response packing.

use std::fmt;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use canto_tts_core::engine::{
    CancelToken, CantoTts, Chunking, EngineConfig, EngineError, Phase as CorePhase,
    Progress as CoreProgress, Quality, SynthControl, SynthOutput, SynthRequest, Voice,
};
use canto_tts_core::generate::{GenerationParams, SampleMode};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tauri::path::BaseDirectory;
use tauri::{AppHandle, Emitter, Manager};

use crate::commands::read_hf_token;
use crate::model::{self, ModelError};

/// Bitmask for 53-bit JavaScript safe integers (`Number.MAX_SAFE_INTEGER`).
pub const JS_SAFE_SEED_MASK: u64 = (1u64 << 53) - 1;

/// Minimum interval between throttled `synth-progress` events (20 Hz).
const SYNTH_PROGRESS_THROTTLE: Duration = Duration::from_millis(50);

/// Lifecycle phase of the native TTS engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    Idle,
    Downloading,
    Loading,
    Ready,
    Error,
}

/// Engine status payload emitted on `engine-status` and returned by `get_engine_status`.
#[derive(Debug, Clone, Serialize)]
pub struct EngineStatus {
    pub phase: Phase,
    pub message: Option<String>,
    pub model_revision: Option<String>,
    pub model_dir: Option<String>,
    pub app_version: String,
    pub backend: &'static str,
}

impl Default for EngineStatus {
    fn default() -> Self {
        Self {
            phase: Phase::Idle,
            message: None,
            model_revision: None,
            model_dir: None,
            app_version: String::new(),
            backend: "rust-ort",
        }
    }
}

/// Machine-readable error codes returned by Tauri commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    Cancelled,
    EmptyText,
    InvalidOptions,
    UnsupportedAudio,
    ReferenceTooShort,
    EmptyGeneration,
    NotReady,
    Busy,
    Download,
    Io,
    Model,
    Internal,
}

/// Structured command error serialized to the frontend.
#[derive(Debug, Clone, Serialize)]
pub struct CmdError {
    pub code: ErrorCode,
    pub message: String,
}

impl CmdError {
    /// Creates a new [`CmdError`] with the given error code and message.
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
        }
    }
}

impl fmt::Display for CmdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl From<EngineError> for CmdError {
    fn from(err: EngineError) -> Self {
        let code = match &err {
            EngineError::Cancelled => ErrorCode::Cancelled,
            EngineError::EmptyText => ErrorCode::EmptyText,
            EngineError::InvalidOptions(_) => ErrorCode::InvalidOptions,
            EngineError::UnsupportedAudio(_) => ErrorCode::UnsupportedAudio,
            EngineError::ReferenceTooShort { .. } => ErrorCode::ReferenceTooShort,
            EngineError::EmptyGeneration { .. } => ErrorCode::EmptyGeneration,
            EngineError::Model(_) | EngineError::Ort(_) => ErrorCode::Model,
            EngineError::Io(_) => ErrorCode::Io,
        };
        Self::new(code, err.to_string())
    }
}

impl From<ModelError> for CmdError {
    fn from(err: ModelError) -> Self {
        let code = match &err {
            ModelError::Download(_) => ErrorCode::Download,
            ModelError::Io(_) => ErrorCode::Io,
        };
        Self::new(code, err.to_string())
    }
}

impl From<std::io::Error> for CmdError {
    fn from(err: std::io::Error) -> Self {
        Self::new(ErrorCode::Io, err.to_string())
    }
}

/// Tauri-managed state holding the loaded engine, status, and active cancellation token.
#[derive(Default)]
pub struct AppEngine {
    engine: Mutex<Option<Arc<CantoTts>>>,
    status: Mutex<EngineStatus>,
    starting: AtomicBool,
    cancel: Mutex<Option<(String, CancelToken)>>,
}

/// Sampling mode requested by the frontend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SynthSampleMode {
    Fixed,
    Full,
    Greedy,
}

impl SynthSampleMode {
    /// Returns the lowercase wire name for this sampling mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fixed => "fixed",
            Self::Full => "full",
            Self::Greedy => "greedy",
        }
    }
}

/// Quality filter mode requested by the frontend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SynthQuality {
    None,
    DurationFilter,
}

impl SynthQuality {
    /// Returns the lowercase wire name for this quality mode.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::DurationFilter => "duration_filter",
        }
    }
}

fn default_max_attempts() -> u32 {
    3
}

/// Arguments for the `synthesize` command.
#[derive(Debug, Clone, Deserialize)]
pub struct SynthArgs {
    pub request_id: String,
    pub text: String,
    pub sample_mode: SynthSampleMode,
    pub quality: SynthQuality,
    #[serde(default = "default_max_attempts")]
    pub max_attempts: u32,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub ref_audio_path: Option<String>,
}

/// Per-chunk metadata included in [`SynthMeta`].
#[derive(Debug, Clone, Serialize)]
pub struct ChunkMeta {
    pub text: String,
    pub phoneme: String,
    pub duration_s: f64,
    pub expected_s: Option<f64>,
    pub draws: usize,
    pub truncated: bool,
}

/// JSON metadata header packed at the start of the binary `synthesize` response.
#[derive(Debug, Clone, Serialize)]
pub struct SynthMeta {
    pub request_id: String,
    pub phonemes: String,
    pub latency_ms: u64,
    pub seed: u64,
    pub sample_rate: u32,
    pub channels: usize,
    pub duration_s: f64,
    pub truncated: bool,
    pub sample_mode: String,
    pub quality: String,
    pub chunks: Vec<ChunkMeta>,
}

/// Progress payload emitted on `synth-progress`.
#[derive(Debug, Clone, Serialize)]
pub struct SynthProgress {
    pub request_id: String,
    pub chunk: usize,
    pub n_chunks: usize,
    pub draw: usize,
    pub max_draws: usize,
    pub frame: usize,
    pub max_frames: usize,
    pub phase: &'static str,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Returns `<app_data_dir>/models`.
pub fn models_cache_dir(app: &AppHandle) -> Result<PathBuf, CmdError> {
    let data_dir = app.path().app_data_dir().map_err(|e| {
        CmdError::new(
            ErrorCode::Io,
            format!("failed to resolve app data dir: {e}"),
        )
    })?;
    Ok(data_dir.join("models"))
}

/// Clones the loaded [`CantoTts`] handle without holding the state mutex during inference.
pub fn get_engine(state: &AppEngine) -> Result<Arc<CantoTts>, CmdError> {
    lock(&state.engine)
        .as_ref()
        .cloned()
        .ok_or_else(|| CmdError::new(ErrorCode::NotReady, "engine is not ready"))
}

/// Returns the current [`EngineStatus`], populating `app_version` from Tauri if needed.
pub fn current_status(app: &AppHandle, state: &AppEngine) -> EngineStatus {
    let mut guard = lock(&state.status);
    if guard.app_version.is_empty() {
        guard.app_version = app.package_info().version.to_string();
    }
    guard.clone()
}

fn set_status(app: &AppHandle, state: &AppEngine, f: impl FnOnce(&mut EngineStatus)) {
    let snapshot = {
        let mut guard = lock(&state.status);
        if guard.app_version.is_empty() {
            guard.app_version = app.package_info().version.to_string();
        }
        f(&mut guard);
        guard.clone()
    };
    let _ = app.emit("engine-status", &snapshot);
}

fn resolve_g2p_dir(app: &AppHandle) -> Result<PathBuf, CmdError> {
    if let Ok(env_dir) = std::env::var("CANTO_G2P_DATA") {
        let trimmed = env_dir.trim();
        if !trimmed.is_empty() {
            return Ok(PathBuf::from(trimmed));
        }
    }
    app.path()
        .resolve("g2p-data", BaseDirectory::Resource)
        .map_err(|e| {
            CmdError::new(
                ErrorCode::Io,
                format!("failed to resolve g2p-data resource: {e}"),
            )
        })
}

fn resolve_env_model_dir() -> Option<PathBuf> {
    let raw = std::env::var("CANTO_MODEL_DIR").ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(PathBuf::from(trimmed))
    }
}

struct StartingResetGuard<'a>(&'a AtomicBool);

impl Drop for StartingResetGuard<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

struct CancelSlotGuard<'a>(&'a Mutex<Option<(String, CancelToken)>>);

impl Drop for CancelSlotGuard<'_> {
    fn drop(&mut self) {
        *lock(self.0) = None;
    }
}

/// Starts model download (if needed) and engine loading in the background.
/// Idempotent: returns immediately if already ready or currently starting.
pub async fn start(app: AppHandle) {
    let state = app.state::<AppEngine>();
    if lock(&state.status).phase == Phase::Ready {
        return;
    }
    if state
        .starting
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }

    let app_task = app.clone();
    tauri::async_runtime::spawn(async move {
        let state = app_task.state::<AppEngine>();
        let _reset_guard = StartingResetGuard(&state.starting);

        let app_bg = app_task.clone();
        let res = tauri::async_runtime::spawn_blocking(
            move || -> Result<(CantoTts, String, PathBuf), CmdError> {
                let g2p_dir = resolve_g2p_dir(&app_bg)?;

                let (model_dir, revision) = if let Some(local_dir) = resolve_env_model_dir() {
                    (local_dir, "local".to_string())
                } else {
                    let cache_dir = models_cache_dir(&app_bg)?;
                    let token = read_hf_token(&app_bg);
                    if let Some(rev) = model::read_current_revision(&cache_dir) {
                        if model::snapshot_complete(&cache_dir, &rev) {
                            (model::snapshot_dir(&cache_dir, &rev), rev)
                        } else {
                            download_latest_into_cache(&app_bg, &cache_dir, token)?
                        }
                    } else {
                        download_latest_into_cache(&app_bg, &cache_dir, token)?
                    }
                };

                let state_bg = app_bg.state::<AppEngine>();
                let model_dir_str = model_dir.to_string_lossy().to_string();
                set_status(&app_bg, &state_bg, |st| {
                    st.phase = Phase::Loading;
                    st.message = None;
                    st.model_revision = Some(revision.clone());
                    st.model_dir = Some(model_dir_str.clone());
                });

                let cfg = EngineConfig {
                    threads: 4,
                    ..EngineConfig::new(&model_dir, &g2p_dir)
                };
                let tts = CantoTts::load(&cfg)?;
                Ok((tts, revision, model_dir))
            },
        )
        .await;

        match res {
            Ok(Ok((tts, revision, model_dir))) => {
                *lock(&state.engine) = Some(Arc::new(tts));
                let model_dir_str = model_dir.to_string_lossy().to_string();
                set_status(&app_task, &state, |st| {
                    st.phase = Phase::Ready;
                    st.message = None;
                    st.model_revision = Some(revision);
                    st.model_dir = Some(model_dir_str);
                });
            }
            Ok(Err(err)) => {
                set_status(&app_task, &state, |st| {
                    st.phase = Phase::Error;
                    st.message = Some(err.to_string());
                });
            }
            Err(join_err) => {
                set_status(&app_task, &state, |st| {
                    st.phase = Phase::Error;
                    st.message = Some(format!("engine startup task failed: {join_err}"));
                });
            }
        }
    });
}

fn download_latest_into_cache(
    app: &AppHandle,
    cache_dir: &Path,
    token: Option<String>,
) -> Result<(PathBuf, String), CmdError> {
    let state = app.state::<AppEngine>();
    set_status(app, &state, |st| {
        st.phase = Phase::Downloading;
        st.message = None;
    });

    let (sha, files) = model::latest_info(cache_dir, token.clone())?;
    let mut emit_progress = |progress: model::DownloadProgress| {
        let _ = app.emit("model-download", &progress);
    };
    let snap_dir = model::download_revision(cache_dir, token, &sha, &files, &mut emit_progress)?;
    model::write_current_revision(cache_dir, &sha)?;
    Ok((snap_dir, sha))
}

/// Downloads the latest model revision, loads it, swaps the active engine, and updates `current_revision`.
pub async fn apply_update(app: AppHandle) -> Result<(), CmdError> {
    let state = app.state::<AppEngine>();
    if lock(&state.cancel).is_some() {
        return Err(CmdError::new(
            ErrorCode::Busy,
            "cannot update model while synthesis is running",
        ));
    }
    if state
        .starting
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err(CmdError::new(
            ErrorCode::Busy,
            "engine start or update is already in progress",
        ));
    }
    let _reset_guard = StartingResetGuard(&state.starting);
    let prev_status = lock(&state.status).clone();

    let app_bg = app.clone();
    let res = tauri::async_runtime::spawn_blocking(
        move || -> Result<(CantoTts, String, PathBuf, PathBuf), CmdError> {
            let g2p_dir = resolve_g2p_dir(&app_bg)?;
            let cache_dir = models_cache_dir(&app_bg)?;
            let token = read_hf_token(&app_bg);
            let state_bg = app_bg.state::<AppEngine>();

            set_status(&app_bg, &state_bg, |st| {
                st.phase = Phase::Downloading;
                st.message = None;
            });

            let (sha, files) = model::latest_info(&cache_dir, token.clone())?;
            let mut emit_progress = |progress: model::DownloadProgress| {
                let _ = app_bg.emit("model-download", &progress);
            };
            let snap_dir =
                model::download_revision(&cache_dir, token, &sha, &files, &mut emit_progress)?;

            let model_dir_str = snap_dir.to_string_lossy().to_string();
            set_status(&app_bg, &state_bg, |st| {
                st.phase = Phase::Loading;
                st.message = None;
                st.model_revision = Some(sha.clone());
                st.model_dir = Some(model_dir_str.clone());
            });

            let cfg = EngineConfig {
                threads: 4,
                ..EngineConfig::new(&snap_dir, &g2p_dir)
            };
            let tts = CantoTts::load(&cfg)?;
            Ok((tts, sha, snap_dir, cache_dir))
        },
    )
    .await;

    match res {
        Ok(Ok((tts, sha, snap_dir, cache_dir))) => {
            let write_res = model::write_current_revision(&cache_dir, &sha);
            *lock(&state.engine) = Some(Arc::new(tts));
            let model_dir_str = snap_dir.to_string_lossy().to_string();
            set_status(&app, &state, |st| {
                st.phase = Phase::Ready;
                st.message = None;
                st.model_revision = Some(sha);
                st.model_dir = Some(model_dir_str);
            });
            // The new engine is live either way; surface a revision-write
            // failure to the caller without leaving the status at Loading.
            write_res.map_err(CmdError::from)
        }
        Ok(Err(err)) => {
            if lock(&state.engine).is_some() {
                restore_ready(&app, &state, &prev_status);
            } else {
                set_status(&app, &state, |st| {
                    st.phase = Phase::Error;
                    st.message = Some(err.to_string());
                });
            }
            Err(err)
        }
        Err(join_err) => {
            let err = CmdError::new(
                ErrorCode::Internal,
                format!("model update task failed: {join_err}"),
            );
            if lock(&state.engine).is_some() {
                restore_ready(&app, &state, &prev_status);
            } else {
                set_status(&app, &state, |st| {
                    st.phase = Phase::Error;
                    st.message = Some(err.message.clone());
                });
            }
            Err(err)
        }
    }
}

/// After a failed update the previous engine is still loaded: report it as Ready.
fn restore_ready(app: &AppHandle, state: &AppEngine, prev: &EngineStatus) {
    set_status(app, state, |st| {
        st.phase = Phase::Ready;
        st.message = None;
        st.model_revision = prev.model_revision.clone();
        st.model_dir = prev.model_dir.clone();
    });
}

/// Time-derived seed that fits in a JS-safe integer, so the seed reported to
/// the UI is exactly the one the engine used.
fn random_js_seed() -> u64 {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    // splitmix64 finalizer to spread the low-entropy clock bits
    let mut z = nanos.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) & JS_SAFE_SEED_MASK
}

/// Validates and converts [`SynthArgs`] into a core [`SynthRequest`].
pub fn build_request(args: &SynthArgs, voice: Voice) -> Result<SynthRequest, CmdError> {
    if args.text.trim().is_empty() {
        return Err(CmdError::new(ErrorCode::EmptyText, "text is empty"));
    }

    let sample_mode = match args.sample_mode {
        SynthSampleMode::Fixed => SampleMode::Fixed,
        SynthSampleMode::Full => SampleMode::Full,
        SynthSampleMode::Greedy => SampleMode::Greedy,
    };

    let quality = match args.quality {
        SynthQuality::None => Quality::None,
        SynthQuality::DurationFilter => {
            if sample_mode == SampleMode::Greedy {
                Quality::None
            } else {
                Quality::DurationFilter {
                    max_attempts: args.max_attempts.clamp(1, 8) as usize,
                }
            }
        }
    };

    let params = GenerationParams {
        sample_mode,
        ..GenerationParams::default()
    };

    Ok(SynthRequest {
        text: args.text.clone(),
        voice,
        params,
        seed: Some(args.seed.map(|s| s & JS_SAFE_SEED_MASK).unwrap_or_else(random_js_seed)),
        quality,
        chunking: Chunking::default(),
    })
}

/// Packs synthesis metadata and 16-bit PCM WAV bytes into `[u32 LE meta_len][meta json][wav]`.
pub fn pack_response(
    request_id: &str,
    sample_mode: &str,
    quality: &str,
    out: &SynthOutput,
    latency_ms: u64,
) -> Result<Vec<u8>, CmdError> {
    let phonemes = out
        .chunks
        .iter()
        .map(|c| c.phoneme.as_str())
        .collect::<Vec<_>>()
        .join(" ");

    let chunks: Vec<ChunkMeta> = out
        .chunks
        .iter()
        .map(|c| ChunkMeta {
            text: c.text.clone(),
            phoneme: c.phoneme.clone(),
            duration_s: c.duration_s,
            expected_s: if c.expected_s.is_finite() && c.expected_s > 0.0 {
                Some(c.expected_s)
            } else {
                None
            },
            draws: c.draws,
            truncated: c.truncated,
        })
        .collect();

    let meta = SynthMeta {
        request_id: request_id.to_string(),
        phonemes,
        latency_ms,
        seed: out.seed & JS_SAFE_SEED_MASK,
        sample_rate: out.audio.sample_rate,
        channels: out.audio.channels,
        duration_s: out.audio.duration_seconds(),
        truncated: out.truncated,
        sample_mode: sample_mode.to_string(),
        quality: quality.to_string(),
        chunks,
    };

    let meta_json = serde_json::to_vec(&meta).map_err(|e| {
        CmdError::new(
            ErrorCode::Internal,
            format!("failed to serialize synth meta: {e}"),
        )
    })?;
    let meta_len = u32::try_from(meta_json.len())
        .map_err(|_| CmdError::new(ErrorCode::Internal, "synth metadata too large"))?;

    let spec = hound::WavSpec {
        channels: out.audio.channels as u16,
        sample_rate: out.audio.sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut wav_cursor = Cursor::new(Vec::new());
    {
        let mut writer = hound::WavWriter::new(&mut wav_cursor, spec).map_err(|e| {
            CmdError::new(
                ErrorCode::Internal,
                format!("failed to create WAV writer: {e}"),
            )
        })?;
        for sample in out.audio.to_pcm16() {
            writer.write_sample(sample).map_err(|e| {
                CmdError::new(
                    ErrorCode::Internal,
                    format!("failed to write WAV sample: {e}"),
                )
            })?;
        }
        writer.finalize().map_err(|e| {
            CmdError::new(ErrorCode::Internal, format!("failed to finalize WAV: {e}"))
        })?;
    }
    let wav_bytes = wav_cursor.into_inner();

    let mut packed = Vec::with_capacity(4 + meta_json.len() + wav_bytes.len());
    packed.extend_from_slice(&meta_len.to_le_bytes());
    packed.extend_from_slice(&meta_json);
    packed.extend_from_slice(&wav_bytes);
    Ok(packed)
}

/// Unpacks a binary `synthesize` response into `(meta_json, wav_bytes)`.
pub fn unpack_response(bytes: &[u8]) -> Result<(serde_json::Value, &[u8]), String> {
    if bytes.len() < 4 {
        return Err("response too short for metadata length".to_string());
    }
    let meta_len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let meta_end = 4usize
        .checked_add(meta_len)
        .ok_or_else(|| "metadata length overflow".to_string())?;
    if meta_end > bytes.len() {
        return Err("response truncated before end of metadata".to_string());
    }
    let meta = serde_json::from_slice(&bytes[4..meta_end])
        .map_err(|e| format!("invalid metadata JSON: {e}"))?;
    Ok((meta, &bytes[meta_end..]))
}

/// Validates `ext` and computes `<cache_dir>/refs/<sha256-hex-16>.<ext>`.
pub fn ref_path(cache_dir: &Path, bytes: &[u8], ext: &str) -> Result<PathBuf, CmdError> {
    let clean_ext = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    if !matches!(
        clean_ext.as_str(),
        "wav" | "mp3" | "m4a" | "flac" | "ogg" | "webm"
    ) {
        return Err(CmdError::new(
            ErrorCode::UnsupportedAudio,
            format!("unsupported reference audio extension: {clean_ext:?}"),
        ));
    }

    let digest = Sha256::digest(bytes);
    let mut hex16 = String::with_capacity(16);
    for b in &digest[..8] {
        use std::fmt::Write;
        let _ = write!(&mut hex16, "{b:02x}");
    }
    Ok(cache_dir.join("refs").join(format!("{hex16}.{clean_ext}")))
}

/// Converts a core [`CoreProgress`] snapshot into a serializable [`SynthProgress`] payload.
pub fn map_progress(request_id: &str, p: &CoreProgress) -> SynthProgress {
    let phase = match p.phase {
        CorePhase::Preparing => "preparing",
        CorePhase::Generating => "generating",
        CorePhase::Decoding => "decoding",
        CorePhase::Done => "done",
    };
    SynthProgress {
        request_id: request_id.to_string(),
        chunk: p.chunk,
        n_chunks: p.n_chunks,
        draw: p.draw,
        max_draws: p.max_draws,
        frame: p.frame,
        max_frames: p.max_frames,
        phase,
    }
}

/// Runs reference encoding (if provided) and speech synthesis on a blocking worker thread.
pub async fn synthesize(app: AppHandle, args: SynthArgs) -> Result<Vec<u8>, CmdError> {
    let state = app.state::<AppEngine>();
    let tts = get_engine(&state)?;

    let token = CancelToken::new();
    {
        let mut cancel_guard = lock(&state.cancel);
        if cancel_guard.is_some() {
            return Err(CmdError::new(
                ErrorCode::Busy,
                "a synthesis request is already running",
            ));
        }
        *cancel_guard = Some((args.request_id.clone(), token.clone()));
    }
    let _cancel_slot_guard = CancelSlotGuard(&state.cancel);

    let app_bg = app.clone();
    let res = tauri::async_runtime::spawn_blocking(move || -> Result<Vec<u8>, CmdError> {
        let voice = match args.ref_audio_path.as_deref().map(str::trim) {
            Some(path) if !path.is_empty() => {
                if token.is_cancelled() {
                    return Err(CmdError::from(EngineError::Cancelled));
                }
                Voice::Reference(tts.encode_reference(Path::new(path))?)
            }
            _ => Voice::Default,
        };

        let req = build_request(&args, voice)?;
        let sample_mode_str = args.sample_mode.as_str().to_string();
        let quality_str = match req.quality {
            Quality::None => "none",
            Quality::DurationFilter { .. } => "duration_filter",
        }
        .to_string();

        let request_id = args.request_id.clone();
        let last_emit = Mutex::new(None::<(Instant, usize, usize)>);
        let ctl = SynthControl {
            cancel: token,
            progress: Some(Arc::new(move |p| {
                let mut guard = lock(&last_emit);
                let should_emit = match *guard {
                    None => true,
                    Some((t, chunk, draw)) => {
                        p.phase != CorePhase::Generating
                            || p.chunk != chunk
                            || p.draw != draw
                            || t.elapsed() >= SYNTH_PROGRESS_THROTTLE
                    }
                };
                if should_emit {
                    *guard = Some((Instant::now(), p.chunk, p.draw));
                    drop(guard);
                    let _ = app_bg.emit("synth-progress", map_progress(&request_id, p));
                }
            })),
        };

        let t0 = Instant::now();
        let out = tts.synthesize(&req, &ctl)?;
        let latency_ms = t0.elapsed().as_millis() as u64;
        pack_response(
            &args.request_id,
            &sample_mode_str,
            &quality_str,
            &out,
            latency_ms,
        )
    })
    .await;

    match res {
        Ok(inner) => inner,
        Err(join_err) => Err(CmdError::new(
            ErrorCode::Internal,
            format!("synthesis task failed: {join_err}"),
        )),
    }
}

/// Cancels the active synthesis, or only if `request_id` matches the active request.
pub fn cancel(state: &AppEngine, request_id: Option<String>) {
    let guard = lock(&state.cancel);
    if let Some((active_id, token)) = guard.as_ref() {
        let matches = match request_id.as_deref() {
            None => true,
            Some(id) => id == active_id,
        };
        if matches {
            token.cancel();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use canto_tts_core::audio::Audio;
    use canto_tts_core::engine::ChunkReport;

    fn sample_args() -> SynthArgs {
        SynthArgs {
            request_id: "req-1".to_string(),
            text: "你好".to_string(),
            sample_mode: SynthSampleMode::Fixed,
            quality: SynthQuality::None,
            max_attempts: 4,
            seed: Some(42),
            ref_audio_path: None,
        }
    }

    #[test]
    fn build_request_rules() {
        let mut args = sample_args();
        args.text = "   \n ".to_string();
        let err = build_request(&args, Voice::Default).unwrap_err();
        assert_eq!(err.code, ErrorCode::EmptyText);

        args = sample_args();
        args.sample_mode = SynthSampleMode::Full;
        args.quality = SynthQuality::DurationFilter;
        args.max_attempts = 99;
        let req = build_request(&args, Voice::Default).unwrap();
        assert_eq!(req.params.sample_mode, SampleMode::Full);
        assert_eq!(req.quality, Quality::DurationFilter { max_attempts: 8 });

        args.max_attempts = 0;
        let req_min = build_request(&args, Voice::Default).unwrap();
        assert_eq!(req_min.quality, Quality::DurationFilter { max_attempts: 1 });

        args.sample_mode = SynthSampleMode::Greedy;
        let req_greedy = build_request(&args, Voice::Default).unwrap();
        assert_eq!(req_greedy.params.sample_mode, SampleMode::Greedy);
        assert_eq!(req_greedy.quality, Quality::None);
    }

    #[test]
    fn pack_and_unpack_response_roundtrip() {
        let audio = Audio {
            sample_rate: 48000,
            channels: 2,
            interleaved: vec![0.25, -0.25, 0.0, 0.0, 0.1, -0.1, 0.0, 0.0],
        };
        let out = SynthOutput {
            audio,
            seed: u64::MAX,
            chunks: vec![
                ChunkReport {
                    text: "你好".to_string(),
                    phoneme: "nei5 hou2".to_string(),
                    duration_s: 0.5,
                    expected_s: 0.6,
                    draws: 1,
                    truncated: false,
                },
                ChunkReport {
                    text: "呀".to_string(),
                    phoneme: "aa3".to_string(),
                    duration_s: 0.2,
                    expected_s: f64::NAN,
                    draws: 2,
                    truncated: true,
                },
            ],
            truncated: true,
            wall_s: 0.12,
        };

        let packed = pack_response("req-9", "fixed", "duration_filter", &out, 120).unwrap();
        let (meta, wav) = unpack_response(&packed).unwrap();

        assert_eq!(meta["request_id"], "req-9");
        assert_eq!(meta["phonemes"], "nei5 hou2 aa3");
        assert_eq!(meta["seed"], JS_SAFE_SEED_MASK);
        assert_eq!(meta["latency_ms"], 120);
        assert_eq!(meta["sample_rate"], 48000);
        assert_eq!(meta["channels"], 2);
        assert_eq!(meta["truncated"], true);
        assert_eq!(meta["chunks"][0]["expected_s"], 0.6);
        assert!(meta["chunks"][1]["expected_s"].is_null());

        assert!(wav.len() > 12);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");

        let reader = hound::WavReader::new(Cursor::new(wav)).unwrap();
        assert_eq!(reader.spec().sample_rate, 48000);
        assert_eq!(reader.spec().channels, 2);
        assert_eq!(reader.len(), 8);

        assert!(unpack_response(&packed[..3]).is_err());
    }

    #[test]
    fn ref_path_validation_and_hashing() {
        let cache = Path::new("/tmp/canto-cache");
        let p1 = ref_path(cache, b"hello", ".WAV").unwrap();
        let p2 = ref_path(cache, b"hello", "wav").unwrap();
        assert_eq!(p1, p2);
        let name = p1.file_name().unwrap().to_str().unwrap();
        assert!(name.ends_with(".wav"));
        assert_eq!(name.len(), 16 + 4);
        assert_eq!(p1.parent().unwrap(), cache.join("refs"));

        let err = ref_path(cache, b"hello", "opus").unwrap_err();
        assert_eq!(err.code, ErrorCode::UnsupportedAudio);
    }

    #[test]
    fn map_progress_all_phases() {
        let mut p = CoreProgress {
            chunk: 1,
            n_chunks: 3,
            draw: 0,
            max_draws: 2,
            frame: 10,
            max_frames: 375,
            phase: CorePhase::Preparing,
        };
        assert_eq!(map_progress("r", &p).phase, "preparing");
        p.phase = CorePhase::Generating;
        assert_eq!(map_progress("r", &p).phase, "generating");
        p.phase = CorePhase::Decoding;
        assert_eq!(map_progress("r", &p).phase, "decoding");
        p.phase = CorePhase::Done;
        let mapped = map_progress("r", &p);
        assert_eq!(mapped.phase, "done");
        assert_eq!(mapped.request_id, "r");
        assert_eq!(mapped.chunk, 1);
        assert_eq!(mapped.n_chunks, 3);
        assert_eq!(mapped.frame, 10);
    }

    #[test]
    fn synth_roundtrip_env_gated() {
        let (Ok(model_dir), Ok(g2p_dir)) = (
            std::env::var("CANTO_MODEL_DIR"),
            std::env::var("CANTO_G2P_DATA"),
        ) else {
            eprintln!("skipped: CANTO_MODEL_DIR / CANTO_G2P_DATA not set");
            return;
        };
        if model_dir.trim().is_empty() || g2p_dir.trim().is_empty() {
            eprintln!("skipped: CANTO_MODEL_DIR / CANTO_G2P_DATA empty");
            return;
        }

        let tts = CantoTts::load(&EngineConfig::new(model_dir, g2p_dir)).unwrap();
        let args = SynthArgs {
            request_id: "test-synth".to_string(),
            text: "你好，今日天氣好好。".to_string(),
            sample_mode: SynthSampleMode::Fixed,
            quality: SynthQuality::None,
            max_attempts: 1,
            seed: Some(1),
            ref_audio_path: None,
        };

        let req = build_request(&args, Voice::Default).unwrap();
        let t0 = Instant::now();
        let out = tts.synthesize(&req, &SynthControl::default()).unwrap();
        let packed = pack_response(
            &args.request_id,
            args.sample_mode.as_str(),
            args.quality.as_str(),
            &out,
            t0.elapsed().as_millis() as u64,
        )
        .unwrap();

        let (meta, wav) = unpack_response(&packed).unwrap();
        assert!(!meta["chunks"].as_array().unwrap().is_empty());
        assert!(meta["sample_rate"].as_u64().unwrap() > 0);
        let duration_s = meta["duration_s"].as_f64().unwrap();
        assert!(duration_s > 0.5);

        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        let reader = hound::WavReader::new(Cursor::new(wav)).unwrap();
        let spec = reader.spec();
        let wav_duration_s = reader.len() as f64 / (spec.channels as f64 * spec.sample_rate as f64);
        assert!((wav_duration_s - duration_s).abs() < 0.01);
    }
}
