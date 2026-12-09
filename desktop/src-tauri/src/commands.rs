//! Tauri IPC commands exposed to the desktop frontend.

use tauri::ipc::{InvokeBody, Request, Response};
use tauri::{AppHandle, Manager, State};

use crate::engine::{self, AppEngine, CmdError, EngineStatus, ErrorCode, SynthArgs};
use crate::model::{self, UpdateInfo};

/// Path to the locally-persisted HuggingFace access token (optional). Storing it lets a user
/// authenticate model-weight downloads with their own free HF account instead of hitting HF
/// Hub's anonymous-request rate limit.
fn hf_token_file(app_handle: &AppHandle) -> Result<std::path::PathBuf, String> {
    let dir = app_handle
        .path()
        .app_config_dir()
        .map_err(|e| format!("Failed to resolve app config dir: {e}"))?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("Failed to create app config dir: {e}"))?;
    Ok(dir.join("hf_token"))
}

/// Reads the saved HuggingFace token from `<app_config_dir>/hf_token`, if present and non-empty.
pub(crate) fn read_hf_token(app_handle: &AppHandle) -> Option<String> {
    let path = hf_token_file(app_handle).ok()?;
    let token = std::fs::read_to_string(path).ok()?;
    let token = token.trim().to_string();
    if token.is_empty() {
        None
    } else {
        Some(token)
    }
}

/// Persists or clears the user's HuggingFace access token.
#[tauri::command]
pub fn set_hf_token(app_handle: AppHandle, token: String) -> Result<(), String> {
    let path = hf_token_file(&app_handle)?;
    let token = token.trim();
    if token.is_empty() {
        if path.exists() {
            std::fs::remove_file(&path).map_err(|e| format!("Failed to clear token: {e}"))?;
        }
        return Ok(());
    }
    std::fs::write(&path, token).map_err(|e| format!("Failed to save token: {e}"))
}

/// Returns the saved HuggingFace access token, or an empty string if none is set.
#[tauri::command]
pub fn get_hf_token(app_handle: AppHandle) -> Result<String, String> {
    Ok(read_hf_token(&app_handle).unwrap_or_default())
}

/// Returns the current [`EngineStatus`] snapshot.
#[tauri::command]
pub async fn get_engine_status(
    app: AppHandle,
    state: State<'_, AppEngine>,
) -> Result<EngineStatus, CmdError> {
    Ok(engine::current_status(&app, &state))
}

/// Starts model download (if needed) and engine loading in the background.
#[tauri::command]
pub async fn start_engine(app: AppHandle) -> Result<(), CmdError> {
    engine::start(app).await;
    Ok(())
}

/// Checks HuggingFace Hub for a newer model revision without downloading weights.
#[tauri::command]
pub async fn check_model_update(app: AppHandle) -> Result<UpdateInfo, CmdError> {
    let cache_dir = engine::models_cache_dir(&app)?;
    let token = read_hf_token(&app);
    tauri::async_runtime::spawn_blocking(move || model::check_update(&cache_dir, token))
        .await
        .map_err(|e| {
            CmdError::new(
                ErrorCode::Internal,
                format!("update check task failed: {e}"),
            )
        })
}

/// Downloads the latest model revision from HuggingFace Hub and hot-swaps the loaded engine.
#[tauri::command]
pub async fn apply_model_update(app: AppHandle) -> Result<(), CmdError> {
    engine::apply_update(app).await
}

/// Converts input text to space-joined Cantonese phoneme tokens using the loaded frontend.
#[tauri::command]
pub async fn phonemize(state: State<'_, AppEngine>, text: String) -> Result<String, CmdError> {
    let tts = engine::get_engine(&state)?;
    tauri::async_runtime::spawn_blocking(move || tts.phonemize(&text).map_err(CmdError::from))
        .await
        .map_err(|e| CmdError::new(ErrorCode::Internal, format!("phonemize task failed: {e}")))?
}

/// Saves raw reference audio bytes to `<app_cache_dir>/refs/<sha256-16>.<ext>` and returns the path.
#[tauri::command]
pub fn save_reference_audio(request: Request<'_>, app: AppHandle) -> Result<String, CmdError> {
    let bytes = match request.body() {
        InvokeBody::Raw(bytes) => bytes.as_slice(),
        InvokeBody::Json(_) => {
            return Err(CmdError::new(
                ErrorCode::InvalidOptions,
                "save_reference_audio expects a raw binary body",
            ));
        }
    };

    let ext = request
        .headers()
        .get("x-file-ext")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");

    let cache_dir = app.path().app_cache_dir().map_err(|e| {
        CmdError::new(
            ErrorCode::Io,
            format!("failed to resolve app cache dir: {e}"),
        )
    })?;
    let path = engine::ref_path(&cache_dir, bytes, ext)?;

    if !path.exists() {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&path, bytes)?;
    }

    Ok(path.to_string_lossy().to_string())
}

/// Synthesizes speech for `args` and returns `[u32 LE meta_len][meta json][wav]`.
#[tauri::command]
pub async fn synthesize(app: AppHandle, args: SynthArgs) -> Result<Response, CmdError> {
    let packed = engine::synthesize(app, args).await?;
    Ok(Response::new(packed))
}

/// Cancels the currently active synthesis, or only if `request_id` matches.
#[tauri::command]
pub async fn cancel_synthesis(
    state: State<'_, AppEngine>,
    request_id: Option<String>,
) -> Result<(), CmdError> {
    engine::cancel(&state, request_id);
    Ok(())
}
