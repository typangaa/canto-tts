//! HuggingFace Hub model download and revision management.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use hf_hub::api::sync::ApiBuilder;
use hf_hub::api::Progress;
use hf_hub::{Cache, Repo, RepoType};
use serde::Serialize;

/// HuggingFace Hub repository holding the CantoTTS ONNX model weights.
pub const REPO_ID: &str = "typangaa/canto-tts-nano";

/// Minimum interval between progress events emitted for a single file.
const PROGRESS_THROTTLE: Duration = Duration::from_millis(100);

/// Progress payload emitted during model weight downloads (`model-download` event).
#[derive(Debug, Clone, Serialize)]
pub struct DownloadProgress {
    pub file: String,
    pub file_index: usize,
    pub n_files: usize,
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
}

/// Result of checking whether a newer model revision is available on HuggingFace Hub.
#[derive(Debug, Clone, Serialize)]
pub struct UpdateInfo {
    pub current_revision: Option<String>,
    pub latest_revision: Option<String>,
    pub update_available: bool,
}

/// Errors produced while querying or downloading model weights from HuggingFace Hub.
#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error("{0}")]
    Download(String),
    #[error("i/o error: {0}")]
    Io(#[from] io::Error),
}

/// Returns `true` if an error string looks like an HTTP 401/403/429 auth or rate-limit failure.
pub fn is_auth_or_rate_limit(msg: &str) -> bool {
    msg.contains("401") || msg.contains("403") || msg.contains("429")
}

fn format_api_error(err: impl std::fmt::Display) -> ModelError {
    let msg = err.to_string();
    if is_auth_or_rate_limit(&msg) {
        ModelError::Download(format!(
            "{msg} (HF token may be required, set one in settings)"
        ))
    } else {
        ModelError::Download(msg)
    }
}

/// Returns `true` for repository metadata files that are not needed at runtime.
pub fn is_excluded(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    name == "README.md" || name == ".gitattributes"
}

/// Filters out excluded repository files and returns a sorted list of relative filenames.
pub fn filter_siblings(siblings: &[String]) -> Vec<String> {
    let mut out: Vec<String> = siblings
        .iter()
        .filter(|s| !is_excluded(s))
        .cloned()
        .collect();
    out.sort();
    out
}

/// Returns the HuggingFace cache snapshot directory for `revision`.
pub fn snapshot_dir(cache_dir: &Path, revision: &str) -> PathBuf {
    let repo_folder = Repo::model(REPO_ID.to_string()).folder_name();
    cache_dir.join(repo_folder).join("snapshots").join(revision)
}

/// Reads the currently active model revision SHA from `<cache_dir>/current_revision`.
pub fn read_current_revision(cache_dir: &Path) -> Option<String> {
    let raw = fs::read_to_string(cache_dir.join("current_revision")).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

/// Persists the active model revision SHA to `<cache_dir>/current_revision`.
pub fn write_current_revision(cache_dir: &Path, revision: &str) -> io::Result<()> {
    fs::create_dir_all(cache_dir)?;
    fs::write(cache_dir.join("current_revision"), revision.trim())
}

fn complete_marker_path(cache_dir: &Path, revision: &str) -> PathBuf {
    cache_dir.join(format!("complete-{revision}"))
}

/// Writes a completion marker in `cache_dir` once all files for `revision` have downloaded.
pub fn mark_complete(cache_dir: &Path, revision: &str) -> io::Result<()> {
    fs::create_dir_all(cache_dir)?;
    fs::write(complete_marker_path(cache_dir, revision), b"ok\n")
}

/// Returns `true` if `revision` has both an on-disk snapshot directory and a completion marker.
pub fn snapshot_complete(cache_dir: &Path, revision: &str) -> bool {
    if revision.is_empty()
        || revision.contains('/')
        || revision.contains('\\')
        || revision.contains("..")
    {
        return false;
    }
    snapshot_dir(cache_dir, revision).is_dir()
        && complete_marker_path(cache_dir, revision).is_file()
}

fn build_api(
    cache_dir: &Path,
    token: Option<String>,
) -> Result<hf_hub::api::sync::Api, ModelError> {
    ApiBuilder::new()
        .with_cache_dir(cache_dir.to_path_buf())
        .with_token(token)
        .with_progress(false)
        .build()
        .map_err(format_api_error)
}

/// Queries HuggingFace Hub for the latest commit SHA and filtered file list of [`REPO_ID`].
pub fn latest_info(
    cache_dir: &Path,
    token: Option<String>,
) -> Result<(String, Vec<String>), ModelError> {
    fs::create_dir_all(cache_dir)?;
    let api = build_api(cache_dir, token)?;
    let info = api
        .repo(Repo::model(REPO_ID.to_string()))
        .info()
        .map_err(format_api_error)?;
    let siblings: Vec<String> = info.siblings.into_iter().map(|s| s.rfilename).collect();
    Ok((info.sha, filter_siblings(&siblings)))
}

struct ProgressBridge<'a> {
    on_progress: &'a mut dyn FnMut(DownloadProgress),
    file: String,
    file_index: usize,
    n_files: usize,
    downloaded_bytes: u64,
    total_bytes: u64,
    last_emit: Option<Instant>,
}

impl ProgressBridge<'_> {
    fn emit_now(&mut self) {
        (self.on_progress)(DownloadProgress {
            file: self.file.clone(),
            file_index: self.file_index,
            n_files: self.n_files,
            downloaded_bytes: self.downloaded_bytes,
            total_bytes: self.total_bytes,
        });
        self.last_emit = Some(Instant::now());
    }
}

impl Progress for ProgressBridge<'_> {
    fn init(&mut self, size: usize, _filename: &str) {
        self.total_bytes = size as u64;
        self.downloaded_bytes = 0;
        self.emit_now();
    }

    fn update(&mut self, size: usize) {
        self.downloaded_bytes = self.downloaded_bytes.saturating_add(size as u64);
        let should_emit = match self.last_emit {
            None => true,
            Some(t) => t.elapsed() >= PROGRESS_THROTTLE,
        };
        if should_emit {
            self.emit_now();
        }
    }

    fn finish(&mut self) {
        if self.total_bytes == 0 {
            self.total_bytes = self.downloaded_bytes;
        }
        self.emit_now();
    }
}

/// Downloads all `files` for `revision` into `cache_dir` and returns the snapshot directory.
pub fn download_revision(
    cache_dir: &Path,
    token: Option<String>,
    revision: &str,
    files: &[String],
    on_progress: &mut dyn FnMut(DownloadProgress),
) -> Result<PathBuf, ModelError> {
    fs::create_dir_all(cache_dir)?;
    let api = build_api(cache_dir, token)?;
    let repo = Repo::with_revision(REPO_ID.to_string(), RepoType::Model, revision.to_string());
    let api_repo = api.repo(repo.clone());
    let cache_repo = Cache::new(cache_dir.to_path_buf()).repo(repo);
    let n_files = files.len();

    for (i, file) in files.iter().enumerate() {
        // Avoid hf-hub's HEAD request when the file is already cached on disk.
        if let Some(cached_path) = cache_repo.get(file) {
            let size = fs::metadata(&cached_path).map(|m| m.len()).unwrap_or(0);
            on_progress(DownloadProgress {
                file: file.clone(),
                file_index: i,
                n_files,
                downloaded_bytes: size,
                total_bytes: size,
            });
            continue;
        }

        let bridge = ProgressBridge {
            on_progress: &mut *on_progress,
            file: file.clone(),
            file_index: i,
            n_files,
            downloaded_bytes: 0,
            total_bytes: 0,
            last_emit: None,
        };
        api_repo
            .download_with_progress(file, bridge)
            .map_err(format_api_error)?;
    }

    mark_complete(cache_dir, revision)?;
    Ok(snapshot_dir(cache_dir, revision))
}

/// Compares the local `current_revision` against the latest Hub revision.
/// Returns `latest_revision: None` and `update_available: false` when offline or on error.
pub fn check_update(cache_dir: &Path, token: Option<String>) -> UpdateInfo {
    let current_revision = read_current_revision(cache_dir);
    match latest_info(cache_dir, token) {
        Ok((latest, _)) => {
            let update_available =
                matches!(current_revision.as_deref(), Some(cur) if cur != latest.as_str());
            UpdateInfo {
                current_revision,
                latest_revision: Some(latest),
                update_available,
            }
        }
        Err(_) => UpdateInfo {
            current_revision,
            latest_revision: None,
            update_available: false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "canto-tts-model-test-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn excluded_and_filtered_siblings() {
        assert!(is_excluded("README.md"));
        assert!(is_excluded("sub/dir/README.md"));
        assert!(is_excluded(".gitattributes"));
        assert!(is_excluded("weights/.gitattributes"));
        assert!(!is_excluded("tokenizer.model"));
        assert!(!is_excluded("onnx/decoder.onnx"));

        let input = vec![
            "tokenizer.model".to_string(),
            "README.md".to_string(),
            "onnx/model.onnx".to_string(),
            "sub/README.md".to_string(),
            ".gitattributes".to_string(),
            "browser_poc_manifest.json".to_string(),
        ];
        assert_eq!(
            filter_siblings(&input),
            vec![
                "browser_poc_manifest.json",
                "onnx/model.onnx",
                "tokenizer.model",
            ]
        );
    }

    #[test]
    fn snapshot_dir_layout() {
        let cache = Path::new("/tmp/canto-models");
        let dir = snapshot_dir(cache, "abc123");
        assert_eq!(
            dir,
            PathBuf::from("/tmp/canto-models/models--typangaa--canto-tts-nano/snapshots/abc123")
        );
    }

    #[test]
    fn current_revision_roundtrip() {
        let dir = unique_temp_dir("rev");
        assert_eq!(read_current_revision(&dir), None);

        write_current_revision(&dir, "  deadbeef1234  \n").unwrap();
        assert_eq!(read_current_revision(&dir).as_deref(), Some("deadbeef1234"));

        write_current_revision(&dir, "   \n").unwrap();
        assert_eq!(read_current_revision(&dir), None);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn snapshot_complete_requires_dir_and_marker() {
        let dir = unique_temp_dir("complete");
        let rev = "rev42";

        assert!(!snapshot_complete(&dir, rev));
        assert!(!snapshot_complete(&dir, ""));
        assert!(!snapshot_complete(&dir, "../evil"));

        // Snapshot directory alone is not enough.
        let snap = snapshot_dir(&dir, rev);
        fs::create_dir_all(&snap).unwrap();
        assert!(!snapshot_complete(&dir, rev));

        // Marker alone without directory is not enough.
        fs::remove_dir_all(&snap).unwrap();
        mark_complete(&dir, rev).unwrap();
        assert!(!snapshot_complete(&dir, rev));

        // Both present -> complete.
        fs::create_dir_all(&snap).unwrap();
        assert!(snapshot_complete(&dir, rev));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn auth_and_rate_limit_detection() {
        assert!(is_auth_or_rate_limit(
            "HTTP status client error (401 Unauthorized)"
        ));
        assert!(is_auth_or_rate_limit("HTTP 403 Forbidden"));
        assert!(is_auth_or_rate_limit("429 Too Many Requests"));
        assert!(!is_auth_or_rate_limit("404 Not Found"));
        assert!(!is_auth_or_rate_limit("connection reset"));
    }

    /// Real network test: downloads the whole model repo into `CANTO_TEST_HF_CACHE`
    /// (default a temp dir), then verifies a second call is offline-fast and that the
    /// snapshot loads in the engine when `CANTO_G2P_DATA` is set.
    /// Run: `cargo test --release -- --ignored hub_download --nocapture`.
    #[test]
    #[ignore]
    fn hub_download_roundtrip() {
        let cache = std::env::var("CANTO_TEST_HF_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|_| std::env::temp_dir().join("canto-hf-test"));
        let t0 = Instant::now();
        let (sha, files) = latest_info(&cache, None).unwrap();
        println!(
            "info: sha={sha} files={} in {:?}",
            files.len(),
            t0.elapsed()
        );
        assert!(!files.is_empty());
        let mut events = 0usize;
        let t1 = Instant::now();
        let snap = download_revision(&cache, None, &sha, &files, &mut |_p| events += 1).unwrap();
        println!("download: {:?}, {events} events", t1.elapsed());
        write_current_revision(&cache, &sha).unwrap();
        assert!(snapshot_complete(&cache, &sha));
        for f in &files {
            assert!(snap.join(f).exists(), "missing {f}");
        }
        let t2 = Instant::now();
        let snap2 = download_revision(&cache, None, &sha, &files, &mut |_p| {}).unwrap();
        println!("second call (cached): {:?}", t2.elapsed());
        assert_eq!(snap, snap2);
        assert!(t2.elapsed() < Duration::from_secs(2));
        if let Ok(g2p) = std::env::var("CANTO_G2P_DATA") {
            let t3 = Instant::now();
            let cfg = canto_tts_core::engine::EngineConfig::new(&snap, &g2p);
            canto_tts_core::engine::CantoTts::load(&cfg).unwrap();
            println!("engine load from snapshot: {:?}", t3.elapsed());
        }
    }
}
