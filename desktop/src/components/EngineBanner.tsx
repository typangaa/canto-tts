import React from "react";
import { AlertCircle, RefreshCw } from "lucide-react";
import { isTauri, type EngineStatus, type ModelDownloadEvent } from "../api";

interface EngineBannerProps {
  status: EngineStatus | null;
  download: ModelDownloadEvent | null;
  startError: string | null;
  onRetry: () => void;
}

/** Format bytes as MB with 1 decimal, e.g. "730.0 MB". */
function formatMB(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export const EngineBanner: React.FC<EngineBannerProps> = ({ status, download, startError, onRetry }) => {
  // Nothing to show once the engine is ready.
  if (status?.phase === "ready") return null;

  // The native Rust engine only runs inside a Tauri window; web preview is unsupported.
  if (!isTauri()) {
    return (
      <div className="engine-banner disconnected">
        <div className="banner-content">
          <div className="banner-title-row">
            <AlertCircle size={18} className="banner-icon danger" />
            <span>
              <b>請喺 CantoTTS Desktop 視窗入面使用</b> — 網頁預覽唔支援語音引擎，請開啟桌面版應用程式。
            </span>
          </div>
        </div>
      </div>
    );
  }

  // Downloading: spinner + per-file progress bar (bytes -> MB).
  if (status?.phase === "downloading") {
    const pct =
      download && download.total_bytes > 0
        ? Math.min(100, (download.downloaded_bytes / download.total_bytes) * 100)
        : 0;
    return (
      <div className="engine-banner connecting">
        <div className="banner-content">
          <div className="banner-title-row">
            <RefreshCw size={18} className="spin-icon banner-icon" />
            <span>
              <b>正在下載語音模型</b>
              {download && download.n_files > 0 && (
                <> （檔案 {Math.min(download.file_index + 1, download.n_files)}/{download.n_files}：{download.file}）</>
              )}
            </span>
          </div>
          {download && download.total_bytes > 0 && (
            <div className="progress-container">
              <div className="progress-bar-bg">
                <div className="progress-bar-fill" style={{ width: `${pct}%` }} />
              </div>
              <span className="progress-text">
                {formatMB(download.downloaded_bytes)} / {formatMB(download.total_bytes)}
              </span>
            </div>
          )}
          <small style={{ opacity: 0.85, fontSize: "0.8rem" }}>
            ℹ️ 首次執行會從 HuggingFace (typangaa/canto-tts-nano) 下載約 730 MB 模型權重，請稍候。
          </small>
        </div>
      </div>
    );
  }

  // Error: message + retry; hint about the HF token for auth/rate-limit failures.
  if (status?.phase === "error") {
    const message = status.message ?? startError ?? "未知錯誤";
    const needsTokenHint = /401|403|429|rate|token/i.test(message);
    return (
      <div className="engine-banner disconnected">
        <div className="banner-content">
          <div className="banner-title-row">
            <AlertCircle size={18} className="banner-icon danger" />
            <span>
              <b>語音引擎載入失敗</b> — {message}
              {needsTokenHint && (
                <>
                  <br />
                  <small style={{ opacity: 0.85, fontSize: "0.8rem" }}>
                    💡 請喺「引擎設定」分頁設定（或檢查／清除無效嘅）HuggingFace Access Token 再重試。
                  </small>
                </>
              )}
            </span>
          </div>
        </div>
        <div className="banner-actions">
          <button className="retry-banner-btn" onClick={onRetry} title="重新啟動語音引擎">
            <RefreshCw size={14} />
            重試
          </button>
        </div>
      </div>
    );
  }

  // Idle / loading (or status not yet received): spinner only.
  return (
    <div className="engine-banner connecting">
      <div className="banner-content">
        <div className="banner-title-row">
          <RefreshCw size={18} className="spin-icon banner-icon" />
          <span>正在載入語音引擎...</span>
        </div>
      </div>
    </div>
  );
};
