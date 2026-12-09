// src/App.tsx — CantoTTS Desktop App Main Orchestrator

import { useState, useEffect, useRef } from "react";
import { Sparkles, X, DownloadCloud, RefreshCw } from "lucide-react";
import { Header } from "./components/Header";
import { EngineBanner } from "./components/EngineBanner";
import { StudioTab } from "./components/StudioTab";
import { BatchTab } from "./components/BatchTab";
import { SettingsTab } from "./components/SettingsTab";
import { useEngine } from "./hooks/useEngine";
import { checkModelUpdate, applyModelUpdate, cmdErrorMessage } from "./api";
import type { Update } from "@tauri-apps/plugin-updater";
import "./App.css";

const STORAGE_KEY_ACTIVE_TAB = "canto_tts_active_tab";

export function App() {
  const [activeTab, setActiveTab] = useState<"studio" | "batch" | "settings">(() => {
    const saved = localStorage.getItem(STORAGE_KEY_ACTIVE_TAB);
    if (saved === "studio" || saved === "batch" || saved === "settings") {
      return saved;
    }
    return "studio";
  });

  useEffect(() => {
    localStorage.setItem(STORAGE_KEY_ACTIVE_TAB, activeTab);
  }, [activeTab]);

  const { status, download, retry, startError } = useEngine();
  const engineReady = status?.phase === "ready";

  // Lightweight (metadata-only, no download) check once when the engine becomes ready for a
  // newer model-weight revision on HuggingFace Hub — applying it downloads the delta and swaps
  // the loaded model; this is purely an informational heads-up.
  const [modelUpdateAvailable, setModelUpdateAvailable] = useState(false);
  const [isApplyingModel, setIsApplyingModel] = useState(false);
  const [modelUpdateError, setModelUpdateError] = useState<string | null>(null);
  useEffect(() => {
    if (!engineReady) return;
    let cancelled = false;
    checkModelUpdate()
      .then((result) => {
        if (!cancelled && result.update_available) setModelUpdateAvailable(true);
      })
      .catch(() => {
        // Best-effort only — offline or the Hub metadata fetch failed.
      });
    return () => {
      cancelled = true;
    };
  }, [engineReady]);

  const handleApplyModelUpdate = async () => {
    setIsApplyingModel(true);
    setModelUpdateError(null);
    try {
      await applyModelUpdate();
      // Success: engine-status events drive the EngineBanner while downloading/loading.
      setModelUpdateAvailable(false);
      setIsApplyingModel(false);
    } catch (err: unknown) {
      setIsApplyingModel(false);
      setModelUpdateError(cmdErrorMessage(err));
    }
  };

  // App-binary self-update check (tauri-plugin-updater) — runs once on mount, independent of
  // the engine/model checks above. Best-effort: silently no-ops if offline.
  const appUpdateRef = useRef<Update | null>(null);
  const [appUpdateInfo, setAppUpdateInfo] = useState<{ version: string } | null>(null);
  const [isInstallingUpdate, setIsInstallingUpdate] = useState(false);
  const [updateError, setUpdateError] = useState<string | null>(null);

  useEffect(() => {
    (async () => {
      try {
        const { check } = await import("@tauri-apps/plugin-updater");
        const update = await check();
        if (update) {
          appUpdateRef.current = update;
          setAppUpdateInfo({ version: update.version });
        }
      } catch {
        // The updater is unavailable or the check itself failed — silently ignore.
      }
    })();
  }, []);

  const handleInstallAppUpdate = async () => {
    if (!appUpdateRef.current) return;
    setIsInstallingUpdate(true);
    setUpdateError(null);
    try {
      await appUpdateRef.current.downloadAndInstall();
      const { relaunch } = await import("@tauri-apps/plugin-process");
      await relaunch();
    } catch (err: unknown) {
      setIsInstallingUpdate(false);
      setUpdateError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="app-container">
      {/* Chrome Header */}
      <Header activeTab={activeTab} setActiveTab={setActiveTab} status={status} />

      {/* App Body View Routing */}
      <main className="app-body">
        {appUpdateInfo && (
          <div
            className="app-update-banner"
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              padding: "10px 14px",
              borderRadius: "8px",
              background: "rgba(16, 185, 129, 0.15)",
              border: "1px solid #10b981",
              color: "#34d399",
              fontSize: "0.85rem",
              marginBottom: 10,
              gap: 10,
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <DownloadCloud size={16} />
              <span>
                有新版本 CantoTTS Desktop（v{appUpdateInfo.version}）可用
                {updateError && <> — 更新失敗：{updateError}</>}
              </span>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <button
                onClick={handleInstallAppUpdate}
                disabled={isInstallingUpdate}
                style={{
                  background: "linear-gradient(135deg, #10b981, #34d399)",
                  color: "#0f172a",
                  border: "none",
                  borderRadius: 6,
                  padding: "6px 12px",
                  fontWeight: 600,
                  cursor: "pointer",
                  display: "flex",
                  alignItems: "center",
                  gap: 6,
                }}
              >
                {isInstallingUpdate ? <RefreshCw size={14} className="spin-icon" /> : <DownloadCloud size={14} />}
                {isInstallingUpdate ? "更新中..." : "立即更新並重啟"}
              </button>
              <button
                onClick={() => setAppUpdateInfo(null)}
                style={{ background: "none", border: "none", color: "inherit", cursor: "pointer", padding: 2 }}
                title="關閉訊息"
              >
                <X size={14} />
              </button>
            </div>
          </div>
        )}

        {modelUpdateAvailable && (
          <div
            className="model-update-banner"
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              padding: "10px 14px",
              borderRadius: "8px",
              background: "rgba(79, 172, 254, 0.15)",
              border: "1px solid #4facfe",
              color: "#4facfe",
              fontSize: "0.85rem",
              marginBottom: 10,
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <Sparkles size={16} />
              <span>
                偵測到新版本語音模型權重
                {modelUpdateError && <> — 更新失敗：{modelUpdateError}</>}
              </span>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <button
                onClick={handleApplyModelUpdate}
                disabled={isApplyingModel}
                style={{
                  background: "linear-gradient(135deg, #4facfe, #00f2fe)",
                  color: "#0f172a",
                  border: "none",
                  borderRadius: 6,
                  padding: "6px 12px",
                  fontWeight: 600,
                  cursor: "pointer",
                  display: "flex",
                  alignItems: "center",
                  gap: 6,
                }}
              >
                {isApplyingModel ? <RefreshCw size={14} className="spin-icon" /> : <DownloadCloud size={14} />}
                {isApplyingModel ? "更新中..." : "立即更新"}
              </button>
              <button
                onClick={() => setModelUpdateAvailable(false)}
                style={{ background: "none", border: "none", color: "inherit", cursor: "pointer", padding: 2 }}
                title="關閉訊息"
              >
                <X size={14} />
              </button>
            </div>
          </div>
        )}

        {/* Inline Engine Notice Banner */}
        <EngineBanner status={status} download={download} startError={startError} onRetry={retry} />

        {activeTab === "studio" && <StudioTab engineReady={engineReady} />}

        {activeTab === "batch" && <BatchTab engineReady={engineReady} />}

        {activeTab === "settings" && <SettingsTab status={status} />}
      </main>
    </div>
  );
}

export default App;
