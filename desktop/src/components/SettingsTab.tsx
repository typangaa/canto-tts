// src/components/SettingsTab.tsx — Engine Settings & Status Component

import React, { useState, useEffect } from "react";
import { Settings, RefreshCw, CheckCircle2, AlertCircle, KeyRound, ExternalLink } from "lucide-react";
import type { EngineStatus, ModelUpdateStatus } from "../api";
import { getHfToken, setHfToken, checkModelUpdate, applyModelUpdate, cmdErrorMessage } from "../api";

interface SettingsTabProps {
  status: EngineStatus | null;
}

export const SettingsTab: React.FC<SettingsTabProps> = ({
  status,
}) => {
  const [hfToken, setHfTokenState] = useState<string>("");
  const [hfTokenSaved, setHfTokenSaved] = useState<string | null>(null);
  const [hfTokenSaving, setHfTokenSaving] = useState<boolean>(false);
  
  // Model update state
  const [updateStatus, setUpdateStatus] = useState<ModelUpdateStatus | null>(null);
  const [checkingUpdate, setCheckingUpdate] = useState<boolean>(false);
  const [applyingUpdate, setApplyingUpdate] = useState<boolean>(false);
  const [updateError, setUpdateError] = useState<string | null>(null);

  useEffect(() => {
    getHfToken().then(setHfTokenState);
  }, []);

  const handleOpenHfTokenPage = async () => {
    try {
      const { openUrl } = await import("@tauri-apps/plugin-opener");
      await openUrl("https://huggingface.co/settings/tokens");
    } catch {
      // Web preview / no opener plugin available — user can copy the URL manually.
    }
  };

  const handleSaveHfToken = async () => {
    setHfTokenSaving(true);
    setHfTokenSaved(null);
    try {
      await setHfToken(hfToken);
      setHfTokenSaved(
        hfToken.trim()
          ? "已儲存。下次下載模型時生效 — 如下載已失敗，請喺橫幅撳「重試」。"
          : "已清除已儲存嘅 token。"
      );
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : String(err);
      setHfTokenSaved(`儲存失敗：${msg}`);
    } finally {
      setHfTokenSaving(false);
    }
  };

  const handleCheckModelUpdate = async () => {
    setCheckingUpdate(true);
    setUpdateError(null);
    try {
      const result = await checkModelUpdate();
      setUpdateStatus(result);
    } catch (err: unknown) {
      setUpdateError(cmdErrorMessage(err));
    } finally {
      setCheckingUpdate(false);
    }
  };

  const handleApplyModelUpdate = async () => {
    setApplyingUpdate(true);
    setUpdateError(null);
    try {
      await applyModelUpdate();
      // After applying, clear the update status so UI resets
      setUpdateStatus(null);
    } catch (err: unknown) {
      setUpdateError(cmdErrorMessage(err));
    } finally {
      setApplyingUpdate(false);
    }
  };

  const isReady = status?.phase === "ready";

  return (
    <div className="settings-layout">
      <div className="workbench-card">
        <div className="card-header">
          <div className="card-title">
            <Settings size={18} /> 廣東話 TTS 引擎與模型設定
          </div>
        </div>

        {/* Engine Status Banner */}
        <div className="status-banner-box">
          {isReady && (
            <div className="status-item success">
              <CheckCircle2 size={18} />
              <div>
                <b>引擎已就緒</b>
              </div>
            </div>
          )}
          {(status?.phase === "downloading" || status?.phase === "loading" || status?.phase === "idle" || !status) && (
            <div className="status-item warning">
              <RefreshCw size={18} className="spin-icon" />
              <div>
                <b>引擎啟動中 / 下載模型中...</b>
              </div>
            </div>
          )}
          {status?.phase === "error" && (
            <div className="status-item danger">
              <AlertCircle size={18} />
              <div>
                <b>引擎錯誤：</b> {status.message || "未知錯誤"}
              </div>
            </div>
          )}
        </div>

        {/* Model Update Check */}
        <div className="setting-item" style={{ marginTop: 16 }}>
          <label className="setting-label">模型更新：</label>
          <div className="input-with-button">
            <button 
              className="sample-btn" 
              onClick={handleCheckModelUpdate}
              disabled={!isReady || checkingUpdate}
            >
              {checkingUpdate ? (
                <RefreshCw size={14} className="spin-icon" />
              ) : (
                <RefreshCw size={14} />
              )}
              {checkingUpdate ? "檢查中..." : "檢查模型更新"}
            </button>
            {updateStatus?.update_available && (
              <button 
                className="sample-btn" 
                onClick={handleApplyModelUpdate}
                disabled={!isReady || applyingUpdate}
                style={{ marginLeft: 8 }}
              >
                {applyingUpdate ? (
                  <RefreshCw size={14} className="spin-icon" />
                ) : null}
                {applyingUpdate ? "更新中..." : `立即更新 (${updateStatus.latest_revision?.slice(0, 8)})`}
              </button>
            )}
          </div>
          {updateError && (
            <div className="status-item danger" style={{ marginTop: 8 }}>
              <AlertCircle size={16} /> <span>{updateError}</span>
            </div>
          )}
          {updateStatus && !updateStatus.update_available && !checkingUpdate && (
            <div className="status-item success" style={{ marginTop: 8 }}>
              <CheckCircle2 size={16} /> <span>已是最新版本</span>
            </div>
          )}
        </div>

        {/* HuggingFace Hub Access Token */}
        <div className="setting-item" style={{ marginTop: 16 }}>
          <label className="setting-label">
            <KeyRound size={14} style={{ verticalAlign: "middle", marginRight: 4 }} />
            HuggingFace 個人 Access Token（選填，加快模型權重下載）：
          </label>
          <div className="input-with-button">
            <input
              type="password"
              value={hfToken}
              onChange={(e) => setHfTokenState(e.target.value)}
              placeholder="hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
              className="text-input"
            />
            <button
              className="synthesize-btn"
              style={{ padding: "8px 16px", fontSize: "0.82rem", marginLeft: 0 }}
              onClick={handleSaveHfToken}
              disabled={hfTokenSaving}
            >
              {hfTokenSaving ? <RefreshCw size={14} className="spin-icon" /> : <CheckCircle2 size={14} />}
              {hfTokenSaving ? "儲存中..." : "儲存"}
            </button>
            <button className="sample-btn" onClick={handleOpenHfTokenPage} title="開啟 huggingface.co/settings/tokens">
              <ExternalLink size={14} /> 免費申請 Token
            </button>
          </div>
          <small style={{ opacity: 0.75, fontSize: "0.78rem", marginTop: 4, display: "block" }}>
            首次啟動需下載約 730MB 模型權重。HuggingFace Hub 對「匿名（未登入）」請求有速度限制，經常需要排隊等候；
            填上免費 HF 帳戶嘅 Read token 之後，下載會用返你自己嘅配額，通常快好多。此設定純粹存喺你本機，唔會上傳去第三方。
          </small>
          {hfTokenSaved && (
            <div className="status-item success" style={{ marginTop: 8 }}>
              <CheckCircle2 size={16} /> <span>{hfTokenSaved}</span>
            </div>
          )}
        </div>

        {/* System & Hardware Specs */}
        <div className="info-grid">
          <div className="info-box">
            <span className="box-title">模型架構</span>
            <span className="box-value">MOSS-TTS-Nano (0.1B GPT-2)</span>
          </div>
          <div className="info-box">
            <span className="box-title">語音採樣率</span>
            <span className="box-value">48,000 Hz (Stereo WAV)</span>
          </div>
          <div className="info-box">
            <span className="box-title">Inference Runtime</span>
            <span className="box-value">ONNX Runtime (Rust, CPU)</span>
          </div>
          <div className="info-box">
            <span className="box-title">G2P Engine</span>
            <span className="box-value">canto-hk-g2p (Jyutping)</span>
          </div>
        </div>

        {/* Model Info from Status */}
        {status && (
          <div className="info-grid" style={{ marginTop: 12 }}>
            <div className="info-box">
              <span className="box-title">模型版本</span>
              <span className="box-value">
                {status.model_revision === "local" 
                  ? "local" 
                  : status.model_revision?.slice(0, 8) || "未知"}
              </span>
            </div>
            <div className="info-box">
              <span className="box-title">模型目錄</span>
              <span className="box-value">{status.model_dir || "未下載"}</span>
            </div>
            <div className="info-box">
              <span className="box-title">應用程式版本</span>
              <span className="box-value">{status.app_version}</span>
            </div>
            <div className="info-box">
              <span className="box-title">Backend</span>
              <span className="box-value">{status.backend}</span>
            </div>
          </div>
        )}

        <div className="hardware-notice">
          <CheckCircle2 size={16} color="#00ff88" />
          <span>
            <b>硬體保護：</b> 系統已被鎖定為 <b>CPU ONNX 模式</b>，絕對不會調用或佔用 NVIDIA GPU 資源。
          </span>
        </div>
      </div>
    </div>
  );
};
