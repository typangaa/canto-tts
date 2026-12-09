// src/components/Header.tsx — Application Header Component

import React from "react";
import { Volume2, Sparkles, Layers, Settings, Cpu } from "lucide-react";
import type { EngineStatus } from "../api";

interface HeaderProps {
  activeTab: "studio" | "batch" | "settings";
  setActiveTab: (tab: "studio" | "batch" | "settings") => void;
  status: EngineStatus | null;
}

export const Header: React.FC<HeaderProps> = ({ activeTab, setActiveTab, status }) => {
  // Status dot: green only when the engine is fully ready; yellow while starting/downloading;
  // red on error.
  let dotClass: string;
  let dotTitle: string;
  if (status?.phase === "ready") {
    dotClass = "green";
    dotTitle = "引擎運作正常";
  } else if (status?.phase === "error") {
    dotClass = "red";
    dotTitle = status.message ?? "引擎啟動失敗";
  } else {
    dotClass = "yellow";
    dotTitle = status?.message ?? "啟動中 / 下載模型中...";
  }

  return (
    <header className="app-header">
      <div className="brand">
        <div className="brand-logo">
          <Volume2 size={24} color="#00f2fe" />
        </div>
        <div>
          <h1 className="brand-title">CantoTTS 廣東話語音合成</h1>
          <span className="brand-badge">Desktop App (Native ONNX)</span>
        </div>
      </div>

      <nav className="nav-tabs">
        <button
          className={`tab-btn ${activeTab === "studio" ? "active" : ""}`}
          onClick={() => setActiveTab("studio")}
        >
          <Sparkles size={16} /> TTS Studio
        </button>
        <button
          className={`tab-btn ${activeTab === "batch" ? "active" : ""}`}
          onClick={() => setActiveTab("batch")}
        >
          <Layers size={16} /> 檔案批處理
        </button>
        <button
          className={`tab-btn ${activeTab === "settings" ? "active" : ""}`}
          onClick={() => setActiveTab("settings")}
        >
          <Settings size={16} /> 引擎設定
        </button>
      </nav>

      <div className="status-badge">
        <Cpu size={14} className="icon-cpu" />
        <span className="cpu-label">ONNX Engine</span>
        <span className={`status-dot ${dotClass}`} title={dotTitle} />
      </div>
    </header>
  );
};
