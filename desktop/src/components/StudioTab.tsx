// src/components/StudioTab.tsx — Single Text Synthesis Studio Tab

import React, { useState, useEffect, useRef, useCallback } from "react";
import {
  FileText,
  Sparkles,
  RefreshCw,
  Music,
  Download,
  AlertCircle,
  Mic,
  Upload,
  X,
  ChevronDown,
  ChevronUp,
  Gauge,
} from "lucide-react";
import {
  synthesize,
  phonemize,
  saveReferenceAudio,
  cancelSynthesis,
  onSynthProgress,
  newRequestId,
  cmdErrorMessage,
  isCancelled,
  type SampleMode,
  type QualityMode,
  type SynthMeta,
  type SynthProgressEvent,
} from "../api";
import { exportAudio, downloadBlob } from "../utils/audioExporter";
import { VoiceRecorder } from "./VoiceRecorder";

interface StudioTabProps {
  engineReady: boolean;
}

const PRESET_SAMPLES = [
  { label: "日常用語", text: "多謝晒，今日天氣幾好。" },
  { label: "英粵混讀", text: "我哋一齊去 IFC food court 食飯。" },
  { label: "商業新聞", text: "香港作為國際金融中心，擁有獨特嘅優勢。" },
  { label: "生活問候", text: "早晨呀！最近忙緊啲乜嘢？得閒出嚟飲茶。" },
];

const STORAGE_KEY_STUDIO_CONFIG = "canto_tts_studio_config";

interface StudioConfig {
  qualityMode: QualityMode;
  maxAttempts: number;
  sampleMode: SampleMode;
}

// duration_filter (was "none"): a single "fixed"-mode draw's output LENGTH
// varies run to run (the engine's own randomized stop decision, not tunable
// without switching sampleMode) -- 1-3 cheap extra draws catches the worst
// truncation/rambling outliers without the latency cost of sampleMode="full".
const DEFAULT_STUDIO_CONFIG: StudioConfig = {
  qualityMode: "duration_filter",
  maxAttempts: 3,
  sampleMode: "fixed",
};

function getInitialStudioConfig(): StudioConfig {
  try {
    const raw = localStorage.getItem(STORAGE_KEY_STUDIO_CONFIG);
    if (raw) {
      const parsed = JSON.parse(raw);
      // Tolerate old configs: unknown keys are ignored, removed legacy modes
      // fall back to the default quality mode.
      return {
        qualityMode:
          parsed.qualityMode === "none" || parsed.qualityMode === "duration_filter"
            ? parsed.qualityMode
            : DEFAULT_STUDIO_CONFIG.qualityMode,
        maxAttempts:
          typeof parsed.maxAttempts === "number" && !isNaN(parsed.maxAttempts)
            ? Math.min(8, Math.max(1, Math.round(parsed.maxAttempts)))
            : DEFAULT_STUDIO_CONFIG.maxAttempts,
        sampleMode:
          parsed.sampleMode === "fixed" || parsed.sampleMode === "full" || parsed.sampleMode === "greedy"
            ? parsed.sampleMode
            : DEFAULT_STUDIO_CONFIG.sampleMode,
      };
    }
  } catch {
    // Ignore invalid JSON / storage errors
  }
  return DEFAULT_STUDIO_CONFIG;
}

export const StudioTab: React.FC<StudioTabProps> = ({ engineReady }) => {
  const [inputText, setInputText] = useState<string>("多謝晒，今日天氣幾好。");
  const [qualityMode, setQualityMode] = useState<QualityMode>(() => getInitialStudioConfig().qualityMode);
  const [maxAttempts, setMaxAttempts] = useState<number>(() => getInitialStudioConfig().maxAttempts);
  const [sampleMode, setSampleMode] = useState<SampleMode>(() => getInitialStudioConfig().sampleMode);

  // Sync studio configuration updates to localStorage
  useEffect(() => {
    const config: StudioConfig = {
      qualityMode,
      maxAttempts,
      sampleMode,
    };
    localStorage.setItem(STORAGE_KEY_STUDIO_CONFIG, JSON.stringify(config));
  }, [qualityMode, maxAttempts, sampleMode]);

  // quality= redraws are pointless against a deterministic draw (every
  // redraw reproduces the same output) — the backend rejects this
  // combination outright, so keep the UI from ever sending it.
  useEffect(() => {
    if (sampleMode === "greedy" && qualityMode !== "none") {
      setQualityMode("none");
    }
  }, [sampleMode, qualityMode]);

  const [isSynthesizing, setIsSynthesizing] = useState<boolean>(false);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [phonemes, setPhonemes] = useState<string>("");
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [synthMeta, setSynthMeta] = useState<SynthMeta | null>(null);
  const [progress, setProgress] = useState<SynthProgressEvent | null>(null);
  const currentRequestIdRef = useRef<string | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Voice Cloning State
  const [refAudioFile, setRefAudioFile] = useState<File | null>(null);
  const [refAudioUrl, setRefAudioUrl] = useState<string | null>(null);
  const [isClonePanelOpen, setIsClonePanelOpen] = useState<boolean>(false);
  const [cloneInputMode, setCloneInputMode] = useState<"upload" | "record">("upload");
  const prevRefAudioUrlRef = useRef<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleRecordedAudioComplete = (file: File, url: string) => {
    if (prevRefAudioUrlRef.current) {
      URL.revokeObjectURL(prevRefAudioUrlRef.current);
    }
    prevRefAudioUrlRef.current = url;
    setRefAudioFile(file);
    setRefAudioUrl(url);
    setErrorMessage(null);
  };

  const handleRefAudioChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      if (file.size > 10 * 1024 * 1024) {
        setErrorMessage("參考音訊檔案大小不可以超過 10MB。");
        if (e.target) e.target.value = "";
        return;
      }
      if (prevRefAudioUrlRef.current) {
        URL.revokeObjectURL(prevRefAudioUrlRef.current);
      }
      const url = URL.createObjectURL(file);
      prevRefAudioUrlRef.current = url;
      setRefAudioFile(file);
      setRefAudioUrl(url);
      setErrorMessage(null);
    }
  };

  const handleClearRefAudio = () => {
    if (prevRefAudioUrlRef.current) {
      URL.revokeObjectURL(prevRefAudioUrlRef.current);
      prevRefAudioUrlRef.current = null;
    }
    setRefAudioFile(null);
    setRefAudioUrl(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  };

  // Playback speed and audio export state
  const [playbackSpeed, setPlaybackSpeed] = useState<number>(1.0);
  const [isExporting, setIsExporting] = useState<boolean>(false);
  const rawAudioBlobRef = useRef<Blob | null>(null);
  const audioRef = useRef<HTMLAudioElement | null>(null);

  const handleSpeedSelect = (speed: number) => {
    setPlaybackSpeed(speed);
    if (audioRef.current) {
      // preservesPitch defaults to TRUE on <audio>, but the exporter resamples
      // (AudioBufferSourceNode.playbackRate has no pitch preservation and a
      // phase vocoder is not worth pulling in here). Left at the default, the
      // preview would sound pitch-corrected while the downloaded file came out
      // pitch-shifted. Force it off so preview == export, WYSIWYG.
      audioRef.current.preservesPitch = false;
      audioRef.current.playbackRate = speed;
    }
  };

  const handleExportDownload = async () => {
    if (!rawAudioBlobRef.current || isExporting) return;
    setIsExporting(true);
    try {
      const { blob, ext } = await exportAudio(rawAudioBlobRef.current, playbackSpeed);
      const suffix = playbackSpeed !== 1.0 ? `_${playbackSpeed}x` : "";
      downloadBlob(blob, `canto_tts${suffix}_${Date.now()}.${ext}`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      setErrorMessage(`音檔匯出失敗: ${msg}`);
    } finally {
      setIsExporting(false);
    }
  };

  // Ref to hold previous blob URL for proper revocation
  const prevAudioUrlRef = useRef<string | null>(null);

  // Clean up blob URL on unmount
  useEffect(() => {
    return () => {
      if (prevAudioUrlRef.current) {
        URL.revokeObjectURL(prevAudioUrlRef.current);
      }
      if (prevRefAudioUrlRef.current) {
        URL.revokeObjectURL(prevRefAudioUrlRef.current);
      }
    };
  }, []);

  // Debounced Phonemize
  useEffect(() => {
    if (!inputText.trim()) {
      setPhonemes("");
      return;
    }
    const timer = setTimeout(async () => {
      try {
        const res = await phonemize(inputText);
        setPhonemes(res);
      } catch {
        // Silent catch for live phonemize preview
      }
    }, 350);
    return () => clearTimeout(timer);
  }, [inputText]);

  // Follow synth-progress events; only keep events for the current request.
  useEffect(() => {
    let unlisten: (() => void) | null = null;
    let cancelled = false;
    onSynthProgress((p) => {
      if (p.request_id === currentRequestIdRef.current) setProgress(p);
    }).then((fn) => {
      // The promise may resolve after unmount — clean up immediately then.
      if (cancelled) fn();
      else unlisten = fn;
    });
    return () => {
      cancelled = true;
      if (unlisten) unlisten();
    };
  }, []);

  const isSynthesizingRef = useRef(false);
  const userCancelledRef = useRef(false);

  // Synthesize Handler
  const handleSynthesize = useCallback(async () => {
    if (!engineReady || !inputText.trim() || isSynthesizingRef.current) return;
    isSynthesizingRef.current = true;
    userCancelledRef.current = false;
    setIsSynthesizing(true);
    setErrorMessage(null);

    const requestId = newRequestId();
    currentRequestIdRef.current = requestId;
    setProgress(null);

    try {
      const refPath = refAudioFile ? await saveReferenceAudio(refAudioFile) : null;
      if (userCancelledRef.current) return;
      const result = await synthesize({
        request_id: requestId,
        text: inputText.trim(),
        sample_mode: sampleMode,
        quality: qualityMode,
        max_attempts: maxAttempts,
        seed: null,
        ref_audio_path: refPath,
      });

      if (userCancelledRef.current) return;
      // Clean up previous blob URL to prevent browser memory leaks
      if (prevAudioUrlRef.current) {
        URL.revokeObjectURL(prevAudioUrlRef.current);
      }

      const newUrl = URL.createObjectURL(result.audioBlob);
      prevAudioUrlRef.current = newUrl;
      rawAudioBlobRef.current = result.audioBlob;
      setPlaybackSpeed(1.0);
      setAudioUrl(newUrl);

      if (result.meta.phonemes) setPhonemes(result.meta.phonemes);
      setLatencyMs(result.meta.latency_ms);
      setSynthMeta(result.meta);
    } catch (err: unknown) {
      // A cancelled request is a user action, not an error — stay silent.
      if (!isCancelled(err)) {
        setErrorMessage(cmdErrorMessage(err));
      }
    } finally {
      currentRequestIdRef.current = null;
      setProgress(null);
      isSynthesizingRef.current = false;
      setIsSynthesizing(false);
    }
  }, [engineReady, inputText, refAudioFile, qualityMode, maxAttempts, sampleMode]);

  // Keyboard shortcut Ctrl+Enter or Cmd+Enter to synthesize
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        handleSynthesize();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [handleSynthesize]);

  return (
    <div className="studio-layout">
      <div className="workbench-card">
        <div className="card-header">
          <div className="card-title">
            <FileText size={18} /> 輸入廣東話文字
          </div>
          <span className="char-count">
            {inputText.length} / 500 字 （按 Ctrl+Enter 快捷生成）
          </span>
        </div>

        <textarea
          className="cantonese-textarea"
          placeholder="請輸入廣東話或英粵混讀文字，例如：多謝晒，今日天氣幾好。"
          value={inputText}
          onChange={(e) => setInputText(e.target.value)}
          maxLength={500}
          rows={4}
        />

        {/* Preset Sample Prompts */}
        <div className="sample-prompts">
          <span className="prompt-label">快捷範本：</span>
          {PRESET_SAMPLES.map((sample, idx) => (
            <button
              key={idx}
              className="sample-btn"
              onClick={() => setInputText(sample.text)}
            >
              {sample.label}
            </button>
          ))}
        </div>

        {/* Jyutping Live Breakdown Ribbon */}
        {phonemes && (
          <div className="jyutping-ribbon">
            <span className="ribbon-title">Jyutping 音素分解：</span>
            <div className="phoneme-tags">
              {phonemes.split(" ").map((p, i) => (
                <span key={i} className="jyutping-tag">
                  {p}
                </span>
              ))}
            </div>
          </div>
        )}

        {/* Voice Cloning Panel */}
        <div className="voice-clone-panel" style={{
          marginTop: 12,
          marginBottom: 12,
          padding: "10px 14px",
          borderRadius: 8,
          background: "rgba(255, 255, 255, 0.03)",
          border: "1px solid rgba(255, 255, 255, 0.08)",
        }}>
          <div
            onClick={() => setIsClonePanelOpen((prev) => !prev)}
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              cursor: "pointer",
              userSelect: "none",
            }}
          >
            <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "0.9rem", fontWeight: 600 }}>
              <Mic size={16} color="#00f2fe" />
              <span>聲音克隆 (Voice Cloning)</span>
              {refAudioFile ? (
                <span style={{ fontSize: "0.75rem", background: "rgba(0, 242, 254, 0.15)", color: "#00f2fe", padding: "2px 8px", borderRadius: 12, border: "1px solid rgba(0, 242, 254, 0.3)" }}>
                  已選用自訂聲音: {refAudioFile.name}
                </span>
              ) : (
                <span style={{ fontSize: "0.75rem", opacity: 0.6 }}>（可選：上傳 3–15 秒參考音訊克隆聲音）</span>
              )}
            </div>
            {isClonePanelOpen ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
          </div>

          {(isClonePanelOpen || refAudioFile) && (
            <div style={{ marginTop: 12, display: "flex", flexDirection: "column", gap: 10 }}>
              {!refAudioFile ? (
                <>
                  {/* Input Mode Selector Tabs */}
                  <div style={{ display: "flex", gap: 6, marginBottom: 4 }}>
                    <button
                      type="button"
                      onClick={() => setCloneInputMode("upload")}
                      style={{
                        flex: 1,
                        padding: "6px 12px",
                        borderRadius: 6,
                        fontSize: "0.8rem",
                        fontWeight: 600,
                        cursor: "pointer",
                        border: cloneInputMode === "upload" ? "1px solid #00f2fe" : "1px solid rgba(255, 255, 255, 0.12)",
                        background: cloneInputMode === "upload" ? "rgba(0, 242, 254, 0.15)" : "rgba(255, 255, 255, 0.04)",
                        color: cloneInputMode === "upload" ? "#00f2fe" : "#ccc",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "center",
                        gap: 6,
                        transition: "all 0.15s ease",
                      }}
                    >
                      <Upload size={14} /> 上傳檔案 (Upload File)
                    </button>
                    <button
                      type="button"
                      onClick={() => setCloneInputMode("record")}
                      style={{
                        flex: 1,
                        padding: "6px 12px",
                        borderRadius: 6,
                        fontSize: "0.8rem",
                        fontWeight: 600,
                        cursor: "pointer",
                        border: cloneInputMode === "record" ? "1px solid #00f2fe" : "1px solid rgba(255, 255, 255, 0.12)",
                        background: cloneInputMode === "record" ? "rgba(0, 242, 254, 0.15)" : "rgba(255, 255, 255, 0.04)",
                        color: cloneInputMode === "record" ? "#00f2fe" : "#ccc",
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "center",
                        gap: 6,
                        transition: "all 0.15s ease",
                      }}
                    >
                      <Mic size={14} /> 現場錄音 (Record Voice)
                    </button>
                  </div>

                  {cloneInputMode === "upload" ? (
                    <label style={{
                      display: "flex",
                      flexDirection: "column",
                      alignItems: "center",
                      justifyContent: "center",
                      padding: "16px",
                      border: "2px dashed rgba(255, 255, 255, 0.15)",
                      borderRadius: 8,
                      cursor: "pointer",
                      background: "rgba(0, 0, 0, 0.2)",
                      transition: "all 0.2s ease",
                    }}>
                      <Upload size={20} color="#00f2fe" style={{ marginBottom: 6 }} />
                      <span style={{ fontSize: "0.85rem", fontWeight: 500 }}>點擊上傳或拖拽參考音訊 (.wav, .mp3, .flac)</span>
                      <span style={{ fontSize: "0.75rem", opacity: 0.5, marginTop: 2 }}>建議長度 3–15 秒，檔案大小 ≤ 10MB</span>
                      <input
                        ref={fileInputRef}
                        type="file"
                        accept=".wav,.mp3,.flac,.ogg,audio/wav,audio/mpeg,audio/flac,audio/ogg"
                        onChange={handleRefAudioChange}
                        style={{ display: "none" }}
                      />
                    </label>
                  ) : (
                    <VoiceRecorder onRecordingComplete={handleRecordedAudioComplete} />
                  )}
                </>
              ) : (
                <div style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  padding: "8px 12px",
                  borderRadius: 6,
                  background: "rgba(0, 242, 254, 0.08)",
                  border: "1px solid rgba(0, 242, 254, 0.2)",
                }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 10, flex: 1, minWidth: 0 }}>
                    {refAudioUrl && (
                      <audio controls src={refAudioUrl} style={{ height: 32, maxWidth: 220 }} />
                    )}
                    <span style={{ fontSize: "0.85rem", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                      {refAudioFile.name} ({(refAudioFile.size / 1024).toFixed(1)} KB)
                    </span>
                  </div>
                  <button
                    onClick={handleClearRefAudio}
                    style={{
                      background: "rgba(255, 255, 255, 0.1)",
                      border: "none",
                      color: "#fff",
                      borderRadius: 4,
                      padding: "4px 8px",
                      cursor: "pointer",
                      display: "flex",
                      alignItems: "center",
                      gap: 4,
                      fontSize: "0.8rem",
                    }}
                    title="移除參考音訊，恢復預設聲音"
                  >
                    <X size={14} /> 清除
                  </button>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Generation Controls */}
        <div className="controls-row">
          <div className="control-group">
            <label className="control-label" title="控制每次生成嘅隨機性同長度穩定度">
              穩定性：
            </label>
            <select
              value={sampleMode}
              onChange={(e) => setSampleMode(e.target.value as SampleMode)}
              className="select-input"
              title="Fixed＝最快，但每次生成長度會浮動；Full＝慢 2.5-3 倍，長度穩定好多（推薦）；Greedy＝完全一樣，但實測過罕見情況會卡喺長輸出，重試冇用（實驗性）"
            >
              <option value="fixed">Fixed（最快，長度會浮動）</option>
              <option value="full">Full（推薦：慢 2.5-3x，長度穩定好多）</option>
              <option value="greedy">Greedy（實驗性：可能卡住喺長輸出，冇法靠重試解決）</option>
            </select>
          </div>

          <div className="control-group">
            <label className="control-label">Quality 模式：</label>
            <select
              value={qualityMode}
              onChange={(e) => setQualityMode(e.target.value as QualityMode)}
              className="select-input"
            >
              <option value="none">Single Draw (最快，冇重試)</option>
              <option value="duration_filter">Duration Filter (防截斷/防循環)</option>
            </select>
          </div>

          {qualityMode === "duration_filter" && (
            <div className="control-group">
              <label className="control-label">Max Attempts：</label>
              <input
                type="number"
                min={1}
                max={8}
                value={maxAttempts}
                onChange={(e) => setMaxAttempts(Math.min(8, Math.max(1, Math.round(Number(e.target.value)) || 1)))}
                className="number-input"
              />
            </div>
          )}

          <button
            className="synthesize-btn"
            onClick={handleSynthesize}
            disabled={isSynthesizing || !engineReady || !inputText.trim()}
            style={refAudioFile ? {
              background: "linear-gradient(135deg, #00f2fe 0%, #4facfe 100%)",
              color: "#000",
              fontWeight: 700,
              boxShadow: "0 0 16px rgba(0, 242, 254, 0.4)",
            } : undefined}
          >
            {isSynthesizing ? (
              <>
                <RefreshCw size={18} className="spin-icon" /> {refAudioFile ? "克隆語音合成中..." : "合成中..."}
              </>
            ) : (
              <>
                <Sparkles size={18} /> {refAudioFile ? "🎙️ 克隆自訂語音 (Synthesize Clone)" : "生成語音 (Synthesize)"}
              </>
            )}
          </button>

          {isSynthesizing && (
            <button
              className="sample-btn danger-btn"
              onClick={() => {
                userCancelledRef.current = true;
                cancelSynthesis(currentRequestIdRef.current ?? undefined);
              }}
            >
              <X size={14} /> 取消
            </button>
          )}
        </div>

        {isSynthesizing && progress && (
          <div style={{ fontSize: "0.8rem", opacity: 0.6, marginTop: 8 }}>
            第 {progress.chunk + 1}/{progress.n_chunks} 段 · frame {progress.frame}/{progress.max_frames}
            {progress.max_draws > 1 ? ` · draw ${progress.draw}/${progress.max_draws}` : ""}
          </div>
        )}

        {errorMessage && (
          <div className="error-banner">
            <AlertCircle size={16} /> {errorMessage}
          </div>
        )}
      </div>

      {/* Audio Player Card */}
      {audioUrl && (
        <div className="audio-card">
          <div className="card-header">
            <div className="card-title">
              <Music size={18} color="#00f2fe" /> 語音播放與下載
            </div>
            {latencyMs !== null && (
              <span className="latency-tag">耗時: {latencyMs} ms</span>
            )}
            {synthMeta && (
              <>
                <span className="latency-tag">Seed: {synthMeta.seed}</span>
                <span className="latency-tag">時長: {synthMeta.duration_s.toFixed(2)} s</span>
                {synthMeta.truncated && (
                  <span className="latency-tag" style={{ color: "#f5a623" }}>輸出可能被截斷</span>
                )}
              </>
            )}
          </div>

          <div className="audio-player-wrapper" style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <audio
              ref={audioRef}
              controls
              src={audioUrl}
              autoPlay
              className="native-audio"
              onLoadedMetadata={(e) => {
                // A fresh src resets the element's rate — re-apply both, and keep
                // preservesPitch off so the preview matches the exported file.
                e.currentTarget.preservesPitch = false;
                e.currentTarget.playbackRate = playbackSpeed;
              }}
            />

            {/* Speed Control Selector */}
            <div style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              padding: "8px 12px",
              borderRadius: 6,
              background: "rgba(255, 255, 255, 0.03)",
              border: "1px solid rgba(255, 255, 255, 0.08)",
            }}>
              <div style={{ display: "flex", alignItems: "center", gap: 6, fontSize: "0.85rem", fontWeight: 500 }}>
                <Gauge size={16} color="#00f2fe" /> 播放速度 (Speed)：
                <span style={{ fontSize: "0.7rem", opacity: 0.5, fontWeight: 400 }}>
                  （非 1x 會同時改變音調，下載檔案同試聽一致）
                </span>
              </div>
              <div style={{ display: "flex", gap: 6 }}>
                {[0.75, 1.0, 1.25, 1.5, 2.0].map((rate) => (
                  <button
                    key={rate}
                    onClick={() => handleSpeedSelect(rate)}
                    style={{
                      padding: "4px 10px",
                      borderRadius: 4,
                      fontSize: "0.8rem",
                      fontWeight: 600,
                      cursor: "pointer",
                      border: rate === playbackSpeed ? "1px solid #00f2fe" : "1px solid rgba(255, 255, 255, 0.15)",
                      background: rate === playbackSpeed ? "rgba(0, 242, 254, 0.2)" : "rgba(255, 255, 255, 0.05)",
                      color: rate === playbackSpeed ? "#00f2fe" : "#ccc",
                      transition: "all 0.15s ease",
                    }}
                  >
                    {rate}x
                  </button>
                ))}
              </div>
            </div>

            {/* Export — WAV only. An "MP3" button used to sit here, but it merely
                relabelled the WAV bytes as audio/mp3 without ever encoding MP3;
                shipping a real encoder (lamejs) is not worth a dependency for a
                few seconds of speech. */}
            <button
              onClick={handleExportDownload}
              disabled={isExporting}
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                gap: 6,
                padding: "10px 14px",
                borderRadius: 6,
                background: "linear-gradient(135deg, #00f2fe 0%, #4facfe 100%)",
                color: "#000",
                fontWeight: 600,
                fontSize: "0.85rem",
                border: "none",
                cursor: isExporting ? "not-allowed" : "pointer",
                opacity: isExporting ? 0.7 : 1,
              }}
            >
              {isExporting ? <RefreshCw size={16} className="spin-icon" /> : <Download size={16} />}
              下載 WAV (無損 PCM{playbackSpeed !== 1.0 ? `，${playbackSpeed}x` : ""})
            </button>
          </div>
        </div>
      )}
    </div>
  );
};
