// src/api.ts — thin invoke/listen wrappers for the native Rust engine (see D2 contract).

import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { recordingBlobToWavFile } from "./utils/audioExporter";

// "fixed" (fastest, but duration varies run to run), "full" (slower, tighter duration
// variance), "greedy" (fully deterministic).
export type SampleMode = "fixed" | "full" | "greedy";
export type QualityMode = "none" | "duration_filter";

export type CmdErrorCode =
  | "cancelled"
  | "empty_text"
  | "invalid_options"
  | "unsupported_audio"
  | "reference_too_short"
  | "empty_generation"
  | "not_ready"
  | "busy"
  | "download"
  | "io"
  | "model"
  | "internal";

export interface CmdError {
  code: CmdErrorCode;
  message: string;
}

export type EnginePhase = "idle" | "downloading" | "loading" | "ready" | "error";

export interface EngineStatus {
  phase: EnginePhase;
  message: string | null;
  model_revision: string | null;
  model_dir: string | null;
  app_version: string;
  backend: "rust-ort";
}

export interface ModelDownloadEvent {
  file: string;
  file_index: number;
  n_files: number;
  downloaded_bytes: number;
  total_bytes: number;
}

export interface SynthProgressEvent {
  request_id: string;
  chunk: number;
  n_chunks: number;
  draw: number;
  max_draws: number;
  frame: number;
  max_frames: number;
  phase: "preparing" | "generating" | "decoding" | "done";
}

export interface SynthArgs {
  request_id: string;
  text: string;
  sample_mode: SampleMode;
  quality: QualityMode;
  max_attempts: number;
  seed: number | null;
  ref_audio_path: string | null;
}

export interface SynthChunkMeta {
  text: string;
  phoneme: string;
  duration_s: number;
  expected_s: number | null;
  draws: number;
  truncated: boolean;
}

export interface SynthMeta {
  request_id: string;
  phonemes: string;
  latency_ms: number;
  seed: number;
  sample_rate: number;
  channels: number;
  duration_s: number;
  truncated: boolean;
  sample_mode: string;
  quality: string;
  chunks: SynthChunkMeta[];
}

export interface SynthResult {
  audioBlob: Blob;
  meta: SynthMeta;
}

export interface ModelUpdateStatus {
  current_revision: string | null;
  latest_revision: string | null;
  update_available: boolean;
}

export function isTauri(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export function isCmdError(e: unknown): e is CmdError {
  return (
    typeof e === "object" &&
    e !== null &&
    typeof (e as CmdError).code === "string" &&
    typeof (e as CmdError).message === "string"
  );
}

export function cmdErrorMessage(e: unknown): string {
  if (isCmdError(e)) return e.message;
  if (e instanceof Error) return e.message;
  return String(e);
}

export function isCancelled(e: unknown): boolean {
  return isCmdError(e) && e.code === "cancelled";
}

/** Parse `[u32 LE meta_len][meta JSON][WAV bytes]` into a Blob + metadata. */
export function parseSynthResponse(buf: ArrayBuffer): SynthResult {
  const view = new DataView(buf);
  const metaLen = view.getUint32(0, true);
  const metaBytes = new Uint8Array(buf, 4, metaLen);
  const meta = JSON.parse(new TextDecoder("utf-8").decode(metaBytes)) as SynthMeta;
  const wav = buf.slice(4 + metaLen);
  return { audioBlob: new Blob([wav], { type: "audio/wav" }), meta };
}

export function startEngine(): Promise<void> {
  return invoke<void>("start_engine");
}

export function getEngineStatus(): Promise<EngineStatus> {
  return invoke<EngineStatus>("get_engine_status");
}

export function onEngineStatus(cb: (s: EngineStatus) => void): Promise<UnlistenFn> {
  return listen<EngineStatus>("engine-status", (e) => cb(e.payload));
}

export function onModelDownload(cb: (d: ModelDownloadEvent) => void): Promise<UnlistenFn> {
  return listen<ModelDownloadEvent>("model-download", (e) => cb(e.payload));
}

export function onSynthProgress(cb: (p: SynthProgressEvent) => void): Promise<UnlistenFn> {
  return listen<SynthProgressEvent>("synth-progress", (e) => cb(e.payload));
}

export async function synthesize(args: SynthArgs): Promise<SynthResult> {
  const buf = await invoke<ArrayBuffer>("synthesize", { args });
  return parseSynthResponse(buf);
}

export function cancelSynthesis(requestId?: string): Promise<void> {
  return invoke<void>("cancel_synthesis", { requestId });
}

export async function phonemize(text: string): Promise<string> {
  if (!text.trim()) return "";
  return await invoke<string>("phonemize", { text });
}

export function checkModelUpdate(): Promise<ModelUpdateStatus> {
  return invoke<ModelUpdateStatus>("check_model_update");
}

export function applyModelUpdate(): Promise<void> {
  return invoke<void>("apply_model_update");
}

const SUPPORTED_EXTS = ["wav", "mp3", "m4a", "flac", "ogg"];

function extFromName(name: string): string | null {
  const m = /\.([A-Za-z0-9]+)$/.exec(name);
  const ext = m ? m[1].toLowerCase() : null;
  return ext && SUPPORTED_EXTS.includes(ext) ? ext : null;
}

function extFromMime(mime: string): string | null {
  const t = mime.toLowerCase();
  if (t.includes("wav")) return "wav";
  if (t.includes("mpeg") || t.includes("mp3")) return "mp3";
  if (t.includes("mp4") || t.includes("m4a") || t.includes("aac")) return "m4a";
  if (t.includes("flac")) return "flac";
  if (t.includes("ogg")) return "ogg";
  return null;
}

/** Pick a supported extension for a File/Blob (name first, then mime, default wav). */
export function refAudioExt(blob: Blob | File): string {
  const name = "name" in blob ? (blob as File).name : "";
  return extFromName(name) ?? extFromMime(blob.type) ?? "wav";
}

/** Store reference audio on the Rust side; returns the absolute path to pass as ref_audio_path. */
export async function saveReferenceAudio(blob: Blob | File, ext?: string): Promise<string> {
  // symphonia cannot decode webm/opus, so convert webm input to WAV first.
  const name = "name" in blob ? (blob as File).name : "";
  const isWebm =
    name.toLowerCase().endsWith(".webm") || blob.type.toLowerCase().includes("webm");
  if (isWebm) {
    const wavFile = await recordingBlobToWavFile(blob, "reference.wav");
    const wavBuf = await wavFile.arrayBuffer();
    return await invoke<string>("save_reference_audio", new Uint8Array(wavBuf), {
      headers: { "x-file-ext": "wav" },
    });
  }
  const buf = await blob.arrayBuffer();
  return await invoke<string>("save_reference_audio", new Uint8Array(buf), {
    headers: { "x-file-ext": ext ?? refAudioExt(blob) },
  });
}

export async function getHfToken(): Promise<string> {
  try {
    return await invoke<string>("get_hf_token");
  } catch {
    return "";
  }
}

export async function setHfToken(token: string): Promise<void> {
  await invoke("set_hf_token", { token });
}

export function newRequestId(): string {
  return typeof crypto !== "undefined" && "randomUUID" in crypto
    ? crypto.randomUUID()
    : `req-${Date.now()}-${Math.random().toString(36).slice(2)}`;
}
