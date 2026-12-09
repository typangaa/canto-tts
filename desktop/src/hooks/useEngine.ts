// src/hooks/useEngine.ts — event-driven engine status (no polling).

import { useState, useEffect, useCallback } from "react";
import {
  startEngine,
  getEngineStatus,
  onEngineStatus,
  onModelDownload,
  isTauri,
  cmdErrorMessage,
  type EngineStatus,
  type ModelDownloadEvent,
} from "../api";

export function useEngine() {
  const [status, setStatus] = useState<EngineStatus | null>(null);
  const [download, setDownload] = useState<ModelDownloadEvent | null>(null);
  const [startError, setStartError] = useState<string | null>(null);

  const start = useCallback(async () => {
    setStartError(null);
    try {
      await startEngine();
    } catch (e) {
      setStartError(cmdErrorMessage(e));
    }
  }, []);

  useEffect(() => {
    if (!isTauri()) return;
    let cancelled = false;
    const unlistens: Array<() => void> = [];

    (async () => {
      const u1 = await onEngineStatus((s) => {
        setStatus(s);
        if (s.phase !== "downloading") setDownload(null);
      });
      const u2 = await onModelDownload((d) => setDownload(d));
      if (cancelled) {
        u1();
        u2();
        return;
      }
      unlistens.push(u1, u2);
      try {
        setStatus(await getEngineStatus());
      } catch (e) {
        setStartError(cmdErrorMessage(e));
      }
      await start();
    })();

    return () => {
      cancelled = true;
      unlistens.forEach((u) => u());
    };
  }, [start]);

  // retry = idempotent start_engine again (after an error phase)
  const retry = useCallback(() => {
    setDownload(null);
    void start();
  }, [start]);

  return { status, download, retry, startError };
}
