import { useState, useEffect, useRef, useCallback, useMemo } from "react";
import { LLMConfig, MemoryWarningLevel } from "./index";
import { createLLM } from "./modelFactory";
import { createEmbedder, type EmbedderInstance, type EmbeddingInput } from "./embedder";
import type { EmbedderConfig, EmbeddingOptions } from "./specs/Embedder.nitro";
import type { LiteRTLMInstance } from "./modelFactory";
import type { MemoryTracker, MemoryTrackerSummary } from "./memoryTracker";
import type { MemoryEstimate, MemoryForecast } from "./core/memoryEstimator";
import { ModelRegistry } from "./modelRegistry";
import { extractFileName } from "./core/modelPath";
import type { ModelInfo } from "./core/modelInfo";
import { LiteRTLMError, type LiteRTLMErrorCode } from "./core/errors";

/**
 * `value`, as the same object for as long as its contents stay the same.
 * Callers usually pass their config inline, a new object on every render, and
 * a new config loads the model again.
 */
function useStable<T extends object>(value: T): T {
  const contents = JSON.stringify(value);
  // eslint-disable-next-line react-hooks/exhaustive-deps -- `contents` stands for `value`
  return useMemo(() => value, [contents]);
}

export interface UseModelConfig extends LLMConfig {
  autoLoad?: boolean;
  /**
   * Expected SHA-256 of the downloaded model (64 hex characters) — see
   * `ModelDownloadOptions.sha256`. Ignored for a local path.
   */
  sha256?: string;
  /**
   * Enable memory tracking using native ArrayBuffers (v0.35+).
   * When enabled, memory usage is tracked after each inference call
   * using `NitroModules.createNativeArrayBuffer()` for zero-copy storage.
   * @default false
   */
  enableMemoryTracking?: boolean;
  /**
   * Maximum number of memory snapshots to store.
   * Each snapshot uses 32 bytes of native memory.
   * @default 256
   */
  maxMemorySnapshots?: number;
}

export interface UseModelResult {
  model: LiteRTLMInstance | null;
  isReady: boolean;
  isGenerating: boolean;
  downloadProgress: number;
  /**
   * Why the last load or generate() failed (null if it didn't). Starting
   * another clears it; a cancelled generate() doesn't set it.
   */
  error: string | null;
  /**
   * Typed code of `error` (null if there is none, or it is untyped), e.g.
   * `'MEMORY_ESTIMATE_EXCEEDED'`, `'MODEL_TYPE_MISMATCH'`, `'INVALID_INPUT'`.
   */
  errorCode: LiteRTLMErrorCode | null;
  /**
   * What the loaded bundle declares about itself — modalities, default context,
   * backends, thinking/tool support, sampler defaults (null until loaded).
   */
  modelInfo: ModelInfo | null;
  generate: (prompt: string) => Promise<string>;
  reset: () => void;
  /**
   * Delete a model file. Without a fileName, the hook's own: derived from the
   * URL/path passed to useModel, and unloaded first.
   */
  deleteModel: (fileName?: string) => Promise<void>;
  load: () => Promise<void>;
  /** Free the engine and its memory. The file stays, and load() loads it again. */
  unload: () => Promise<void>;
  /**
   * Memory tracker instance (available when enableMemoryTracking is true).
   * Uses native ArrayBuffers allocated via `NitroModules.createNativeArrayBuffer()`
   * for efficient, zero-copy memory usage tracking.
   */
  memoryTracker: MemoryTracker | null;
  /**
   * Current memory tracking summary (null if tracking is disabled).
   * Updates automatically after each inference call.
   */
  memorySummary: MemoryTrackerSummary | null;
  /**
   * Pre-flight memory estimate for the loaded model (null until loaded).
   * Refreshed after each load.
   */
  memoryEstimate: MemoryEstimate | null;
  /**
   * Context-window / KV-cache growth forecast for the active conversation.
   * Refreshed after each generate() call — watch `nearingLimit` to warn users
   * before the context (and its memory) runs out.
   */
  memoryForecast: MemoryForecast | null;
  /**
   * Last OS memory-pressure warning received while this hook was mounted
   * (null if none). Reset on each successful load. Android 14–17 never
   * reports 'critical': check `model.getMemoryUsage().isLowMemory` there.
   */
  memoryWarning: MemoryWarningLevel | null;
}

export function useModel(
  pathOrUrl: string,
  config?: UseModelConfig,
): UseModelResult {
  const modelRef = useRef<LiteRTLMInstance | null>(null);
  // What modelRef holds, as state: handing the instance out takes a render
  const [model, setModel] = useState<LiteRTLMInstance | null>(null);
  // generate() calls running or waiting their turn (the instance runs one at
  // a time): isGenerating stays true until the last of them ends
  const pendingGenerations = useRef(0);
  const [isReady, setIsReady] = useState(false);
  const [isGenerating, setIsGenerating] = useState(false);
  const [downloadProgress, setDownloadProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [errorCode, setErrorCode] = useState<LiteRTLMErrorCode | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [memorySummary, setMemorySummary] =
    useState<MemoryTrackerSummary | null>(null);
  const [memoryEstimate, setMemoryEstimate] = useState<MemoryEstimate | null>(
    null,
  );
  const [memoryForecast, setMemoryForecast] = useState<MemoryForecast | null>(
    null,
  );
  const [memoryWarning, setMemoryWarning] =
    useState<MemoryWarningLevel | null>(null);

  const {
    autoLoad = true,
    sha256,
    enableMemoryTracking = false,
    maxMemorySnapshots = 256,
    ...loadConfig
  } = config ?? {};
  const nativeConfig = useStable<LLMConfig>(loadConfig);

  /**
   * Refresh memory summary from the tracker's native buffer.
   */
  const refreshMemorySummary = useCallback(() => {
    if (modelRef.current?.memoryTracker) {
      setMemorySummary(modelRef.current.memoryTracker.getSummary());
    }
  }, []);

  // Moved by each load, by unload() and when the instance closes: a load
  // that finds it moved was overtaken, and its outcome is not this hook's any more
  const latestLoad = useRef(0);

  // Initialize the model instance
  useEffect(() => {
    modelRef.current = createLLM({
      enableMemoryTracking,
      maxMemorySnapshots,
    });
    setModel(modelRef.current);

    // Reset ready state — the new instance has no model loaded yet.
    // This prevents stale isReady=true after Fast Refresh (which
    // preserves useState but re-runs useEffect).
    setIsReady(false);

    // Cleanup on unmount
    return () => {
      latestLoad.current += 1;
      try {
        modelRef.current?.close();
      } catch (e) {
        console.warn("Failed to close model", e);
      }
    };
  }, [enableMemoryTracking, maxMemorySnapshots]);

  const load = useCallback(async () => {
    const thisLoad = ++latestLoad.current;
    const overtaken = () => latestLoad.current !== thisLoad;
    setIsReady(false);
    setError(null);
    setErrorCode(null);
    setDownloadProgress(0);

    const llm = modelRef.current;
    if (!llm) return;
    try {
      // Delegate URL handling + download to the factory's loadModel,
      // passing our progress setter as the callback (eliminates
      // duplicate download logic that was previously in this hook).
      await llm.loadModel(pathOrUrl, nativeConfig, {
        sha256,
        onProgress: (progress) => {
          if (!overtaken()) setDownloadProgress(progress);
        },
      });
      if (overtaken()) return;
      // Surface bundle + memory intel and subscribe to OS pressure warnings
      setModelInfo(llm.getModelInfo());
      setMemoryWarning(null);
      setMemoryEstimate(llm.estimateMemory());
      setMemoryForecast(llm.getMemoryForecast());
      try {
        llm.setMemoryWarningCallback((level) => {
          setMemoryWarning(level);
          // On critical, Android has already freed the engine
          if (!llm.isReady()) setIsReady(false);
        });
      } catch {
        // Non-critical — older native builds may not support warnings
      }
      setIsReady(true);
    } catch (e: any) {
      if (overtaken()) return;
      setError(e.message || "Failed to load model");
      setErrorCode(e instanceof LiteRTLMError ? e.code : null);
      console.error(e);
    }
  }, [pathOrUrl, nativeConfig, sha256]);

  // The tracking options replace the instance (above), so they load again too
  useEffect(() => {
    if (autoLoad) {
      load();
    }
  }, [autoLoad, load, enableMemoryTracking, maxMemorySnapshots]);

  const generate = useCallback(
    async (prompt: string): Promise<string> => {
      if (!modelRef.current || !isReady) {
        throw new Error("Model not ready");
      }

      pendingGenerations.current++;
      setIsGenerating(true);
      setError(null);
      setErrorCode(null);
      try {
        const response = await modelRef.current.execute(
          [{ type: "text", text: prompt }],
          undefined
        );
        refreshMemorySummary();
        setMemoryForecast(modelRef.current.getMemoryForecast());
        return response;
      } catch (e: any) {
        const code = e instanceof LiteRTLMError ? e.code : null;
        if (code !== "INFERENCE_CANCELLED") {
          setError(e.message || "Generation failed");
          setErrorCode(code);
        }
        throw e;
      } finally {
        pendingGenerations.current--;
        if (pendingGenerations.current === 0) setIsGenerating(false);
      }
    },
    [isReady, refreshMemorySummary],
  );

  const reset = useCallback(() => {
    if (modelRef.current) {
      modelRef.current.resetConversation();
      setMemoryForecast(modelRef.current.getMemoryForecast());
    }
  }, []);

  const unload = useCallback(async () => {
    latestLoad.current += 1;
    setIsReady(false);
    setDownloadProgress(0);
    setModelInfo(null);
    setMemoryEstimate(null);
    setMemoryForecast(null);
    await modelRef.current?.unload();
  }, []);

  const deleteModel = useCallback(
    async (fileName?: string): Promise<void> => {
      const ownFile = extractFileName(pathOrUrl);
      const target = fileName ?? ownFile;
      // The engine keeps the file open: the space comes back once it is freed
      if (target === ownFile) await unload();
      ModelRegistry.deleteFile(target);
    },
    [pathOrUrl, unload],
  );

  return {
    model,
    isReady,
    isGenerating,
    downloadProgress,
    error,
    errorCode,
    modelInfo,
    generate,
    reset,
    deleteModel,
    load,
    unload,
    memoryTracker: model?.memoryTracker ?? null,
    memorySummary,
    memoryEstimate,
    memoryForecast,
    memoryWarning,
  };
}

export interface UseEmbedderConfig extends EmbedderConfig {
  /** Load as soon as the hook mounts (default true) */
  autoLoad?: boolean;
  /**
   * Expected SHA-256 of the downloaded model (64 hex characters) — see
   * `ModelDownloadOptions.sha256`. Ignored for a local path.
   */
  sha256?: string;
}

export interface UseEmbedderResult {
  embedder: EmbedderInstance | null;
  isReady: boolean;
  downloadProgress: number;
  error: string | null;
  /** Typed code of the last failure, e.g. `'MODEL_TYPE_MISMATCH'` */
  errorCode: LiteRTLMErrorCode | null;
  /** What the loaded bundle declares: dimension, input lengths, modalities (null until loaded) */
  modelInfo: ModelInfo | null;
  /** One vector for one input (rejects until ready) */
  embed: (input: EmbeddingInput, options?: EmbeddingOptions) => Promise<Float32Array>;
  /** One vector per input, in one engine call */
  embedBatch: (inputs: EmbeddingInput[], options?: EmbeddingOptions) => Promise<Float32Array[]>;
  load: () => Promise<void>;
}

/**
 * React hook managing an embedding model's lifecycle: download, pre-flight,
 * load, and cleanup on unmount — the embedding counterpart of `useModel`.
 *
 * @example
 * ```tsx
 * const { isReady, embed } = useEmbedder(EMBEDDING_GEMMA_2_TEXT_270M);
 * const onSearch = async (text: string) => {
 *   if (!isReady) return;
 *   const vector = await embed(EmbeddingTask.searchQuery(text), { normalize: true });
 *   // rank your stored vectors against it with topK()
 * };
 * ```
 */
export function useEmbedder(pathOrUrl: string, config?: UseEmbedderConfig): UseEmbedderResult {
  const embedderRef = useRef<EmbedderInstance | null>(null);
  const [embedder, setEmbedder] = useState<EmbedderInstance | null>(null);
  const [isReady, setIsReady] = useState(false);
  const [downloadProgress, setDownloadProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [errorCode, setErrorCode] = useState<LiteRTLMErrorCode | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);

  const { autoLoad = true, sha256, ...loadConfig } = config ?? {};
  const embedderConfig = useStable<EmbedderConfig>(loadConfig);

  // As in useModel: a load that finds this moved was overtaken
  const latestLoad = useRef(0);

  useEffect(() => {
    embedderRef.current = createEmbedder();
    setEmbedder(embedderRef.current);
    setIsReady(false);
    return () => {
      latestLoad.current += 1;
      try {
        embedderRef.current?.close();
      } catch (e) {
        console.warn("Failed to close embedder", e);
      }
    };
  }, []);

  const load = useCallback(async () => {
    const thisLoad = ++latestLoad.current;
    const overtaken = () => latestLoad.current !== thisLoad;
    setIsReady(false);
    setError(null);
    setErrorCode(null);
    setDownloadProgress(0);
    try {
      if (embedderRef.current) {
        await embedderRef.current.loadModel(pathOrUrl, embedderConfig, {
          sha256,
          onProgress: (progress) => {
            if (!overtaken()) setDownloadProgress(progress);
          },
        });
        if (overtaken()) return;
        setModelInfo(embedderRef.current.getModelInfo());
        setIsReady(true);
      }
    } catch (e: any) {
      if (overtaken()) return;
      setError(e.message || "Failed to load embedding model");
      setErrorCode(e instanceof LiteRTLMError ? e.code : null);
    }
  }, [pathOrUrl, embedderConfig, sha256]);

  useEffect(() => {
    if (autoLoad) load();
  }, [autoLoad, load]);

  const embed = useCallback(
    (input: EmbeddingInput, options?: EmbeddingOptions) => {
      if (!embedderRef.current || !isReady) {
        return Promise.reject(new LiteRTLMError("MODEL_NOT_LOADED", "The embedding model is not loaded yet."));
      }
      return embedderRef.current.embed(input, options);
    },
    [isReady],
  );

  const embedBatch = useCallback(
    (inputs: EmbeddingInput[], options?: EmbeddingOptions) => {
      if (!embedderRef.current || !isReady) {
        return Promise.reject(new LiteRTLMError("MODEL_NOT_LOADED", "The embedding model is not loaded yet."));
      }
      return embedderRef.current.embedBatch(inputs, options);
    },
    [isReady],
  );

  return {
    embedder,
    isReady,
    downloadProgress,
    error,
    errorCode,
    modelInfo,
    embed,
    embedBatch,
    load,
  };
}
