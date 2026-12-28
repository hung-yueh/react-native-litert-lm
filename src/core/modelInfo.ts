/**
 * Bundle metadata, backend choice and load pre-flight — pure functions over
 * what the engine reads from a `.litertlm` header (LiteRT-LM model info).
 * The capability facts come from the bundle itself, never from its file name.
 */
import type { Backend, LLMConfig, SpeculativeDecodingMode } from "../specs/LiteRTLM.nitro";
import type { EmbedderConfig } from "../specs/Embedder.nitro";
import type {
  Modality,
  ModelType,
  NativeDeviceInfo,
  NativeModelInfo,
  NpuBrand,
} from "../specs/ModelInspector.nitro";
import { LiteRTLMError } from "./errors";
import { LITERT_LM_VERSION, compareVersions } from "./version";
import { resolveMaxContextTokens } from "./memoryEstimator";

export type { Modality, ModelType, NpuBrand };

/** The default sampler a bundle declares. */
export type SamplerType = "topK" | "topP" | "greedy";

/** The NPU a bundle (or one of its modalities) was compiled for. */
export interface NpuTarget {
  brand: NpuBrand;
  /** Target SoC, e.g. "SM8750"; null when not declared */
  socName: string | null;
}

/** Everything a `.litertlm` bundle declares about itself, read without loading weights. */
export interface ModelInfo {
  /** The local file that was inspected */
  path: string;
  fileSizeBytes: number;
  /** `'llm'` for generation, `'embedding'` for {@link createEmbedder}, `'unknown'` for older bundles */
  type: ModelType;
  /** Input modalities the bundle accepts */
  modalities: Record<Modality, boolean>;
  /**
   * The bundle's default context size (LiteRT-LM 0.19+): for an LLM, the
   * context the engine would start with, not the most it supports; for an
   * embedding bundle, its longest input. 0 when undeclared.
   */
  defaultContextTokens: number;
  /**
   * @deprecated Since LiteRT-LM 0.19 this is the bundle's default context, not
   * its maximum. Use `defaultContextTokens`, which holds the same value.
   * Removed in 1.0.
   */
  maxContextTokens: number;
  /** True when the model graph's context size is configurable; false = fixed by the graph */
  dynamicContext: boolean;
  /** Oldest LiteRT-LM runtime that can run the bundle, when declared */
  minRuntimeVersion: string | null;
  /**
   * Backends per modality, in the engine's order: those the bundle names, or
   * the CPU and the GPU when it names none, as most do. Empty for a modality
   * the bundle doesn't have.
   */
  backends: Record<Modality, Backend[]>;
  /** NPU targets, for modalities whose metadata names a chip (published NPU builds don't) */
  npu: Partial<Record<Modality, NpuTarget>>;
  /** Generation capabilities (LLM bundles) */
  llm?: {
    supportsThinking: boolean;
    supportsFunctionCalling: boolean;
    /** Ships a multi-token-prediction drafter (`enableSpeculativeDecoding`) */
    speculativeDecoding: boolean;
    /** The author's intended sampler, when declared */
    samplerDefaults: { type: SamplerType; temperature: number; topK: number; topP: number } | null;
    /** Largest visual-token budget per image; null without vision */
    maxVisionTokenBudget: number | null;
    /** Visual-token budgets the vision encoder was compiled for */
    visionTokenOptions: number[];
  };
  /** Embedding capabilities (embedding bundles) */
  embedding?: {
    /** Output width before any `outputSize` truncation; null when undeclared */
    dimension: number | null;
    /** Input lengths (tokens) the encoder was compiled for */
    inputLengthOptions: number[];
    maxVisionTokenBudget: number | null;
    visionTokenOptions: number[];
  };
}

/** The device facts backend selection depends on. */
export interface DeviceInfo extends Omit<NativeDeviceInfo, "platform"> {
  platform: "ios" | "android";
}

const MODALITIES: Modality[] = ["text", "vision", "audio", "video"];
const SAMPLERS: Record<number, SamplerType> = { 1: "topK", 2: "topP", 3: "greedy" };

const orNull = (n: number): number | null => (n >= 0 ? n : null);

/** Normalize the native reading into {@link ModelInfo}. */
export function normalizeModelInfo(path: string, native: NativeModelInfo): ModelInfo {
  const byModality = new Map(native.modalities.map((m) => [m.modality, m]));
  const modalities = {} as Record<Modality, boolean>;
  const backends = {} as Record<Modality, Backend[]>;
  const npu: Partial<Record<Modality, NpuTarget>> = {};
  for (const modality of MODALITIES) {
    const m = byModality.get(modality);
    modalities[modality] = m?.supported ?? false;
    // A real vision encoder always reports its compiled signatures; some
    // bundles (the text-only EmbeddingGemma 2) claim vision without one.
    if (modality === "vision" && native.visionSignatureSelection.length === 0) {
      modalities.vision = false;
    }
    backends[modality] = m ? [...m.backends] : [];
    if (m && (m.npuBrand !== "unknown" || m.socName)) {
      npu[modality] = { brand: m.npuBrand, socName: m.socName ?? null };
    }
  }

  const info: ModelInfo = {
    path,
    fileSizeBytes: native.fileSizeBytes,
    type: native.modelType,
    modalities,
    defaultContextTokens: Math.max(0, native.maxContextTokens),
    maxContextTokens: Math.max(0, native.maxContextTokens),
    dynamicContext: native.isDynamicContext,
    minRuntimeVersion: native.minRuntimeVersion ?? null,
    backends,
    npu,
  };

  const samplerType = SAMPLERS[native.samplerType];
  if (native.modelType !== "embedding") {
    info.llm = {
      supportsThinking: native.supportsThinking,
      supportsFunctionCalling: native.supportsFunctionCalling,
      speculativeDecoding: native.hasSpeculativeDecoding,
      samplerDefaults: samplerType
        ? {
            type: samplerType,
            temperature: native.samplerTemperature,
            topK: native.samplerTopK,
            topP: native.samplerTopP,
          }
        : null,
      maxVisionTokenBudget: modalities.vision ? orNull(native.maxVisionTokenBudget) : null,
      visionTokenOptions: [...native.visionSignatureSelection],
    };
  }
  if (native.modelType === "embedding") {
    info.embedding = {
      dimension: orNull(native.embeddingDimension),
      inputLengthOptions: [...native.embeddingSignatureSelection],
      maxVisionTokenBudget: modalities.vision ? orNull(native.maxVisionTokenBudget) : null,
      visionTokenOptions: [...native.visionSignatureSelection],
    };
  }
  return info;
}

/** Result of {@link recommendBackend}. */
export interface BackendRecommendation {
  /** The backend to load with */
  backend: Backend;
  /** Every usable backend for this bundle on this device, best first */
  candidates: Backend[];
  /** False when the bundle targets hardware this device lacks (e.g. another SoC's NPU) */
  compatible: boolean;
  /** Why — log it, or show it in a model picker */
  reason: string;
}

/** Options for {@link recommendBackend}. */
export interface RecommendBackendOptions {
  /**
   * `'speed'` (default) follows the engine's order for the bundle;
   * `'compatibility'` puts CPU first whenever the bundle allows it.
   */
  prefer?: "speed" | "compatibility";
  /** This device. Without it, GPU is assumed present and SoC-specific NPU builds are skipped. */
  device?: DeviceInfo;
}

// "Tensor_G5" in a bundle is "Tensor G5" in Build.SOC_MODEL
const socKey = (name: string) => name.trim().toUpperCase().replace(/_/g, " ");

/**
 * Pick the backend for a bundle on this device: the first in the engine's
 * order (`ModelInfo.backends.text`) that the device can run. No GPU driver
 * drops `'gpu'`, a bundle that names another chip drops `'npu'`, and iOS has
 * no NPU backend. For a bundle that names no backend, as most do, that is the
 * CPU; `candidates` tells whether the GPU is an option.
 */
export function recommendBackend(
  info: ModelInfo,
  options: RecommendBackendOptions = {},
): BackendRecommendation {
  const { device, prefer = "speed" } = options;
  const declared = info.backends.text;
  if (declared.length === 0) {
    return {
      backend: "cpu",
      candidates: ["cpu"],
      compatible: true,
      reason: "The bundle declares no backend constraints; CPU is the safe default.",
    };
  }

  const dropped: string[] = [];
  const npuTarget = info.npu.text;
  let candidates = declared.filter((backend) => {
    if (backend === "gpu" && device && !device.gpuAvailable) {
      dropped.push(`gpu (no ${device.platform === "android" ? "OpenCL" : "Metal"} driver)`);
      return false;
    }
    if (backend === "npu") {
      if (device?.platform === "ios") {
        dropped.push("npu (no NPU backend on iOS)");
        return false;
      }
      if (npuTarget?.socName) {
        if (!device?.socModel || socKey(device.socModel) !== socKey(npuTarget.socName)) {
          dropped.push(`npu (built for ${npuTarget.socName}, device is ${device?.socModel ?? "unknown"})`);
          return false;
        }
      }
    }
    return true;
  });

  if (prefer === "compatibility" && candidates.includes("cpu")) {
    candidates = ["cpu", ...candidates.filter((b) => b !== "cpu")];
  }

  if (candidates.length === 0) {
    return {
      backend: declared[0],
      candidates: [],
      compatible: false,
      reason:
        `This bundle only runs on ${declared.join(", ")}, which this device cannot provide: ` +
        `${dropped.join("; ")}. Pick another variant of the model.`,
    };
  }
  const why = dropped.length ? ` Skipped ${dropped.join("; ")}.` : "";
  return {
    backend: candidates[0],
    candidates,
    compatible: true,
    reason: `Backends in the engine's order: ${declared.join(" > ")}; using ${candidates[0]}.${why}`,
  };
}

/**
 * 0.7's default for `multimodal` when unset: on for Gemma 3n / Gemma 3 file
 * names. Native code applies it only when a bundle's metadata can't be read
 * (readable bundles load the encoders they declare); deprecated, gone in 1.0.
 */
export function legacyMultimodalHint(modelPath: string): boolean {
  const name = (modelPath.split("/").pop() ?? "").toLowerCase();
  return name.includes("3n") || name.includes("gemma3");
}

/**
 * Refuse a bundle of the wrong type (`MODEL_TYPE_MISMATCH`) or one needing a
 * newer runtime than this package ships (`RUNTIME_TOO_OLD`).
 */
function assertLoadable(
  info: ModelInfo,
  expectType: Exclude<ModelType, "unknown">,
  runtimeVersion: string = LITERT_LM_VERSION,
): void {
  if (info.type !== "unknown" && info.type !== expectType) {
    const hint =
      info.type === "embedding"
        ? " Load it with createEmbedder() instead."
        : " Load it with createLLM() instead.";
    throw new LiteRTLMError(
      "MODEL_TYPE_MISMATCH",
      `${info.path} is ${info.type === "embedding" ? "an embedding" : "an LLM"} bundle.${hint}`,
    );
  }
  if (info.minRuntimeVersion && compareVersions(info.minRuntimeVersion, runtimeVersion) > 0) {
    throw new LiteRTLMError(
      "RUNTIME_TOO_OLD",
      `${info.path} needs LiteRT-LM ${info.minRuntimeVersion} or newer; this package ships ${runtimeVersion}.`,
    );
  }
}

/**
 * The backend to fill in when the caller chose none. A bundle this device
 * cannot run at all (an NPU build for another SoC) fails here with the
 * reason, rather than as an opaque engine error after every fallback.
 */
function compatibleRecommendation(info: ModelInfo, device?: DeviceInfo): BackendRecommendation {
  const rec = recommendBackend(info, { device });
  if (!rec.compatible) {
    throw new LiteRTLMError("UNSUPPORTED", `${info.path}: ${rec.reason}`);
  }
  return rec;
}

/**
 * The one speculative-decoding mode a mode and the legacy boolean ask for:
 * the mode wins; `true` is `'on'` and `false` is `'off'`; neither leaves the
 * engine's default. Native code gets only the mode.
 */
export function speculativeModeOf(
  mode: SpeculativeDecodingMode | undefined,
  enabled: boolean | undefined,
): SpeculativeDecodingMode | undefined {
  if (mode !== undefined) return mode;
  if (enabled === undefined) return undefined;
  return enabled ? "on" : "off";
}

/**
 * The config to size memory with: `config`, with the context capped at the
 * size a fixed-size graph declares. The engine can't give such a graph more
 * than that, so the memory estimate and `getMemoryForecast()` shouldn't
 * assume more either. Only the sizing changes: native still gets the
 * caller's number. A dynamic graph's declared size is just its default
 * (LiteRT-LM 0.19), so it caps nothing.
 */
export function sizingConfig(info: ModelInfo | null, config: LLMConfig | undefined): LLMConfig | undefined {
  if (!info || info.dynamicContext || info.defaultContextTokens <= 0) return config;
  const requested = resolveMaxContextTokens(config);
  if (requested <= info.defaultContextTokens) return config;
  return { ...config, maxContextTokens: info.defaultContextTokens };
}

/** Result of {@link preflightLoad}. */
export interface PreflightResult {
  /** The config to load with: backend chosen, unsupported options dropped */
  config: LLMConfig;
  /** Whether `config` differs from the caller's */
  changed: boolean;
  /** Adjustments that were made, worth logging */
  notes: string[];
}

/** Options for {@link preflightLoad}. */
export interface PreflightOptions {
  device?: DeviceInfo;
  /** The model type the caller is loading (default `'llm'`) */
  expectType?: Exclude<ModelType, "unknown">;
  /** Runtime to check `minRuntimeVersion` against (default: this package's engine) */
  runtimeVersion?: string;
}

/**
 * Check a bundle against a load config before any weights are touched, and
 * resolve what the caller left open. Throws `MODEL_TYPE_MISMATCH` (an
 * embedding bundle passed to createLLM, or vice versa), `RUNTIME_TOO_OLD`, and
 * — when no backend was given — `UNSUPPORTED` for a bundle this device can't run.
 * Fills `backend` from {@link recommendBackend} when omitted, and drops a
 * speculative-decoding request the bundle has no drafter for. The context is
 * not clamped: since LiteRT-LM 0.19 a bundle declares its default context, not
 * its maximum, and the engine itself caps a fixed-size graph.
 */
export function preflightLoad(
  info: ModelInfo,
  config: LLMConfig | undefined,
  options: PreflightOptions = {},
): PreflightResult {
  assertLoadable(info, options.expectType ?? "llm", options.runtimeVersion);

  const notes: string[] = [];
  const resolved: LLMConfig = { ...config };
  let changed = false;
  if (resolved.backend === undefined) {
    // CPU is also the native default, so only an upgrade is written back.
    const rec = compatibleRecommendation(info, options.device);
    if (rec.backend !== "cpu") {
      resolved.backend = rec.backend;
      changed = true;
      notes.push(`Using the ${rec.backend} backend: ${rec.reason}`);
    }
  }
  if (config?.multimodal === true && !info.modalities.vision && !info.modalities.audio) {
    notes.push("multimodal: true, but this bundle has no vision or audio encoder — loading text-only.");
  }
  // Without a drafter there is nothing to speculate with: iOS skips the
  // setting, but Android's SDK fails the whole load, so drop it up front on
  // both: the engine's default, as before speculative modes existed.
  const requested = speculativeModeOf(config?.speculativeDecodingMode, config?.enableSpeculativeDecoding);
  if ((requested === "on" || requested === "adaptive") && info.llm && !info.llm.speculativeDecoding) {
    const setting = config?.speculativeDecodingMode !== undefined
      ? `speculativeDecodingMode '${config.speculativeDecodingMode}'`
      : "enableSpeculativeDecoding";
    delete resolved.speculativeDecodingMode;
    delete resolved.enableSpeculativeDecoding;
    changed = true;
    notes.push(`${setting}: this bundle has no multi-token-prediction drafter — loading without it.`);
  }
  return { config: resolved, changed, notes };
}

/** Result of {@link preflightEmbedder}. */
export interface EmbedderPreflightResult {
  /** The config to load with: backend chosen, input length fitted */
  config: EmbedderConfig;
  /** Whether `config` differs from the caller's */
  changed: boolean;
  /** Adjustments that were made, worth logging */
  notes: string[];
}

/**
 * {@link preflightLoad} for embedding bundles: refuses an LLM bundle
 * (`MODEL_TYPE_MISMATCH`), one needing a newer runtime (`RUNTIME_TOO_OLD`),
 * and — when no backend was given — one this device can't run
 * (`UNSUPPORTED`); otherwise fills the backend from the bundle (so a per-SoC
 * NPU build runs on its NPU) and caps `maxInputLength` at the longest input
 * the encoder was compiled for.
 */
export function preflightEmbedder(
  info: ModelInfo,
  config: EmbedderConfig | undefined,
  options: Omit<PreflightOptions, "expectType"> = {},
): EmbedderPreflightResult {
  assertLoadable(info, "embedding", options.runtimeVersion);

  const notes: string[] = [];
  const resolved: EmbedderConfig = { ...config };
  let changed = false;
  if (resolved.backend === undefined) {
    const rec = compatibleRecommendation(info, options.device);
    if (rec.backend !== "cpu") {
      resolved.backend = rec.backend;
      changed = true;
      notes.push(`Using the ${rec.backend} backend: ${rec.reason}`);
    }
  }
  const lengths = info.embedding?.inputLengthOptions ?? [];
  const longest = lengths.length ? Math.max(...lengths) : 0;
  if (resolved.maxInputLength !== undefined && longest > 0 && resolved.maxInputLength > longest) {
    notes.push(
      `maxInputLength ${resolved.maxInputLength} exceeds the encoder's longest input of ${longest}; using ${longest}.`,
    );
    resolved.maxInputLength = longest;
    changed = true;
  }
  return { config: resolved, changed, notes };
}
