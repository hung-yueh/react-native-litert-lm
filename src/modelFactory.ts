import { NitroModules } from "react-native-nitro-modules";
import {
  LiteRTLM,
  LLMConfig,
  Message,
  MultimodalPart,
  ExecuteOptions,
  SpeculativeDecodingMode,
} from "./specs/LiteRTLM.nitro";
import { createMemoryTracker, MemoryTracker } from "./memoryTracker";
import { ModelRegistry, type ModelDownloadOptions } from "./modelRegistry";
import {
  isLegacyInferenceMethod,
  routeLegacyInference,
  TokenCallback,
} from "./inferenceRouting";
import {
  estimateMemory,
  estimateKvCacheBytesPerToken,
  forecastMemory,
  resolveMaxContextTokens,
  evaluateBudget,
  type MemoryEstimate,
  type MemoryForecast,
  type MemoryBudget,
  type BudgetLevel,
} from "./core/memoryEstimator";
import { LiteRTLMError, MemoryError } from "./core/errors";
import {
  isContextWindowFull,
  isWrapperRejection,
  toLiteRTLMError,
  type NativePhase,
} from "./core/nativeError";
import {
  legacyMultimodalHint,
  preflightLoad,
  sizingConfig,
  speculativeModeOf,
  type ModelInfo,
} from "./core/modelInfo";
import { warnDeprecated } from "./core/deprecations";
import { toLocalPath } from "./core/modelPath";
import { inspectModel, tryGetDeviceInfo } from "./modelInspector";
import {
  createStreamEventParser,
  NATIVE_THINKING_CHANNEL,
  DEFAULT_CHANNELS,
  type StreamEvent,
  type StreamChannel,
} from "./core/streamEvents";

/** Callback receiving typed streaming events from `executeWithEvents`. */
export type StreamEventCallback = (event: StreamEvent) => void;

/** Options for {@link LiteRTLMInstance.createConversation}. */
export interface ConversationOptions {
  /** Override the session-level `systemPrompt` for this conversation. */
  systemPrompt?: string;
  /**
   * Speculative decoding (the bundle's multi-token drafter, e.g. Gemma 4's
   * MTP) for this conversation: `'off'`, `'on'`, `'adaptive'` (speculate only
   * while the engine measures it to be faster), or a boolean (`true` is
   * `'on'`). Unset follows the session's `LLMConfig.speculativeDecodingMode` /
   * `enableSpeculativeDecoding`. `'on'` and `'adaptive'` load the drafter on
   * first use.
   */
  speculativeDecoding?: boolean | SpeculativeDecodingMode;
}

/**
 * A logical conversation sharing the loaded engine with other conversations.
 *
 * One engine holds one native context at a time: switching between
 * conversations replays the target's transcript into a fresh context
 * (re-prefill on the next message — expect seconds of extra latency on long
 * transcripts). Multimodal turns replay as text placeholders (`[Image]`,
 * `[Audio]`); images/audio are not re-encoded on switch.
 */
export interface ConversationHandle {
  /** Stable identifier for this conversation. */
  readonly id: string;
  /** Run inference in this conversation (switches native context if needed). */
  execute(
    parts: MultimodalPart[],
    onToken?: TokenCallback,
    options?: ExecuteOptions,
  ): Promise<string>;
  /** Typed-event variant of {@link execute}. */
  executeWithEvents(
    parts: MultimodalPart[],
    onEvent: StreamEventCallback,
    options?: ExecuteOptions,
  ): Promise<string>;
  /** This conversation's transcript (live when active, snapshot otherwise). */
  getHistory(): Message[];
  /** Drop this conversation's transcript; further calls on the handle reject. */
  release(): Promise<void>;
}

/**
 * Extended LiteRT-LM instance with memory controls and typed event streaming,
 * plus an augmented loadModel that accepts a download progress callback and
 * runs an automatic pre-flight memory check.
 *
 * Inference calls (`execute()`, `executeWithEvents()`, the deprecated
 * `sendMessage*()` methods and conversation handles) run one at a time, in
 * the order they were made. A call made while another is generating waits
 * its turn, and reads its parts (buffers included) only then. A waiting
 * message is cancelled like the one generating, rejecting with
 * `INFERENCE_CANCELLED`: `resetConversation()` cancels the default
 * conversation's waiting messages, and `loadModel()` (once it replaces the
 * engine), `unload()` and `close()` cancel all of them.
 */
export type LiteRTLMInstance = Omit<LiteRTLM, "loadModel"> & {
  memoryTracker?: MemoryTracker;
  /**
   * The third argument is a download progress callback, or the options of
   * `ModelRegistry.resolveModel()` (`onProgress`, `headers`, `sha256`).
   *
   * The latest `loadModel()`, `unload()` or `close()` wins: a load still
   * under way when another is called rejects with `MODEL_NOT_LOADED`.
   */
  loadModel: (
    pathOrUrl: string,
    config?: LLMConfig,
    download?: ((progress: number) => void) | ModelDownloadOptions,
  ) => Promise<void>;
  /**
   * Pre-flight memory estimate for the most recently loaded (or a given)
   * model path. Returns null if the model file cannot be found.
   */
  estimateMemory: (modelPath?: string, config?: LLMConfig) => MemoryEstimate | null;
  /**
   * Forecast context-window / KV-cache growth for the active conversation.
   * Returns null if no model is loaded.
   */
  getMemoryForecast: () => MemoryForecast | null;
  /**
   * Execute inference receiving typed streaming events (token / toolCall /
   * thinking) instead of a raw token stream. Completed tool calls arrive as
   * `toolCall` events on both platforms; `streamToolCalls: true` streams them
   * token by token (iOS). Answer them with `toolResultPart()`.
   */
  executeWithEvents: (
    parts: MultimodalPart[],
    onEvent: StreamEventCallback,
    options?: ExecuteOptions,
  ) => Promise<string>;
  /**
   * What the loaded bundle declares about itself (type, modalities, context,
   * backends, sampler defaults…), read during `loadModel()`. Null before a
   * load, or when the bundle's metadata could not be read.
   */
  getModelInfo: () => ModelInfo | null;
  /**
   * Create a logical conversation sharing the loaded engine. Multiple
   * conversations coexist without loading the model twice; switching between
   * them replays the target's transcript (re-prefill cost on the next
   * message). All conversations share one queue: one message runs at a time.
   * A manual `resetConversation()` restarts only the default conversation:
   * the others keep their turns and their waiting messages.
   */
  createConversation: (options?: ConversationOptions) => ConversationHandle;
};

/** Options for {@link createLLM}. */
export interface CreateLLMOptions {
  /** Enable automatic memory tracking (default: false) */
  enableMemoryTracking?: boolean;
  /** Maximum number of memory snapshots to retain (ring buffer; default: 256) */
  maxMemorySnapshots?: number;
  /**
   * Memory budget thresholds evaluated on every recorded snapshot.
   * `onBudgetExceeded` fires on level transitions (ok→warn, warn→critical, …).
   */
  memoryBudget?: MemoryBudget & {
    onBudgetExceeded?: (level: BudgetLevel) => void;
  };
  /**
   * Channel markers for typed event streaming (tool calls, thinking).
   * Defaults to `<tool_call>…</tool_call>` and `<thinking>…</thinking>`.
   */
  streamChannels?: StreamChannel[];
}

/**
 * `json` with every lone surrogate replaced, such as the half emoji that
 * `text.slice(0, 100)` can leave. `JSON.stringify()` keeps one as an escape,
 * which aborts the app in the engine's JSON parser on Android and makes the
 * JSON unreadable on iOS.
 */
const wellFormedJson = (json: string): string =>
  json.replace(
    /\\\\|\\ud[89ab][0-9a-f]{2}\\ud[c-f][0-9a-f]{2}|\\ud[89a-f][0-9a-f]{2}/gi,
    (match) => (match.length === 6 ? "\\ufffd" : match),
  );

/**
 * Creates a new LiteRT-LM inference engine instance with memory controls:
 * automatic pre-flight estimation in `loadModel` (rejects with `MemoryError`
 * when the model likely doesn't fit), context/KV forecasting, budget
 * monitoring, and typed event streaming.
 */
export function createLLM(options?: CreateLLMOptions): LiteRTLMInstance {
  const native = NitroModules.createHybridObject<LiteRTLM>("LiteRTLM");

  const enableTracking = options?.enableMemoryTracking ?? false;
  const tracker = enableTracking
    ? createMemoryTracker(options?.maxMemorySnapshots ?? 256)
    : undefined;
  const budget = options?.memoryBudget;
  const channels = options?.streamChannels ?? DEFAULT_CHANNELS;

  // Cached facts about the currently loaded model (for estimate/forecast)
  let loadedModelPath: string | undefined;
  let loadedModelFileSize = -1;
  let loadedConfig: LLMConfig | undefined;
  let loadedModelInfo: ModelInfo | null = null;
  let lastBudgetLevel: BudgetLevel = "ok";
  // Moved by loadModel(), unload() and close(). The latest call wins, as it
  // does in native code: a load that finds this moved rejects, before the
  // engine loads anything if it was still downloading or reading its bundle
  let lifecycle = 0;
  let closed = false;
  // Native rejects a message sent before a reset, load, unload or close that
  // hasn't finished, whether it is generating or waiting to start. Messages
  // waiting in the inference queue (below) haven't reached native yet, so the
  // queue applies the same rule with two counters: a message notes them when
  // it is sent and is cancelled, not run, if one has moved by its turn.
  /** Moved as loadModel() replaces the engine, and by unload() and close() */
  let engineEpoch = 0;
  /** Moved by resetConversation(): the default conversation starts over */
  let defaultResets = 0;

  const closedError = () =>
    new LiteRTLMError("MODEL_NOT_LOADED", "This instance is closed; create a new one with createLLM().");

  const checkBudget = (residentBytes: number, availableBytes: number) => {
    if (!budget?.onBudgetExceeded) return;
    const level = evaluateBudget(residentBytes, availableBytes, budget);
    if (level !== lastBudgetLevel && level !== "ok") {
      budget.onBudgetExceeded(level);
    }
    lastBudgetLevel = level;
  };

  const recordMemorySnapshot = () => {
    if (!tracker && !budget?.onBudgetExceeded) return;
    try {
      const usage = native.getMemoryUsage();
      tracker?.record({
        timestamp: Date.now(),
        nativeHeapBytes: usage.nativeHeapBytes,
        residentBytes: usage.residentBytes,
        availableMemoryBytes: usage.availableMemoryBytes,
      });
      checkBudget(usage.residentBytes, usage.availableMemoryBytes);
    } catch {
      // Non-critical
    }
  };

  const runEstimate = (
    modelPath?: string,
    config?: LLMConfig,
  ): MemoryEstimate | null => {
    const path = modelPath ?? loadedModelPath;
    if (!path) return null;
    const fileSize =
      path === loadedModelPath && loadedModelFileSize >= 0
        ? loadedModelFileSize
        : ModelRegistry.getFileSizeBytes(path);
    if (fileSize < 0) return null;
    const usage = native.getMemoryUsage();
    return estimateMemory({
      modelFileSizeBytes: fileSize,
      availableMemoryBytes: usage.availableMemoryBytes,
      config: config ?? sizingConfig(loadedModelInfo, loadedConfig),
    });
  };

  /**
   * Type a native rejection. Engine out-of-memory becomes a MemoryError that
   * carries the pre-flight estimate for the same model and config, so
   * `isMemoryError()` covers both "refused up front" and "ran out mid-way".
   */
  const toTypedError = (
    e: unknown,
    phase: NativePhase,
    estimateFor?: { modelPath?: string; config?: LLMConfig },
  ): LiteRTLMError => {
    const error = toLiteRTLMError(e, phase);
    if (error.code !== "OUT_OF_MEMORY") return error;
    let estimate: MemoryEstimate | null = null;
    try {
      estimate = runEstimate(estimateFor?.modelPath, estimateFor?.config);
    } catch {
      // No estimate available (no file, no memory reading) — keep the plain error.
    }
    if (!estimate) return error;
    return new MemoryError(error.message, estimate, {
      code: "OUT_OF_MEMORY",
      nativeStatus: error.nativeStatus,
      cause: error.cause,
    });
  };

  const augmentedLoadModel = async (
    pathOrUrl: string,
    config?: LLMConfig,
    download?: ((progress: number) => void) | ModelDownloadOptions,
  ) => {
    if (config?.maxTokens !== undefined) {
      warnDeprecated("LLMConfig.maxTokens", "maxContextTokens and maxOutputTokens");
    }
    if (closed) throw closedError();
    const thisLoad = ++lifecycle;
    const modelPath = await ModelRegistry.resolveModel(
      pathOrUrl,
      typeof download === "object" ? download : { onProgress: download },
    );

    // Bundle pre-flight (model info, header only): refuse the wrong model
    // type or a bundle needing a newer runtime, pick the backend the bundle
    // prefers when none was given, and size memory by the context a
    // fixed-size graph can hold. A missing file fails here; unreadable
    // metadata (older bundles) only skips this step — the engine still gets
    // the final say.
    let info: ModelInfo | null = null;
    try {
      info = await inspectModel(modelPath);
    } catch (e) {
      if (e instanceof LiteRTLMError && e.code === "MODEL_NOT_FOUND") throw e;
      console.warn(
        `[react-native-litert-lm] Could not read the metadata of ${modelPath} ` +
          `(${e instanceof Error ? e.message : String(e)}); loading without the bundle pre-flight.`,
      );
    }
    // With `multimodal` unset, native code loads the encoders the bundle
    // declares — or, for a bundle whose metadata can't be read, falls back to
    // 0.7's file-name default. Only that fallback is deprecated.
    if (config?.multimodal === undefined && !info && legacyMultimodalHint(modelPath)) {
      warnDeprecated(
        "Enabling vision/audio from the model's file name",
        "multimodal: true in the loadModel() config",
      );
    }
    let effectiveConfig = config;
    if (info) {
      const preflight = preflightLoad(info, config, { device: tryGetDeviceInfo() });
      if (preflight.changed) effectiveConfig = preflight.config;
      for (const note of preflight.notes) console.warn(`[react-native-litert-lm] ${note}`);
    }
    // Native gets the speculative-decoding mode alone, resolved here
    if (effectiveConfig?.enableSpeculativeDecoding !== undefined) {
      const { enableSpeculativeDecoding, ...rest } = effectiveConfig;
      effectiveConfig = {
        ...rest,
        speculativeDecodingMode: speculativeModeOf(rest.speculativeDecodingMode, enableSpeculativeDecoding),
      };
    }

    // Pre-flight memory check: refuse loads that would likely OOM-kill the
    // app. `forceLoad: true` opts out.
    const fileSize = ModelRegistry.getFileSizeBytes(modelPath);
    if (fileSize >= 0 && !effectiveConfig?.forceLoad) {
      const usage = native.getMemoryUsage();
      const estimate = estimateMemory({
        modelFileSizeBytes: fileSize,
        availableMemoryBytes: usage.availableMemoryBytes,
        config: sizingConfig(info, effectiveConfig),
      });
      if (estimate.verdict === "critical") {
        throw new MemoryError(
          `Refusing to load model (${Math.round(fileSize / (1024 * 1024))} MB): ` +
            estimate.recommendation +
            " Pass { forceLoad: true } to override.",
          estimate,
        );
      }
    }

    const assertLatest = () => {
      if (lifecycle !== thisLoad) {
        throw new LiteRTLMError(
          "MODEL_NOT_LOADED",
          `${modelPath} was not loaded: the instance was ${closed ? "closed" : "unloaded or given another model"} meanwhile.`,
        );
      }
    };
    assertLatest();
    // Native frees the loaded model first, so it is gone even if this load fails
    dropEngine();
    await native.loadModel(modelPath, effectiveConfig).catch((e: unknown) => {
      throw toTypedError(e, "load", { modelPath, config: sizingConfig(info, effectiveConfig) });
    });
    // Native also resolves a load it freed again because a later call won
    assertLatest();

    loadedModelPath = modelPath;
    loadedModelFileSize = fileSize;
    loadedConfig = effectiveConfig;
    loadedModelInfo = info;
    // The new engine starts with the default conversation, unless a handle's
    // message sent during the load has already switched to its own
    activeConversationId ??= null;

    if (tracker) {
      tracker.reset();
    }
    recordMemorySnapshot();
  };

  const getForecast = (): MemoryForecast | null => {
    if (loadedModelFileSize < 0) return null;
    const used = native.getContextTokenCount();
    if (used < 0) return null;
    return forecastMemory({
      contextTokensUsed: used,
      maxContextTokens: resolveMaxContextTokens(sizingConfig(loadedModelInfo, loadedConfig)),
      kvCacheBytesPerToken: estimateKvCacheBytesPerToken(loadedModelFileSize),
    });
  };

  /**
   * Single JS inference path — always calls native execute(). The token
   * stream still carries native's thought markers (NATIVE_THINKING_CHANNEL).
   */
  const runExecuteRaw = (
    parts: MultimodalPart[],
    onToken?: TokenCallback,
    options?: ExecuteOptions,
  ): Promise<string> => {
    const processedParts = parts.map((part) => ({
      ...part,
      path: part.path && toLocalPath(part.path),
      responseJson: part.responseJson && wellFormedJson(part.responseJson),
    }));

    const rethrow = (e: unknown): never => {
      throw toTypedError(e, "execute");
    };
    // Native can also throw before it hands back a promise
    const call = (callback: TokenCallback | undefined): Promise<string> => {
      try {
        return native.execute(processedParts, callback, options);
      } catch (e) {
        return Promise.reject(e);
      }
    };
    if (onToken) {
      const wrapped: TokenCallback = (token, done) => {
        onToken(token, done);
        if (done) recordMemorySnapshot();
      };
      return call(wrapped).catch(rethrow);
    }
    return call(undefined).then((result: string) => {
      recordMemorySnapshot();
      return result;
    }, rethrow);
  };

  /** execute(): the reply's tokens, without the thought text. */
  const runExecute = (
    parts: MultimodalPart[],
    onToken?: TokenCallback,
    options?: ExecuteOptions,
  ): Promise<string> => {
    if (!onToken) return runExecuteRaw(parts, undefined, options);
    const parser = createStreamEventParser([NATIVE_THINKING_CHANNEL]);
    const replyText = (events: StreamEvent[]) =>
      events.filter((event) => event.type === "token").map((event) => event.text).join("");
    return runExecuteRaw(
      parts,
      (token, done) => {
        const text = replyText(parser.push(token));
        if (done) onToken(text + replyText(parser.finish()), true);
        else if (text) onToken(text, false);
      },
      options,
    );
  };

  /** Typed-event streaming: raw token stream → token/toolCall/thinking events. */
  const runExecuteWithEvents = (
    parts: MultimodalPart[],
    onEvent: StreamEventCallback,
    options?: ExecuteOptions,
  ): Promise<string> => {
    const parser = createStreamEventParser([NATIVE_THINKING_CHANNEL, ...channels]);
    const onToken: TokenCallback = (token, done) => {
      for (const event of parser.push(token)) {
        onEvent(event);
      }
      if (done) {
        for (const event of parser.finish()) {
          onEvent(event);
        }
      }
    };
    return runExecuteRaw(parts, onToken, options);
  };

  // ── Inference queue and multi-conversation manager ─────────────────────
  // An instance runs one message at a time, in call order. The engine has a
  // single native conversation, and a message sent while another was still
  // generating ran alongside it: on Android the first call resolved with the
  // second's reply, and a message sent during another's prefill failed with
  // "Session is not prefilled yet.".
  //
  // One native context exists at a time; logical conversations are switched
  // by snapshotting the outgoing native history and replaying the incoming
  // transcript via resetConversation (re-prefill on the next message).
  // `null` identifies the default conversation (top-level execute calls).
  let conversationsInUse = false;
  let conversationSeq = 0;
  /**
   * The conversation whose transcript the native context holds; `undefined`
   * while native resets or loads a model, and after either failed. Then none
   * does: the next switch replays a saved transcript and saves nothing native
   * left.
   */
  let activeConversationId: string | null | undefined = null;
  const savedTranscripts = new Map<string | null, Message[]>();
  /** The default conversation's options, set by the last manual reset */
  let defaultConversationOptions: ConversationOptions | undefined;
  /** Settles when the last task queued so far has settled */
  let queueTail: Promise<void> = Promise.resolve();
  /** Tasks queued or running; 0 while the queue is idle */
  let queueLength = 0;

  /**
   * The speculative-decoding mode of a per-conversation request, if the
   * loaded bundle can honor it: without a drafter the engine would fail the
   * first message, so it gets the engine's default instead.
   */
  const supportedSpeculativeDecoding = (
    requested: boolean | SpeculativeDecodingMode | undefined,
  ): SpeculativeDecodingMode | undefined => {
    const mode =
      typeof requested === "string" ? requested : speculativeModeOf(undefined, requested);
    if ((mode === "on" || mode === "adaptive") && loadedModelInfo?.llm && !loadedModelInfo.llm.speculativeDecoding) {
      console.warn(
        "[react-native-litert-lm] speculativeDecoding: this bundle has no multi-token-prediction drafter — ignoring it.",
      );
      return undefined;
    }
    return mode;
  };

  /**
   * Give conversation `id` the native context: save the outgoing
   * conversation's transcript, then replay `id`'s with its options (the
   * default conversation's come from the last manual reset). If native
   * fails, the error is typed and no conversation holds the context.
   */
  const switchTo = (id: string | null, options?: ConversationOptions) => {
    if (activeConversationId === id) return;
    if (activeConversationId !== undefined) {
      savedTranscripts.set(activeConversationId, native.getHistory());
    }
    const transcript = savedTranscripts.get(id) ?? [];
    const switchOptions = id === null ? defaultConversationOptions : options;
    // Android replaces its transcript before it can fail, so until native
    // returns, what it holds is no conversation's transcript
    activeConversationId = undefined;
    try {
      native.resetConversation(
        transcript.length > 0 ? JSON.stringify(transcript) : undefined,
        switchOptions?.systemPrompt,
        undefined,
        supportedSpeculativeDecoding(switchOptions?.speculativeDecoding),
      );
    } catch (e) {
      throw toLiteRTLMError(e, "load");
    }
    activeConversationId = id;
  };

  /** Conversation `id`'s transcript: native's while it holds the context, else the saved one. */
  const historyOf = (id: string | null): Message[] =>
    activeConversationId === id ? native.getHistory() : (savedTranscripts.get(id) ?? []);

  /**
   * `turns` up to the model's last reply: without the user or tool turns of
   * a message that got no answer. Android writes those when a message
   * starts and keeps them when it is cancelled; iOS writes a message's
   * turns only once it completes.
   */
  const answeredTurns = (turns: Message[]): Message[] => {
    let end = turns.length;
    while (end > 0 && (turns[end - 1].role === "user" || turns[end - 1].role === "tool")) end--;
    return end === turns.length ? turns : turns.slice(0, end);
  };

  /**
   * After a message the engine failed, its native conversation is dead:
   * through LiteRT-LM 0.20.1 every later message on it failed at once ("Task
   * failed with state: 7"), until a reset. Keep the conversation's answered
   * turns instead, so its next message replays them into a fresh native
   * conversation (one re-prefill). Three failures leave the native
   * conversation as it was, and need none of this:
   * - a cancelled message: whatever cancelled it already replaced the
   *   native conversation;
   * - a message native code rejected before the engine saw it (a missing
   *   file, say): a replay would cost a re-prefill and turn the images and
   *   audio of earlier turns into text placeholders;
   * - a message sent into a window that is already full: the engine fails
   *   it alone, and a replay would fill the window again only to fail too.
   */
  const retireFailedConversation = (e: unknown) => {
    const code = e instanceof LiteRTLMError ? e.code : undefined;
    if (code === "INFERENCE_CANCELLED" || code === "MODEL_NOT_LOADED") return;
    if (isWrapperRejection(e) || isContextWindowFull(e)) return;
    if (activeConversationId === undefined) return;
    savedTranscripts.set(activeConversationId, answeredTurns(native.getHistory()));
    activeConversationId = undefined;
  };

  /**
   * Run `fn` once every task queued before it has settled. On an idle queue
   * it starts at once, in the caller's tick, as calls did before the queue
   * existed: native execute() reads the message, buffers included, before it
   * returns. A task that has to wait reads its arguments when its turn comes.
   */
  const enqueue = <T>(fn: () => Promise<T>): Promise<T> => {
    const previous = queueTail;
    const idle = queueLength === 0;
    let release!: () => void;
    queueTail = new Promise<void>((resolve) => {
      release = resolve;
    });
    queueLength++;
    let task: Promise<T>;
    if (idle) {
      try {
        task = Promise.resolve(fn());
      } catch (e) {
        task = Promise.reject(e);
      }
    } else {
      task = previous.then(fn);
    }
    const settled = () => {
      queueLength--;
      release();
    };
    task.then(settled, settled);
    return task;
  };

  /**
   * Queue an inference call in conversation `id` (null: the default one).
   * When its turn comes, it rejects with INFERENCE_CANCELLED, without
   * reaching native, if the engine was replaced since it was sent or, in
   * the default conversation, the conversation was reset. Then `check`
   * runs, and once conversations are in use — or after a failed message left
   * no conversation holding the context — the native context switches to
   * `id`. On a closed instance the call rejects at once.
   */
  const withConversation = <T>(
    id: string | null,
    options: ConversationOptions | undefined,
    fn: () => Promise<T>,
    check?: () => void,
  ): Promise<T> => {
    if (closed) return Promise.reject(closedError());
    const sentEngine = engineEpoch;
    const sentResets = defaultResets;
    return enqueue(() => {
      if (sentEngine !== engineEpoch || (id === null && sentResets !== defaultResets)) {
        throw new LiteRTLMError(
          "INFERENCE_CANCELLED",
          "The conversation was reset or the model unloaded before this message ran.",
        );
      }
      check?.();
      if (conversationsInUse || activeConversationId === undefined) switchTo(id, options);
      const ranOn = engineEpoch;
      const failed = (e: unknown): never => {
        if (engineEpoch === ranOn) retireFailedConversation(e);
        throw e;
      };
      let running: Promise<T>;
      try {
        running = fn();
      } catch (e) {
        return failed(e);
      }
      return running.catch(failed);
    });
  };

  const createConversation = (
    options?: ConversationOptions,
  ): ConversationHandle => {
    conversationsInUse = true;
    const id = `conversation_${++conversationSeq}`;
    let released = false;

    const guard = () => {
      if (released) {
        throw new Error(`LiteRTLM: conversation '${id}' has been released.`);
      }
    };

    return {
      id,
      // `guard` runs before the switch: a released handle never takes the
      // native context
      execute: (parts, onToken, options_) =>
        withConversation(id, options, () => runExecute(parts, onToken, options_), guard),
      executeWithEvents: (parts, onEvent, options_) =>
        withConversation(id, options, () => runExecuteWithEvents(parts, onEvent, options_), guard),
      getHistory: () => {
        guard();
        return historyOf(id);
      },
      release: () =>
        enqueue(async () => {
          if (released) return;
          released = true;
          try {
            // If this conversation holds the native context, hand it back to
            // the default conversation (replaying its transcript, if any)
            if (activeConversationId === id) switchTo(null);
          } catch {
            // Native couldn't (no model loaded, or an unload under way): no
            // conversation holds the context now, and the next message
            // replays its own. The handle is released all the same.
          } finally {
            savedTranscripts.delete(id);
          }
        }),
    };
  };

  /**
   * The engine is being replaced or freed. Its messages are cancelled: native
   * cancels the one generating, and the moved epoch those waiting behind it.
   * Its model's facts and conversations go with it.
   */
  const dropEngine = () => {
    engineEpoch++;
    loadedModelPath = undefined;
    loadedModelFileSize = -1;
    loadedConfig = undefined;
    loadedModelInfo = null;
    savedTranscripts.clear();
    activeConversationId = undefined;
    defaultConversationOptions = undefined;
  };

  // unload(), close() and resetConversation() go straight to native, never
  // through the queue: they must reach the message that is generating.
  const unloadWrapped = async (): Promise<void> => {
    lifecycle++;
    dropEngine();
    await native.unload();
    recordMemorySnapshot();
  };

  const closeWrapped = (): void => {
    lifecycle++;
    dropEngine();
    closed = true;
    native.close();
  };

  return new Proxy(native, {
    get(target, prop, receiver) {
      if (typeof prop !== "string") {
        return Reflect.get(target, prop, receiver);
      }

      if (prop === "memoryTracker") {
        return tracker;
      }
      if (prop === "loadModel") {
        return augmentedLoadModel;
      }
      if (prop === "estimateMemory") {
        return runEstimate;
      }
      if (prop === "getMemoryForecast") {
        return getForecast;
      }
      if (prop === "getModelInfo") {
        return () => loadedModelInfo;
      }
      if (prop === "executeWithEvents") {
        return (
          parts: MultimodalPart[],
          onEvent: StreamEventCallback,
          options?: ExecuteOptions,
        ) =>
          withConversation(null, undefined, () =>
            runExecuteWithEvents(parts, onEvent, options),
          );
      }
      if (prop === "unload") {
        return unloadWrapped;
      }
      if (prop === "close") {
        return closeWrapped;
      }
      if (prop === "createConversation") {
        return createConversation;
      }
      if (prop === "getHistory") {
        return () => historyOf(null);
      }
      if (prop === "execute") {
        return (
          parts: MultimodalPart[],
          onToken?: TokenCallback,
          options?: ExecuteOptions,
        ) =>
          withConversation(null, undefined, () =>
            runExecute(parts, onToken, options),
          );
      }
      if (prop === "resetConversation") {
        return (
          historyJson?: string,
          systemPrompt?: string,
          speculativeDecoding?: boolean,
          speculativeDecodingMode?: SpeculativeDecodingMode,
        ) => {
          // A manual reset starts the default conversation over and gives it
          // the live context. Native cancels the message generating; the
          // default conversation's messages waiting behind it are cancelled
          // too. Other conversations' waiting messages still run.
          defaultResets++;
          // A conversation handle holding the context keeps its turns for its
          // next message, without the unanswered one this reset cancels
          if (activeConversationId !== null && activeConversationId !== undefined) {
            savedTranscripts.set(activeConversationId, answeredTurns(native.getHistory()));
          }
          // Switching back to the default conversation replays it with this
          // reset's options. If native fails, no conversation holds the
          // context, and the default conversation starts over empty.
          const supported = supportedSpeculativeDecoding(speculativeDecodingMode ?? speculativeDecoding);
          savedTranscripts.delete(null);
          defaultConversationOptions = { systemPrompt, speculativeDecoding: supported };
          activeConversationId = undefined;
          let result: void;
          try {
            result = target.resetConversation(
              historyJson && wellFormedJson(historyJson),
              systemPrompt,
              undefined,
              supported,
            );
          } catch (e) {
            throw toLiteRTLMError(e, "load");
          }
          activeConversationId = null;
          recordMemorySnapshot();
          return result;
        };
      }

      if (isLegacyInferenceMethod(prop)) {
        return (...args: unknown[]) => {
          warnDeprecated(`llm.${prop}()`, "llm.execute()");
          const route = routeLegacyInference(prop, args)!;
          const promise = withConversation(null, undefined, () =>
            runExecute(route.parts, route.onToken),
          );
          return prop.endsWith("Async") ? promise.then(() => {}) : promise;
        };
      }

      const original = target[prop as keyof LiteRTLM];
      if (typeof original === "function") {
        return original.bind(target);
      }
      return original;
    },
  }) as unknown as LiteRTLMInstance;
}
