/**
 * Native failures → typed LiteRTLMError: the tag protocol shared by Swift and
 * Kotlin, the per-phase status mapping, and the createLLM / ModelRegistry
 * wiring that applies it to every native rejection.
 */
import {
  parseNativeStatus,
  errorCodeForStatus,
  toLiteRTLMError,
  CANONICAL_STATUS_NAMES,
} from "../core/nativeError";
import { LiteRTLMError, MemoryError, isMemoryError, type LiteRTLMErrorCode } from "../core/errors";
import { createLLM } from "../modelFactory";
import { ModelRegistry } from "../modelRegistry";
import { mockLiteRTLM, mockModelStore } from "../__mocks__/react-native-nitro-modules";

jest.mock("react-native-nitro-modules");

const GIB = 1024 * 1024 * 1024;

describe("parseNativeStatus", () => {
  it("reads an iOS-style tag (Swift description, no prefix)", () => {
    const parsed = parseNativeStatus(
      "[LiteRTLM:load:INVALID_ARGUMENT] Failed to create the engine (cpu): unsupported activation type",
    );
    expect(parsed).toEqual({
      status: {
        code: 3,
        name: "INVALID_ARGUMENT",
        phase: "load",
        message: "Failed to create the engine (cpu): unsupported activation type",
      },
      code: undefined,
    });
  });

  it("reads an Android-style tag behind the Java exception class", () => {
    const parsed = parseNativeStatus(
      "com.margelo.nitro.dev.litert.litertlm.LiteRTLMNativeException: [LiteRTLM:execute:RESOURCE_EXHAUSTED] KV cache full",
    );
    expect(parsed?.status).toMatchObject({ code: 8, name: "RESOURCE_EXHAUSTED", phase: "execute" });
    expect(parsed?.status.message).toBe("KV cache full");
  });

  it("carries an explicit error code for wrapper-detected failures", () => {
    const parsed = parseNativeStatus(
      "[LiteRTLM:execute:FAILED_PRECONDITION:MODEL_NOT_LOADED] No model loaded. Call loadModel() first.",
    );
    expect(parsed?.code).toBe("MODEL_NOT_LOADED");
  });

  // A code added to LiteRTLMErrorCode has to be added here to compile
  const CODES: Record<LiteRTLMErrorCode, true> = {
    MEMORY_ESTIMATE_EXCEEDED: true,
    OUT_OF_MEMORY: true,
    CONTEXT_FULL: true,
    MODEL_NOT_FOUND: true,
    INVALID_MODEL: true,
    MODEL_NOT_LOADED: true,
    MODEL_TYPE_MISMATCH: true,
    RUNTIME_TOO_OLD: true,
    ENGINE_INIT_FAILED: true,
    INVALID_CONFIG: true,
    INVALID_INPUT: true,
    INFERENCE_FAILED: true,
    INFERENCE_CANCELLED: true,
    EMBEDDING_FAILED: true,
    UNSUPPORTED: true,
    DOWNLOAD_FAILED: true,
  };
  it.each(Object.keys(CODES))("lets native name %s", (code) => {
    expect(parseNativeStatus(`[LiteRTLM:load:INTERNAL:${code}] x`)?.code).toBe(code);
  });

  it("ignores an unknown explicit code and an unknown status name", () => {
    const parsed = parseNativeStatus("[LiteRTLM:load:WEIRD_STATUS:NOT_A_CODE] boom");
    expect(parsed?.code).toBeUndefined();
    expect(parsed?.status).toMatchObject({ code: 2, name: "UNKNOWN" });
  });

  it("returns null without a tag", () => {
    expect(parseNativeStatus("plain JS failure")).toBeNull();
  });

  it("indexes status names by their google.rpc.Code value", () => {
    expect(CANONICAL_STATUS_NAMES[0]).toBe("OK");
    expect(CANONICAL_STATUS_NAMES[8]).toBe("RESOURCE_EXHAUSTED");
    expect(CANONICAL_STATUS_NAMES[16]).toBe("UNAUTHENTICATED");
  });
});

describe("errorCodeForStatus", () => {
  it.each([
    ["RESOURCE_EXHAUSTED", "load", "OUT_OF_MEMORY"],
    ["RESOURCE_EXHAUSTED", "execute", "OUT_OF_MEMORY"],
    ["CANCELLED", "execute", "INFERENCE_CANCELLED"],
    ["UNIMPLEMENTED", "load", "UNSUPPORTED"],
    ["NOT_FOUND", "load", "ENGINE_INIT_FAILED"],
    ["NOT_FOUND", "inspect", "INVALID_MODEL"],
    ["NOT_FOUND", "execute", "INVALID_INPUT"],
    ["INVALID_ARGUMENT", "load", "INVALID_CONFIG"],
    ["OUT_OF_RANGE", "execute", "INVALID_INPUT"],
    ["FAILED_PRECONDITION", "embed", "INVALID_INPUT"],
    ["INVALID_ARGUMENT", "inspect", "INVALID_MODEL"],
    ["INTERNAL", "load", "ENGINE_INIT_FAILED"],
    ["UNKNOWN", "execute", "INFERENCE_FAILED"],
    ["DATA_LOSS", "inspect", "INVALID_MODEL"],
    ["INTERNAL", "embed", "EMBEDDING_FAILED"],
  ] as const)("%s during %s → %s", (status, phase, code) => {
    expect(errorCodeForStatus(status, phase)).toBe(code);
  });

  it("tells a full context window (LiteRT-LM 0.19+) apart from running out of memory", () => {
    const full = "Max number of tokens reached, the context window is full.";
    const noRoom = "Not enough space left in the context window for the input";
    expect(errorCodeForStatus("RESOURCE_EXHAUSTED", "execute", full)).toBe("CONTEXT_FULL");
    expect(errorCodeForStatus("RESOURCE_EXHAUSTED", "execute", noRoom)).toBe("CONTEXT_FULL");
    expect(errorCodeForStatus("RESOURCE_EXHAUSTED", "execute", "KV cache allocation failed")).toBe("OUT_OF_MEMORY");
    // Only a message is ever "full"; a load that runs out stays OUT_OF_MEMORY
    expect(errorCodeForStatus("RESOURCE_EXHAUSTED", "load", full)).toBe("OUT_OF_MEMORY");
  });

  it.each([
    "Input token ids are too long. Exceeding the maximum number of tokens allowed: 3000 >= 2048",
    "Chosen prefill work group size exceeds available state entries (12).",
    "Prefill input length exceeds available state entries (remaining capacity: 12).",
    "Prefill length (3000) plus current step (0) exceeds max sequence length (2048).",
    "Padded prefill length (128) plus current step (1984) exceeds NPU context size (2048).",
    "Required tokens (3000) exceeds maximum supported NPU context size (2048).",
    "Required tokens (3000) exceeds max_num_tokens (2048).",
    "Any other text. [type.googleapis.com/odml.litert_lm.ContextLimitReached='']",
  ])("a message with no room in the context (LiteRT-LM 0.21.0) is CONTEXT_FULL: %s", (text) => {
    const e = toLiteRTLMError(new Error(`[LiteRTLM:execute:RESOURCE_EXHAUSTED] ${text}`), "execute");
    expect(e.code).toBe("CONTEXT_FULL");
    expect(isMemoryError(e)).toBe(false);
  });

  it("a full context window is CONTEXT_FULL end to end, and not a memory error", () => {
    const e = toLiteRTLMError(
      new Error(
        "[LiteRTLM:execute:RESOURCE_EXHAUSTED] Max number of tokens reached, the context window is full.",
      ),
      "execute",
    );
    expect(e.code).toBe("CONTEXT_FULL");
    expect(e.nativeStatus?.name).toBe("RESOURCE_EXHAUSTED");
    expect(isMemoryError(e)).toBe(false);
  });
});

describe("toLiteRTLMError", () => {
  // Android: fbjni 0.7 puts the whole printStackTrace() in the message
  const STACK =
    "\n\tat com.margelo.nitro.dev.litert.litertlm.HybridLiteRTLM.load(HybridLiteRTLM.kt:431)" +
    "\n\tat java.lang.Thread.run(Thread.java:1012)" +
    "\nCaused by: java.lang.IllegalStateException: inner\n\t... 3 more";

  it.each([
    ["tagged", "com.margelo.LiteRTLMNativeException: [LiteRTLM:load:INTERNAL] No engine:\nline two", "No engine:\nline two"],
    ["untagged", "java.lang.RuntimeException: something odd", "something odd"],
  ])("leaves the Java stack trace out of a %s message", (_name, thrown, message) => {
    const raw = new Error(thrown + STACK);
    const e = toLiteRTLMError(raw, "load");
    expect(e.message).toBe(message);
    expect(e.nativeStatus?.message ?? message).toBe(message);
    expect(e.cause).toBe(raw);
  });

  it("builds a typed error with the native status and a clean message", () => {
    const raw = new Error("[LiteRTLM:load:UNIMPLEMENTED] NPU dispatch library not found");
    const e = toLiteRTLMError(raw, "load");
    expect(e).toBeInstanceOf(LiteRTLMError);
    expect(e.code).toBe("UNSUPPORTED");
    expect(e.message).toBe("NPU dispatch library not found");
    expect(e.nativeStatus?.name).toBe("UNIMPLEMENTED");
    expect(e.cause).toBe(raw);
  });

  it("prefers the explicit code over the status mapping", () => {
    const e = toLiteRTLMError(
      new Error("[LiteRTLM:execute:FAILED_PRECONDITION:INVALID_CONFIG] needs enableStructuredOutput"),
      "execute",
    );
    expect(e.code).toBe("INVALID_CONFIG");
  });

  it("goes by the phase in the tag: a reset that failed on iOS is reported by the next message", () => {
    const err = toLiteRTLMError(new Error("[LiteRTLM:load:INVALID_ARGUMENT] Bad system prompt"), "execute");
    expect(err.code).toBe("INVALID_CONFIG");
  });

  it("passes typed errors through unchanged", () => {
    const typed = new LiteRTLMError("MODEL_NOT_FOUND", "nope");
    expect(toLiteRTLMError(typed, "load")).toBe(typed);
  });

  it("gives untagged errors the phase default and strips the Java class prefix", () => {
    const e = toLiteRTLMError(new Error("java.lang.RuntimeException: something odd"), "execute");
    expect(e.code).toBe("INFERENCE_FAILED");
    expect(e.message).toBe("something odd");
    expect(e.nativeStatus).toBeUndefined();
  });

  it("unwraps an NSError description", () => {
    const e = toLiteRTLMError(
      new Error('Error Domain=LiteRTLM.ModelStore Code=503 "HTTP 503" UserInfo={NSLocalizedDescription=HTTP 503}'),
      "load",
    );
    expect(e.message).toBe("HTTP 503");
  });

  it("accepts non-Error rejections", () => {
    expect(toLiteRTLMError("string failure", "embed").code).toBe("EMBEDDING_FAILED");
  });
});

describe("createLLM types native rejections", () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockModelStore.getFileSizeBytes.mockReturnValue(-1);
  });

  it("loadModel rejects with the mapped code", async () => {
    mockLiteRTLM.loadModel.mockRejectedValueOnce(
      new Error("[LiteRTLM:load:NOT_FOUND:MODEL_NOT_FOUND] Model file not found: /x.litertlm"),
    );
    const llm = createLLM();
    const err = await llm.loadModel("/x.litertlm").catch((e) => e);
    expect(err).toBeInstanceOf(LiteRTLMError);
    expect(err.code).toBe("MODEL_NOT_FOUND");
    expect(err.message).toBe("Model file not found: /x.litertlm");
  });

  it("an engine OOM during load is a MemoryError carrying the estimate", async () => {
    mockModelStore.getFileSizeBytes.mockReturnValue(1 * GIB);
    mockLiteRTLM.loadModel.mockRejectedValueOnce(
      new Error("[LiteRTLM:load:RESOURCE_EXHAUSTED] Failed to allocate tensor arena"),
    );
    const llm = createLLM();
    // forceLoad skips the pre-flight refusal so the engine itself fails
    const err = await llm.loadModel("/m.litertlm", { forceLoad: true }).catch((e) => e);
    expect(err).toBeInstanceOf(MemoryError);
    expect(isMemoryError(err)).toBe(true);
    expect(err.code).toBe("OUT_OF_MEMORY");
    expect(err.estimate.maxContextTokens).toBe(4096);
    expect(err.nativeStatus.name).toBe("RESOURCE_EXHAUSTED");
  });

  it("an OOM without an estimate stays a plain OUT_OF_MEMORY error", async () => {
    mockLiteRTLM.loadModel.mockRejectedValueOnce(
      new Error("[LiteRTLM:load:RESOURCE_EXHAUSTED] Failed to allocate"),
    );
    const llm = createLLM();
    const err = await llm.loadModel("/m.litertlm").catch((e) => e);
    expect(err.code).toBe("OUT_OF_MEMORY");
    expect(err).not.toBeInstanceOf(MemoryError);
    expect(isMemoryError(err)).toBe(false);
  });

  it("execute rejects with a typed error (blocking and streaming)", async () => {
    const llm = createLLM();
    mockLiteRTLM.execute.mockRejectedValueOnce(
      new Error("[LiteRTLM:execute:INVALID_ARGUMENT] Invalid JSON schema"),
    );
    const blocking = await llm.execute([{ type: "text", text: "hi" }]).catch((e) => e);
    expect(blocking.code).toBe("INVALID_INPUT");

    mockLiteRTLM.execute.mockRejectedValueOnce(new Error("[LiteRTLM:execute:CANCELLED] cancelled"));
    const streaming = await llm
      .execute([{ type: "text", text: "hi" }], () => {})
      .catch((e) => e);
    expect(streaming.code).toBe("INFERENCE_CANCELLED");
  });

  it("legacy methods routed through execute are typed too", async () => {
    const llm = createLLM();
    mockLiteRTLM.execute.mockRejectedValueOnce(
      new Error("[LiteRTLM:execute:FAILED_PRECONDITION:MODEL_NOT_LOADED] No model loaded."),
    );
    const err = await llm.sendMessage("hi").catch((e: unknown) => e);
    expect((err as LiteRTLMError).code).toBe("MODEL_NOT_LOADED");
  });
});

describe("ModelRegistry download errors", () => {
  beforeEach(() => jest.clearAllMocks());

  it("a failed download is DOWNLOAD_FAILED with the cause kept", async () => {
    const cause = new Error("HTTP 503");
    mockModelStore.downloadFile.mockRejectedValueOnce(cause);
    const err = await ModelRegistry.resolveModel("https://example.com/m.litertlm").catch((e) => e);
    expect(err).toBeInstanceOf(LiteRTLMError);
    expect(err.code).toBe("DOWNLOAD_FAILED");
    expect(err.message).toContain("HTTP 503");
    expect(err.cause).toBe(cause);
  });

  it("an insecure URL is INVALID_INPUT", async () => {
    const err = await ModelRegistry.resolveModel("http://example.com/m.litertlm").catch((e) => e);
    expect(err.code).toBe("INVALID_INPUT");
  });
});
