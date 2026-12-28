/**
 * Integration tests for the memory-control layer in createLLM:
 * pre-flight rejection, forceLoad override, forecasting, budget callbacks,
 * typed event streaming, and unload.
 */
import { createLLM } from "../modelFactory";
import { MemoryError, isMemoryError } from "../core/errors";
import {
  mockLiteRTLM,
  mockModelStore,
} from "../__mocks__/react-native-nitro-modules";

jest.mock("react-native-nitro-modules");

const GIB = 1024 * 1024 * 1024;

describe("loadModel pre-flight memory check", () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it("rejects with a typed MemoryError when the model cannot fit", async () => {
    // 8 GiB model vs the mock's 4 MB of available memory
    mockModelStore.getFileSizeBytes.mockReturnValue(8 * GIB);

    const llm = createLLM();
    let caught: unknown;
    try {
      await llm.loadModel("/local/huge-model.litertlm");
    } catch (e) {
      caught = e;
    }

    expect(caught).toBeInstanceOf(MemoryError);
    expect(isMemoryError(caught)).toBe(true);
    const err = caught as MemoryError;
    expect(err.code).toBe("MEMORY_ESTIMATE_EXCEEDED");
    expect(err.estimate.verdict).toBe("critical");
    expect(err.message).toContain("forceLoad");
    // The engine was never touched — the app stays alive and usable
    expect(mockLiteRTLM.loadModel).not.toHaveBeenCalled();
  });

  it("loads anyway with forceLoad: true", async () => {
    mockModelStore.getFileSizeBytes.mockReturnValue(8 * GIB);

    const llm = createLLM();
    await llm.loadModel("/local/huge-model.litertlm", { forceLoad: true });

    expect(mockLiteRTLM.loadModel).toHaveBeenCalledWith(
      "/local/huge-model.litertlm",
      { forceLoad: true },
    );
  });

  it("skips the pre-flight when the file size is unknown", async () => {
    mockModelStore.getFileSizeBytes.mockReturnValue(-1);

    const llm = createLLM();
    await expect(llm.loadModel("/local/model.litertlm")).resolves.not.toThrow();
  });
});

describe("the memory pre-flight, by what is free", () => {
  // A 1 GiB file needs 1.34 GiB on the CPU at the default 4,096 tokens
  let free: number;
  let now = Date.now();
  const usage = mockLiteRTLM.getMemoryUsage.getMockImplementation();
  const load = mockLiteRTLM.loadModel.getMockImplementation();
  beforeEach(() => {
    jest.clearAllMocks();
    // No engine that an earlier test freed is recent
    jest.useFakeTimers({ now: (now += 60_000) });
    mockModelStore.getFileSizeBytes.mockReturnValue(GIB);
    mockLiteRTLM.getMemoryUsage.mockImplementation(() => ({
      nativeHeapBytes: 0,
      residentBytes: 0,
      availableMemoryBytes: free,
      isLowMemory: false,
    }));
  });
  afterEach(() => {
    jest.useRealTimers();
    mockLiteRTLM.getMemoryUsage.mockImplementation(usage);
    mockLiteRTLM.loadModel.mockImplementation(load);
    mockLiteRTLM.isReady.mockReturnValue(false);
  });
  /** The engine loads, and takes `bytes` of what is free. */
  const engineTakes = (bytes: number) =>
    mockLiteRTLM.loadModel.mockImplementationOnce(async () => {
      free -= bytes;
      mockLiteRTLM.isReady.mockReturnValue(true);
    });
  const refused = { code: "MEMORY_ESTIMATE_EXCEEDED" };

  it.each([
    ["safe", 4, true],
    ["tight", 1.5, true],
    ["critical", 1.2, false],
  ])("verdict %s: %d GiB free, loads: %s", async (verdict, gib, loads) => {
    free = gib * GIB;
    const llm = createLLM();
    expect(llm.estimateMemory("/m.litertlm")?.verdict).toBe(verdict);
    if (loads) await llm.loadModel("/m.litertlm");
    else await expect(llm.loadModel("/m.litertlm")).rejects.toMatchObject(refused);
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(loads ? 1 : 0);
  });

  it.each(["unload", "close"] as const)("waits for the memory of an engine %s() just freed", async (how) => {
    free = GIB;
    void createLLM()[how]();
    const next = createLLM().loadModel("/m.litertlm");
    await jest.advanceTimersByTimeAsync(900);
    expect(mockLiteRTLM.loadModel).not.toHaveBeenCalled();
    free = 2 * GIB;
    await jest.advanceTimersByTimeAsync(100);
    await next;
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(1);
  });

  it.each(["unload", "close"] as const)("waits for an engine that %s() hasn't freed yet", async (how) => {
    free = GIB;
    // Native frees it once the message it is running has been cancelled
    mockLiteRTLM.unload.mockImplementationOnce(async () => {
      await new Promise((resolve) => setTimeout(resolve, 5_000));
      free = 2 * GIB;
    });
    void createLLM()[how]();
    const next = createLLM().loadModel("/m.litertlm");
    next.catch(() => {});
    await jest.advanceTimersByTimeAsync(5_000);
    await expect(next).resolves.toBeUndefined();
  });

  it("gives up on it 2 s after the engine is free, however long unload() took", async () => {
    free = GIB;
    const llm = createLLM();
    mockLiteRTLM.unload.mockImplementationOnce(() => new Promise((resolve) => setTimeout(resolve, 5_000)));
    const unloaded = llm.unload();
    await jest.advanceTimersByTimeAsync(5_000);
    await unloaded;
    const settled = jest.fn();
    void llm.loadModel("/m.litertlm").catch(settled);
    await jest.advanceTimersByTimeAsync(1900);
    expect(settled).not.toHaveBeenCalled();
    await jest.advanceTimersByTimeAsync(200);
    expect(settled).toHaveBeenCalledWith(expect.objectContaining(refused));
  });

  it("retries a load the engine failed once its memory is back", async () => {
    free = 2 * GIB;
    mockLiteRTLM.loadModel.mockImplementationOnce(async () => {
      await new Promise((resolve) => setTimeout(resolve, 10_000));
      free = GIB;
      throw new Error("[LiteRTLM:load:RESOURCE_EXHAUSTED] Failed to allocate");
    });
    const llm = createLLM();
    const failed = llm.loadModel("/m.litertlm").catch((e) => e);
    await jest.advanceTimersByTimeAsync(10_000);
    expect(await failed).toMatchObject({ code: "OUT_OF_MEMORY" });
    const retry = llm.loadModel("/m.litertlm", { maxContextTokens: 1024 });
    await jest.advanceTimersByTimeAsync(500);
    free = 2 * GIB;
    await jest.advanceTimersByTimeAsync(100);
    await expect(retry).resolves.toBeUndefined();
  });

  it("waits for another instance's load before it reads what is free", async () => {
    free = 2 * GIB;
    let finish!: () => void;
    mockLiteRTLM.loadModel.mockImplementationOnce(
      () => new Promise<void>((resolve) => { finish = resolve; }),
    );
    const first = createLLM().loadModel("/m.litertlm");
    await jest.advanceTimersByTimeAsync(0);
    const second = createLLM().loadModel("/m.litertlm");
    const settled = second.catch((e) => e);
    await jest.advanceTimersByTimeAsync(5_000);
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(1);
    free = 0.9 * GIB;
    mockLiteRTLM.isReady.mockReturnValue(true);
    finish();
    await first;
    mockLiteRTLM.isReady.mockReturnValue(false); // the second instance has no engine
    expect(await settled).toMatchObject(refused);
  });

  it("reloads the loaded model whatever is free now", async () => {
    free = 2 * GIB;
    engineTakes(1.1 * GIB);
    const llm = createLLM();
    await llm.loadModel("/m.litertlm");
    free = 0.1 * GIB; // an encoder, another engine or another app took the rest
    await llm.loadModel("/m.litertlm", { temperature: 0.1 });
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(2);
  });

  it("counts the loaded engine's memory for a bigger model, and keeps it when that isn't enough", async () => {
    free = 2 * GIB;
    engineTakes(1.1 * GIB);
    const llm = createLLM();
    await llm.loadModel("/m.litertlm");
    expect(llm.estimateMemory()?.availableBytes).toBe(2 * GIB);

    await llm.loadModel("/m.litertlm", { maxContextTokens: 8192 }); // 1.39 GiB
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(2);

    await jest.advanceTimersByTimeAsync(10_000);
    mockModelStore.getFileSizeBytes.mockReturnValue(3 * GIB);
    await expect(llm.loadModel("/big.litertlm")).rejects.toMatchObject(refused);
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(2);
    expect(llm.getMemoryForecast()).not.toBeNull(); // still loaded
  });
});

describe("estimateMemory / getMemoryForecast on the instance", () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockModelStore.getFileSizeBytes.mockReturnValue(-1);
  });

  it("returns null before any model is loaded", () => {
    const llm = createLLM();
    expect(llm.estimateMemory()).toBeNull();
    expect(llm.getMemoryForecast()).toBeNull();
  });

  it("returns an estimate for an explicit path", () => {
    const llm = createLLM();
    mockModelStore.getFileSizeBytes.mockReturnValue(1 * GIB);
    const estimate = llm.estimateMemory("/local/model.litertlm");
    expect(estimate).not.toBeNull();
    expect(estimate!.modelBytes).toBe(1 * GIB * 1.1);
    // The mock reports only 4 MB available — a 1 GiB model is critical
    expect(estimate!.verdict).toBe("critical");
  });

  it("forecasts context usage from the engine token count after load", async () => {
    const llm = createLLM();
    mockModelStore.getFileSizeBytes.mockReturnValue(1 * GIB);
    await llm.loadModel("/local/model.litertlm", {
      forceLoad: true,
      maxContextTokens: 512,
    });

    // Mock engine reports 128 tokens in the KV cache
    const forecast = llm.getMemoryForecast();
    expect(forecast).not.toBeNull();
    expect(forecast!.contextTokensUsed).toBe(128);
    expect(forecast!.maxContextTokens).toBe(512);
    expect(forecast!.contextUsedFraction).toBe(0.25);
    expect(forecast!.nearingLimit).toBe(false);

    // -1: the engine can't tell right now
    mockLiteRTLM.getContextTokenCount.mockReturnValueOnce(-1);
    expect(llm.getMemoryForecast()).toBeNull();
  });
});

describe("memory budget monitoring", () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockModelStore.getFileSizeBytes.mockReturnValue(-1);
  });

  it("fires onBudgetExceeded on level transitions after inference", async () => {
    // Mock usage: resident 3.9 GB of 4 GB total → critical
    mockLiteRTLM.getMemoryUsage.mockReturnValue({
      nativeHeapBytes: 0,
      residentBytes: 3.9 * GIB,
      availableMemoryBytes: 0.1 * GIB,
      isLowMemory: true,
    });

    const onBudgetExceeded = jest.fn();
    const llm = createLLM({ memoryBudget: { onBudgetExceeded } });
    await llm.loadModel("/local/model.litertlm");
    expect(onBudgetExceeded).toHaveBeenCalledWith("critical");

    // Stays at critical — no duplicate callback for the same level
    onBudgetExceeded.mockClear();
    await llm.execute([{ type: "text", text: "hi" }]);
    expect(onBudgetExceeded).not.toHaveBeenCalled();
  });
});

describe("executeWithEvents", () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockModelStore.getFileSizeBytes.mockReturnValue(-1);
  });

  it("delivers typed events from a stream containing tool-call markers", async () => {
    mockLiteRTLM.execute.mockImplementationOnce(
      (_parts: unknown, onToken?: (t: string, d: boolean) => void) => {
        onToken?.("Let me check: <tool_", false);
        onToken?.('call>{"name":"getWeather"}</tool_call>', false);
        onToken?.(" Done.", true);
        return Promise.resolve("full response");
      },
    );

    const llm = createLLM();
    const events: { type: string; text: string; done: boolean }[] = [];
    await llm.executeWithEvents([{ type: "text", text: "weather?" }], (e) =>
      events.push(e),
    );

    const tokens = events.filter((e) => e.type === "token").map((e) => e.text).join("");
    const toolCalls = events.filter((e) => e.type === "toolCall").map((e) => e.text).join("");
    expect(tokens).toBe("Let me check:  Done.");
    expect(toolCalls).toBe('{"name":"getWeather"}');
    expect(events[events.length - 1]!.done).toBe(true);
  });

  it("turns native's thought text into thinking events, which execute() drops", async () => {
    const stream = (_parts: unknown, onToken?: (t: string, d: boolean) => void) => {
      onToken?.("<litertlm:thinking>Two plus two</litertlm:thinking>", false);
      onToken?.("<litertlm:thi", false);
      onToken?.("nking> is four.</litertlm:thinking>", false);
      onToken?.("It is 4.", false);
      onToken?.("", true);
      return Promise.resolve("It is 4.");
    };
    const llm = createLLM();

    mockLiteRTLM.execute.mockImplementationOnce(stream);
    const events: { type: string; text: string; done: boolean }[] = [];
    await llm.executeWithEvents([{ type: "text", text: "2+2?" }], (e) => events.push(e));
    const of = (type: string) => events.filter((e) => e.type === type).map((e) => e.text).join("");
    expect(of("thinking")).toBe("Two plus two is four.");
    expect(of("token")).toBe("It is 4.");

    mockLiteRTLM.execute.mockImplementationOnce(stream);
    const tokens: [string, boolean][] = [];
    await llm.execute([{ type: "text", text: "2+2?" }], (t, d) => tokens.push([t, d]));
    expect(tokens.map(([t]) => t).join("")).toBe("It is 4.");
    expect(tokens[tokens.length - 1]).toEqual(["", true]);
  });

  it("execute() passes the bundle's own markers through unchanged", async () => {
    mockLiteRTLM.execute.mockImplementationOnce(
      (_parts: unknown, onToken?: (t: string, d: boolean) => void) => {
        onToken?.("<think>raw</think> and <tool_call>{}</tool_call> <", false);
        onToken?.("b>", true);
        return Promise.resolve("");
      },
    );
    const llm = createLLM();
    let streamed = "";
    await llm.execute([{ type: "text", text: "x" }], (t) => {
      streamed += t;
    });
    expect(streamed).toBe("<think>raw</think> and <tool_call>{}</tool_call> <b>");
  });

  it("behaves like plain streaming when no markers appear", async () => {
    const llm = createLLM();
    const events: { type: string; text: string }[] = [];
    const result = await llm.executeWithEvents(
      [{ type: "text", text: "hello" }],
      (e) => events.push(e),
    );
    expect(result).toBe("Mock token");
    expect(events.every((e) => e.type === "token")).toBe(true);
  });
});

describe("unload", () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockModelStore.getFileSizeBytes.mockReturnValue(-1);
  });

  it("calls native unload and clears cached model facts", async () => {
    const llm = createLLM();
    mockModelStore.getFileSizeBytes.mockReturnValue(1 * GIB);
    await llm.loadModel("/local/model.litertlm", { forceLoad: true });
    expect(llm.estimateMemory()).not.toBeNull();

    await llm.unload();
    expect(mockLiteRTLM.unload).toHaveBeenCalled();
    expect(llm.estimateMemory()).toBeNull();
    expect(llm.getMemoryForecast()).toBeNull();
  });
});
