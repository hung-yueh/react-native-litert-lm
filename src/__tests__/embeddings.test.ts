/**
 * On-device embeddings: the pure helpers (task prefixes, vector math), the
 * embedding pre-flight, createEmbedder() over the native mock, and useEmbedder.
 */
(global as any).IS_REACT_ACT_ENVIRONMENT = true;
jest.mock("react-native", () => ({ Platform: { OS: "android" } }));
jest.mock("react-native-nitro-modules");

import React from "react";
import TestRenderer from "react-test-renderer";
import {
  EmbeddingTask,
  cosineSimilarity,
  dotProduct,
  normalize,
  topK,
} from "../core/embeddings";
import { normalizeModelInfo, preflightEmbedder, type DeviceInfo } from "../core/modelInfo";
import { LiteRTLMError, MemoryError, isMemoryError } from "../core/errors";
import { createEmbedder } from "../embedder";
import { useEmbedder } from "../hooks";
import {
  mockEmbedder,
  mockModelInspector,
  mockModelStore,
  mockNativeModelInfo,
} from "../__mocks__/react-native-nitro-modules";

const GIB = 1024 * 1024 * 1024;

/** Shaped like embeddinggemma-2-text-270m: text-only, 768 dims, six input lengths. */
const embeddingBundle = (patch: Record<string, unknown> = {}) => ({
  ...mockNativeModelInfo(),
  modelType: "embedding" as any,
  embeddingDimension: 768,
  embeddingSignatureSelection: [128, 256, 512, 1024, 2048, 8192],
  ...patch,
});

describe("EmbeddingTask", () => {
  // The prompts in google/embeddinggemma-2's config_sentence_transformers.json
  it("builds the model card's query prompts from trimmed input", () => {
    expect(EmbeddingTask.searchQuery("  best ramen near me \n")).toBe(
      "task: search result | query: best ramen near me",
    );
    expect(EmbeddingTask.questionAnswering("why is the sky blue?")).toBe(
      "task: question answering | query: why is the sky blue?",
    );
    expect(EmbeddingTask.factChecking("x")).toBe("task: fact checking | query: x");
    expect(EmbeddingTask.codeRetrieval("x")).toBe("task: code retrieval | query: x");
  });

  it("builds symmetric prompts", () => {
    expect(EmbeddingTask.classification("x")).toBe("task: classification | query: x");
    expect(EmbeddingTask.clustering("x")).toBe("task: clustering | query: x");
    expect(EmbeddingTask.sentenceSimilarity("x")).toBe("task: sentence similarity | query: x");
  });

  it("formats documents with their title, or 'none'", () => {
    expect(EmbeddingTask.document(" Ramen Ichiraku ")).toBe("title: none | text: Ramen Ichiraku");
    expect(EmbeddingTask.document({ title: " Trip ", text: "Flight on May 4." })).toBe(
      "title: Trip | text: Flight on May 4.",
    );
    expect(EmbeddingTask.document({ title: "  ", text: "x" })).toBe("title: none | text: x");
    expect(EmbeddingTask.document({ title: "utils.ts", text: "export {}" })).toBe(
      "title: utils.ts | text: export {}",
    );
  });

  it("maps straight over arrays (the index is not taken for a title)", () => {
    expect(["a", "b"].map(EmbeddingTask.document)).toEqual([
      "title: none | text: a",
      "title: none | text: b",
    ]);
    expect(["q"].map(EmbeddingTask.searchQuery)).toEqual(["task: search result | query: q"]);
  });
});

describe("vector math", () => {
  const a = new Float32Array([1, 0, 0]);
  const b = new Float32Array([0, 1, 0]);

  it("computes dot products and cosine similarity", () => {
    expect(dotProduct([1, 2, 3], [4, 5, 6])).toBe(32);
    expect(cosineSimilarity(a, a)).toBeCloseTo(1);
    expect(cosineSimilarity(a, b)).toBeCloseTo(0);
    expect(cosineSimilarity(a, new Float32Array([-2, 0, 0]))).toBeCloseTo(-1);
    expect(cosineSimilarity(a, new Float32Array(3))).toBe(0);
  });

  it("refuses vectors of different sizes", () => {
    expect(() => cosineSimilarity(a, new Float32Array(4))).toThrow(RangeError);
    expect(() => dotProduct([1], [1, 2])).toThrow(/same model and outputSize/);
  });

  it("normalizes to unit length without touching the input", () => {
    const v = new Float32Array([3, 4]);
    const n = normalize(v);
    expect(Array.from(n)).toEqual([0.6000000238418579, 0.800000011920929]);
    expect(Array.from(v)).toEqual([3, 4]);
    expect(Array.from(normalize([0, 0]))).toEqual([0, 0]);
  });

  it("ranks candidates by similarity", () => {
    const hits = topK(a, [b, new Float32Array([1, 1, 0]), a], 2);
    expect(hits.map((h) => h.index)).toEqual([2, 1]);
    expect(hits[0].score).toBeCloseTo(1);
    expect(topK(a, [b], 0)).toEqual([]);
    expect(topK(a, [b], 5)).toHaveLength(1);
  });
});

describe("preflightEmbedder", () => {
  const galaxy: DeviceInfo = {
    platform: "android",
    osVersion: "16",
    model: "samsung SM-S931U",
    socModel: "SM8750",
    totalMemoryBytes: 12e9,
    gpuAvailable: false,
    isEmulator: false,
  };

  it("refuses an LLM bundle", () => {
    const llm = normalizeModelInfo("/m/gemma.litertlm", mockNativeModelInfo());
    expect(() => preflightEmbedder(llm, undefined)).toThrow(
      expect.objectContaining({ code: "MODEL_TYPE_MISMATCH", message: expect.stringContaining("createLLM()") }),
    );
  });

  it("runs a per-SoC NPU build on its NPU, and refuses it elsewhere", () => {
    const npu = normalizeModelInfo(
      "/m/egemma_SM8750.litertlm",
      embeddingBundle({
        modalities: mockNativeModelInfo().modalities.map((m) =>
          m.modality === "text"
            ? { ...m, backends: ["npu"], npuBrand: "qualcomm", socName: "SM8750" }
            : m,
        ),
      }),
    );
    expect(preflightEmbedder(npu, undefined, { device: galaxy }).config.backend).toBe("npu");
    expect(() =>
      preflightEmbedder(npu, undefined, { device: { ...galaxy, socModel: "Tensor G4" } }),
    ).toThrow(expect.objectContaining({ code: "UNSUPPORTED" }));
  });

  it("caps maxInputLength at the longest compiled input", () => {
    const info = normalizeModelInfo("/m/e.litertlm", embeddingBundle());
    const pf = preflightEmbedder(info, { maxInputLength: 32768 });
    expect(pf.config.maxInputLength).toBe(8192);
    expect(pf.notes[0]).toContain("longest input of 8192");
    expect(preflightEmbedder(info, { maxInputLength: 512 }).changed).toBe(false);
  });
});

describe("createEmbedder", () => {
  let warn: jest.SpyInstance;
  beforeEach(() => {
    jest.clearAllMocks();
    mockModelStore.getFileSizeBytes.mockReturnValue(-1);
    mockModelInspector.inspect.mockResolvedValue(embeddingBundle());
    warn = jest.spyOn(console, "warn").mockImplementation(() => {});
  });
  afterEach(() => {
    warn.mockRestore();
    mockModelInspector.inspect.mockImplementation(async () => mockNativeModelInfo());
  });

  it("loads an embedding bundle and exposes its info", async () => {
    const embedder = createEmbedder();
    await embedder.loadModel("/m/egemma.litertlm", { maxInputLength: 512 });
    expect(mockEmbedder.loadModel).toHaveBeenCalledWith("/m/egemma.litertlm", { maxInputLength: 512 });
    expect(embedder.getModelInfo()?.embedding?.dimension).toBe(768);
    await embedder.unload();
    expect(embedder.getModelInfo()).toBeNull();
  });

  it("refuses an LLM bundle before touching the engine", async () => {
    mockModelInspector.inspect.mockResolvedValueOnce(mockNativeModelInfo());
    const err = await createEmbedder().loadModel("/m/gemma.litertlm").catch((e) => e);
    expect(err).toBeInstanceOf(LiteRTLMError);
    expect(err.code).toBe("MODEL_TYPE_MISMATCH");
    expect(mockEmbedder.loadModel).not.toHaveBeenCalled();
  });

  // A 1 GiB file needs 1.31 GiB
  it.each([
    ["with room to spare", 4],
    ["that just fits", 1.4],
  ])("loads a model %s", async (_, gib) => {
    mockModelStore.getFileSizeBytes.mockReturnValue(GIB);
    mockEmbedder.getMemoryUsage.mockReturnValueOnce({ ...mockEmbedder.getMemoryUsage(), availableMemoryBytes: gib * GIB });
    await createEmbedder().loadModel("/m/e.litertlm");
    expect(mockEmbedder.loadModel).toHaveBeenCalledTimes(1);
  });

  it("refuses a load that won't fit, unless forced", async () => {
    mockModelStore.getFileSizeBytes.mockReturnValue(8 * GIB);
    const err = await createEmbedder().loadModel("/m/huge.litertlm").catch((e) => e);
    expect(err).toBeInstanceOf(MemoryError);
    expect(mockEmbedder.loadModel).not.toHaveBeenCalled();
    await createEmbedder().loadModel("/m/huge.litertlm", { forceLoad: true });
    expect(mockEmbedder.loadModel).toHaveBeenCalled();
  });

  it("an engine out of memory is a MemoryError with the estimate, as for an LLM", async () => {
    mockModelStore.getFileSizeBytes.mockReturnValueOnce(1024 ** 3);
    mockEmbedder.loadModel.mockRejectedValueOnce(
      new Error("[LiteRTLM:load:RESOURCE_EXHAUSTED] Failed to allocate tensor arena"),
    );
    const err = await createEmbedder().loadModel("/m/e.litertlm", { forceLoad: true }).catch((e) => e);
    expect(isMemoryError(err)).toBe(true);
    expect(err.code).toBe("OUT_OF_MEMORY");
    expect(err.nativeStatus.name).toBe("RESOURCE_EXHAUSTED");
  });

  it("embeds text and parts into Float32Arrays over the native buffer", async () => {
    const embedder = createEmbedder();
    const v = await embedder.embed("hi", { normalize: true, outputSize: 4 });
    expect(v).toBeInstanceOf(Float32Array);
    expect(v).toHaveLength(4);
    expect(mockEmbedder.embed).toHaveBeenCalledWith([{ type: "text", text: "hi" }], {
      normalize: true,
      outputSize: 4,
    });

    await embedder.embed([{ type: "image", path: "file:///photos/a.jpg" }]);
    expect(mockEmbedder.embed.mock.calls[1][0]).toEqual([{ type: "image", path: "/photos/a.jpg" }]);
  });

  it("embeds a batch in one native call", async () => {
    const embedder = createEmbedder();
    const vectors = await embedder.embedBatch(["a", "bb", [{ type: "text", text: "ccc" }]], { normalize: true });
    expect(mockEmbedder.embedBatch).toHaveBeenCalledTimes(1);
    expect(mockEmbedder.embedBatch).toHaveBeenCalledWith(
      ["a", "bb", "ccc"].map((text) => [{ type: "text", text }]),
      { normalize: true },
    );
    expect(vectors.map((v) => v[0])).toEqual([1, 2, 3]);
    expect(await embedder.embedBatch([])).toEqual([]);
    expect(mockEmbedder.embedBatch).toHaveBeenCalledTimes(1);
  });

  it("types native failures", async () => {
    mockEmbedder.embed.mockRejectedValueOnce(
      new Error("[LiteRTLM:embed:NOT_FOUND:INVALID_INPUT] Image file not found: /x.jpg"),
    );
    const err = await createEmbedder().embed([{ type: "image", path: "/x.jpg" }]).catch((e) => e);
    expect(err.code).toBe("INVALID_INPUT");

    mockEmbedder.loadModel.mockRejectedValueOnce(new Error("[LiteRTLM:load:UNIMPLEMENTED] no NPU dispatch"));
    const loadErr = await createEmbedder().loadModel("/m/e.litertlm").catch((e) => e);
    expect(loadErr.code).toBe("UNSUPPORTED");

    mockEmbedder.embedBatch.mockRejectedValueOnce(new Error("boom"));
    const batchErr = await createEmbedder().embedBatch(["a"]).catch((e) => e);
    expect(batchErr.code).toBe("EMBEDDING_FAILED");

    // A bridge that throws synchronously is typed the same way
    mockEmbedder.embed.mockImplementationOnce(() => {
      throw new Error("[LiteRTLM:embed:INVALID_ARGUMENT:INVALID_INPUT] Image part needs a path or a buffer");
    });
    const syncErr = await createEmbedder().embed([{ type: "image" }]).catch((e) => e);
    expect(syncErr).toBeInstanceOf(LiteRTLMError);
    expect(syncErr.code).toBe("INVALID_INPUT");
  });

  it("takes a progress callback or the download options as its third argument", async () => {
    const onProgress = jest.fn();
    await createEmbedder().loadModel("https://example.com/egemma.litertlm", undefined, onProgress);
    expect(onProgress).toHaveBeenCalledWith(1.0);
    await createEmbedder().loadModel("https://example.com/egemma.litertlm", undefined, {
      sha256: "CD".repeat(32),
      headers: { Authorization: "Bearer t" },
    });
    expect(mockModelStore.downloadFile).toHaveBeenLastCalledWith(
      "https://example.com/egemma.litertlm",
      "egemma.litertlm",
      JSON.stringify({ Authorization: "Bearer t" }),
      "cd".repeat(32),
      expect.any(Function),
    );
  });

  it("loads with the backend the bundle prefers", async () => {
    const bundle = embeddingBundle();
    bundle.modalities[0].backends = ["gpu", "cpu"];
    mockModelInspector.inspect.mockResolvedValue(bundle);
    await createEmbedder().loadModel("/m/e.litertlm");
    expect(mockEmbedder.loadModel).toHaveBeenCalledWith("/m/e.litertlm", { backend: "gpu" });
  });

  it("loads a bundle whose metadata it can't read, but not a missing file", async () => {
    mockModelInspector.inspect.mockRejectedValueOnce(new Error("[LiteRTLM:inspect:INTERNAL] no metadata"));
    await createEmbedder().loadModel("/m/old.litertlm");
    expect(mockEmbedder.loadModel).toHaveBeenCalledTimes(1);
    mockModelInspector.inspect.mockRejectedValueOnce(new Error("[LiteRTLM:inspect:NOT_FOUND:MODEL_NOT_FOUND] gone"));
    await expect(createEmbedder().loadModel("/m/gone.litertlm")).rejects.toMatchObject({ code: "MODEL_NOT_FOUND" });
    expect(mockEmbedder.loadModel).toHaveBeenCalledTimes(1);
  });

  it("doesn't load into an embedder unloaded while its model was downloading", async () => {
    let finish!: (path: string) => void;
    mockModelStore.downloadFile.mockImplementationOnce(
      () => new Promise<string>((resolve) => { finish = resolve; }),
    );
    const embedder = createEmbedder();
    const load = embedder.loadModel("https://example.com/egemma.litertlm");
    await embedder.unload();
    finish("/mock/path/egemma.litertlm");

    await expect(load).rejects.toMatchObject({ code: "MODEL_NOT_LOADED" });
    expect(mockEmbedder.loadModel).not.toHaveBeenCalled();
  });

  it("doesn't load into an embedder closed while its model was downloading", async () => {
    let finish!: (path: string) => void;
    mockModelStore.downloadFile.mockImplementationOnce(
      () => new Promise<string>((resolve) => { finish = resolve; }),
    );
    const embedder = createEmbedder();
    const load = embedder.loadModel("https://example.com/egemma.litertlm");
    embedder.close();
    finish("/mock/path/egemma.litertlm");

    await expect(load).rejects.toMatchObject({ code: "MODEL_NOT_LOADED" });
    expect(mockEmbedder.loadModel).not.toHaveBeenCalled();
    await expect(embedder.loadModel("/m/egemma.litertlm")).rejects.toMatchObject({ code: "MODEL_NOT_LOADED" });
  });

  it("lets the latest loadModel() win over an older one that is still downloading", async () => {
    let finish!: (path: string) => void;
    mockModelStore.downloadFile.mockImplementationOnce(
      () => new Promise<string>((resolve) => { finish = resolve; }),
    );
    const embedder = createEmbedder();
    const older = embedder.loadModel("https://example.com/older.litertlm");
    await embedder.loadModel("/m/newer.litertlm");
    finish("/mock/path/older.litertlm");

    await expect(older).rejects.toMatchObject({ code: "MODEL_NOT_LOADED" });
    expect(mockEmbedder.loadModel.mock.calls.map(([path]) => path)).toEqual(["/m/newer.litertlm"]);
    expect(embedder.getModelInfo()?.path).toBe("/m/newer.litertlm");
  });

  it("keeps a load whose successor fails before it reaches the engine", async () => {
    let finishNative!: () => void;
    mockEmbedder.loadModel.mockImplementationOnce(
      () => new Promise<void>((resolve) => { finishNative = resolve; }),
    );
    const embedder = createEmbedder();
    const load = embedder.loadModel("/m/a.litertlm");
    await new Promise((r) => setTimeout(r, 0)); // the engine is loading now
    mockModelStore.downloadFile.mockRejectedValueOnce(new Error("HTTP 404"));
    await expect(embedder.loadModel("https://example.com/b.litertlm")).rejects.toMatchObject({ code: "DOWNLOAD_FAILED" });
    finishNative();

    await expect(load).resolves.toBeUndefined();
    expect(embedder.getModelInfo()?.path).toBe("/m/a.litertlm");
  });

  it("rejects a load that unload() overtook in the engine", async () => {
    let finishNative!: () => void;
    mockEmbedder.loadModel.mockImplementationOnce(
      () => new Promise<void>((resolve) => { finishNative = resolve; }),
    );
    const embedder = createEmbedder();
    const load = embedder.loadModel("/m/a.litertlm");
    await new Promise((r) => setTimeout(r, 0));
    await embedder.unload();
    finishNative(); // native resolves it, then frees the engine

    await expect(load).rejects.toMatchObject({ code: "MODEL_NOT_LOADED" });
    expect(embedder.getModelInfo()).toBeNull();
  });

  it("forgets the previous model when the load that replaces it fails", async () => {
    const embedder = createEmbedder();
    await embedder.loadModel("/m/first.litertlm");
    mockEmbedder.loadModel.mockRejectedValueOnce(new Error("[LiteRTLM:load:INTERNAL] no engine"));
    await expect(embedder.loadModel("/m/second.litertlm")).rejects.toBeInstanceOf(LiteRTLMError);
    expect(embedder.getModelInfo()).toBeNull();
  });

  it("passes through readiness, memory and close", () => {
    const embedder = createEmbedder();
    expect(embedder.isReady()).toBe(true);
    expect(embedder.getMemoryUsage().availableMemoryBytes).toBe(4000000);
    embedder.close();
    expect(mockEmbedder.close).toHaveBeenCalled();
  });
});

describe("useEmbedder", () => {
  function renderHook<R>(callback: () => R) {
    const result = { current: null as unknown as R };
    const Probe = () => {
      result.current = callback();
      return null;
    };
    let renderer!: TestRenderer.ReactTestRenderer;
    TestRenderer.act(() => {
      renderer = TestRenderer.create(React.createElement(Probe));
    });
    return { result, unmount: () => TestRenderer.act(() => renderer.unmount()) };
  }

  beforeEach(() => {
    jest.clearAllMocks();
    mockModelStore.getFileSizeBytes.mockReturnValue(-1);
    mockModelInspector.inspect.mockResolvedValue(embeddingBundle());
  });
  afterEach(() => mockModelInspector.inspect.mockImplementation(async () => mockNativeModelInfo()));

  it("loads, embeds, and closes on unmount", async () => {
    const { result, unmount } = renderHook(() => useEmbedder("/m/egemma.litertlm", { maxInputLength: 256 }));
    await TestRenderer.act(async () => {
      await new Promise((r) => setTimeout(r, 0));
    });
    expect(result.current.isReady).toBe(true);
    expect(result.current.modelInfo?.embedding?.dimension).toBe(768);
    const v = await result.current.embed("hello");
    expect(v).toBeInstanceOf(Float32Array);
    expect((await result.current.embedBatch(["a", "b"])).length).toBe(2);
    unmount();
    expect(mockEmbedder.close).toHaveBeenCalled();
  });

  it("hands out its embedder without waiting for a load", () => {
    const { result } = renderHook(() => useEmbedder("/m/egemma.litertlm", { autoLoad: false }));
    expect(result.current.embedder).not.toBeNull();
  });

  it("passes its sha256 to the download", async () => {
    renderHook(() => useEmbedder("https://example.com/egemma.litertlm", { sha256: "EF".repeat(32) }));
    await TestRenderer.act(async () => {
      await new Promise((r) => setTimeout(r, 0));
    });
    expect(mockModelStore.downloadFile).toHaveBeenCalledWith(
      "https://example.com/egemma.litertlm",
      "egemma.litertlm",
      "{}",
      "ef".repeat(32),
      expect.any(Function),
    );
  });

  it("waits for load() without autoLoad, reports the download and passes embedding options", async () => {
    const { result } = renderHook(() => useEmbedder("https://example.com/egemma.litertlm", { autoLoad: false }));
    expect(mockEmbedder.loadModel).not.toHaveBeenCalled();
    await expect(result.current.embedBatch(["a"])).rejects.toMatchObject({ code: "MODEL_NOT_LOADED" });
    await TestRenderer.act(async () => { await result.current.load(); });
    expect(result.current).toMatchObject({ isReady: true, downloadProgress: 1 });

    const options = { normalize: true, outputSize: 4 };
    await result.current.embed("a", options);
    await result.current.embedBatch(["a"], options);
    expect(mockEmbedder.embed).toHaveBeenCalledWith([{ type: "text", text: "a" }], options);
    expect(mockEmbedder.embedBatch).toHaveBeenCalledWith([[{ type: "text", text: "a" }]], options);
  });

  it("loads again for another path, checksum or setting", async () => {
    let props = { path: "/m/a.litertlm", sha256: "ab".repeat(32), maxInputLength: 256 };
    let renderer!: TestRenderer.ReactTestRenderer;
    const Probe = ({ path, ...config }: typeof props) => (useEmbedder(path, config), null);
    await TestRenderer.act(async () => {
      renderer = TestRenderer.create(React.createElement(Probe, props));
    });
    for (const change of [{ path: "/m/b.litertlm" }, { sha256: "cd".repeat(32) }, { maxInputLength: 512 }]) {
      props = { ...props, ...change };
      await TestRenderer.act(async () => renderer.update(React.createElement(Probe, props)));
    }
    expect(mockEmbedder.loadModel.mock.calls.map(([path, config]) => [path, config])).toEqual([
      ["/m/a.litertlm", { maxInputLength: 256 }],
      ["/m/b.litertlm", { maxInputLength: 256 }],
      ["/m/b.litertlm", { maxInputLength: 256 }],
      ["/m/b.litertlm", { maxInputLength: 512 }],
    ]);
  });

  it("is ready without an error after Strict Mode mounts it twice", async () => {
    const result = { current: null as unknown as ReturnType<typeof useEmbedder> };
    const Probe = () => {
      result.current = useEmbedder("/m/egemma.litertlm");
      return null;
    };
    await TestRenderer.act(async () => {
      TestRenderer.create(React.createElement(React.StrictMode, null, React.createElement(Probe)));
    });
    await TestRenderer.act(async () => {
      await new Promise((r) => setTimeout(r, 0));
    });
    expect(result.current).toMatchObject({ isReady: true, error: null, errorCode: null });
  });

  it("reports a typed load failure", async () => {
    mockModelInspector.inspect.mockResolvedValue(mockNativeModelInfo());
    const { result } = renderHook(() => useEmbedder("/m/gemma.litertlm"));
    await TestRenderer.act(async () => {
      await new Promise((r) => setTimeout(r, 0));
    });
    expect(result.current.isReady).toBe(false);
    expect(result.current.errorCode).toBe("MODEL_TYPE_MISMATCH");
    await expect(result.current.embed("x")).rejects.toMatchObject({ code: "MODEL_NOT_LOADED" });
  });
});
