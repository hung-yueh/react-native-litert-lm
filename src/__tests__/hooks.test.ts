// Configure React act environment
(global as any).IS_REACT_ACT_ENVIRONMENT = true;

import { useModel } from '../hooks';
import type { LLMConfig } from '../specs/LiteRTLM.nitro';
import { mockLiteRTLM, mockModelStore } from '../__mocks__/react-native-nitro-modules';
import TestRenderer from 'react-test-renderer';
import React from 'react';

// Mock react-native
jest.mock('react-native', () => ({
  Platform: {
    OS: 'ios',
    select: jest.fn((dict) => dict.ios),
  },
}));

// Helper to render and test hooks using react-test-renderer
function renderHook<P, R>(callback: (props: P) => R, initialProps?: P) {
  const result = { current: null as unknown as R };
  
  const TestComponent = ({ props }: { props: P }) => {
    result.current = callback(props);
    return null;
  };

  let renderer: TestRenderer.ReactTestRenderer;
  TestRenderer.act(() => {
    renderer = TestRenderer.create(React.createElement(TestComponent, { props: initialProps as P }));
  });

  const rerender = (newProps: P) => {
    TestRenderer.act(() => {
      renderer.update(React.createElement(TestComponent, { props: newProps }));
    });
  };

  const unmount = () => {
    TestRenderer.act(() => {
      renderer.unmount();
    });
  };

  return { result, rerender, unmount };
}

describe('useModel React Hook Unit Tests', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('should initialize with correct default state and call loadModel automatically when autoLoad is true', async () => {
    let hookResult: any;
    
    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/model.litertlm', { autoLoad: true }));
    });

    expect(hookResult.result.current.isReady).toBe(true);
    expect(hookResult.result.current.isGenerating).toBe(false);
    expect(hookResult.result.current.downloadProgress).toBe(1); // loadModel completed
    expect(hookResult.result.current.error).toBeNull();
    expect(mockLiteRTLM.loadModel).toHaveBeenCalled();
  });

  it('should not call loadModel automatically when autoLoad is false', async () => {
    let hookResult: any;
    
    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/model.litertlm', { autoLoad: false }));
    });

    expect(hookResult.result.current.isReady).toBe(false);
    expect(mockLiteRTLM.loadModel).not.toHaveBeenCalled();

    // Call load manually
    await TestRenderer.act(async () => {
      await hookResult.result.current.load();
    });

    expect(hookResult.result.current.isReady).toBe(true);
    expect(mockLiteRTLM.loadModel).toHaveBeenCalled();
  });

  it('should pass sha256 to the download and keep it out of the native config', async () => {
    const sha256 = 'cd'.repeat(32);
    let hookResult: any;

    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/model.litertlm', { sha256, backend: 'cpu' }));
    });

    expect(hookResult.result.current.isReady).toBe(true);
    expect(mockModelStore.downloadFile).toHaveBeenCalledWith(
      'https://example.com/model.litertlm',
      'model.litertlm',
      '{}',
      sha256,
      expect.any(Function),
    );
    const nativeConfig = mockLiteRTLM.loadModel.mock.calls[0][1];
    expect(nativeConfig).toMatchObject({ backend: 'cpu' });
    expect(nativeConfig).not.toHaveProperty('sha256');
  });

  it('should surface an invalid sha256 as INVALID_INPUT without downloading', async () => {
    let hookResult: any;
    const consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});

    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/model.litertlm', { sha256: 'xyz' }));
    });

    expect(hookResult.result.current.isReady).toBe(false);
    expect(hookResult.result.current.errorCode).toBe('INVALID_INPUT');
    expect(mockModelStore.downloadFile).not.toHaveBeenCalled();
    consoleError.mockRestore();
  });

  it('should handle model load failure gracefully', async () => {
    mockLiteRTLM.loadModel.mockRejectedValueOnce(new Error("Model load failed"));
    let hookResult: any;

    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/model.litertlm', { autoLoad: true }));
    });

    expect(hookResult.result.current.isReady).toBe(false);
    expect(hookResult.result.current.error).toBe("Model load failed");
  });

  it('should generate text successfully and trigger memory summary update', async () => {
    let hookResult: any;
    
    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/model.litertlm', { 
        autoLoad: true,
        enableMemoryTracking: true 
      }));
    });

    let response = "";
    await TestRenderer.act(async () => {
      response = await hookResult.result.current.generate("Test prompt");
    });

    expect(response).toBe("Mock token");
    expect(mockLiteRTLM.execute).toHaveBeenCalledWith(
      [{ type: "text", text: "Test prompt" }],
      undefined,
      undefined,
    );
    expect(hookResult.result.current.memorySummary.snapshotCount).toBe(2); // the load and the message
  });

  it('runs overlapping generate() calls in turn and stays generating until the last ends', async () => {
    let hookResult: any;
    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/model.litertlm', { autoLoad: true }));
    });

    const execute = mockLiteRTLM.execute as jest.Mock;
    const defaultExecute = execute.getMockImplementation()!;
    const finishes: Array<(reply: string) => void> = [];
    execute.mockImplementation(() => new Promise<string>((resolve) => { finishes.push(resolve); }));
    try {
      let first!: Promise<string>;
      let second!: Promise<string>;
      await TestRenderer.act(async () => {
        first = hookResult.result.current.generate("one");
        second = hookResult.result.current.generate("two");
      });
      expect(hookResult.result.current.isGenerating).toBe(true);
      expect(finishes).toHaveLength(1); // "two" waits its turn

      await TestRenderer.act(async () => {
        finishes[0]("reply one");
        await first;
      });
      expect(finishes).toHaveLength(2);
      expect(hookResult.result.current.isGenerating).toBe(true); // "two" is generating

      await TestRenderer.act(async () => {
        finishes[1]("reply two");
        await second;
      });
      expect(hookResult.result.current.isGenerating).toBe(false);
      await expect(first).resolves.toBe("reply one");
      await expect(second).resolves.toBe("reply two");
    } finally {
      execute.mockImplementation(defaultExecute);
    }
  });

  it('should reset conversation correctly', async () => {
    let hookResult: any;
    
    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/model.litertlm', { autoLoad: true }));
    });

    hookResult.result.current.reset();
    expect(mockLiteRTLM.resetConversation).toHaveBeenCalled();
  });

  it('should delete model file correctly', async () => {
    let hookResult: any;
    
    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/model.litertlm', { autoLoad: true }));
    });

    await TestRenderer.act(async () => {
      await hookResult.result.current.deleteModel();
    });

    expect(mockLiteRTLM.deleteModel).toHaveBeenCalledWith('model.litertlm');
    expect(hookResult.result.current.isReady).toBe(false);
    expect(hookResult.result.current.downloadProgress).toBe(0);
  });

  it('should call close on unmount', async () => {
    let hookResult: any;
    
    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/model.litertlm', { autoLoad: false }));
    });

    hookResult.unmount();
    expect(mockLiteRTLM.close).toHaveBeenCalled();
  });

  it('should pass maxContextTokens and maxOutputTokens through to loadModel', async () => {
    let hookResult: any;

    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/model.litertlm', {
        autoLoad: true,
        maxContextTokens: 8192,
        maxOutputTokens: 2048,
      }));
    });

    expect(mockLiteRTLM.loadModel).toHaveBeenCalled();
    const callArgs = mockLiteRTLM.loadModel.mock.calls[0];
    const config = callArgs[1];
    expect(config).toMatchObject({
      maxContextTokens: 8192,
      maxOutputTokens: 2048,
    });
  });

  it('should forward every load setting, and none of its own options', async () => {
    // `Required`: a setting added to LLMConfig has to be added here to compile
    const settings: Required<Omit<LLMConfig, 'maxTokens' | 'enableSpeculativeDecoding'>> = {
      systemPrompt: 'Be brief.',
      backend: 'gpu',
      maxContextTokens: 8192,
      maxOutputTokens: 2048,
      temperature: 0.5,
      topK: 20,
      topP: 0.9,
      multimodal: false,
      tools: [{ name: 't', description: 'd', parametersJson: '{}' }],
      speculativeDecodingMode: 'off',
      chatTemplate: '{{ messages }}',
      enableStructuredOutput: true,
      thinking: { enabled: true, tokenBudget: 64 },
      numThreads: 4,
      maxVisionTokensPerImage: 280,
      gpu: { metalResidencySet: true },
      singleThreadedExecution: false,
      prefillChunkSize: 256,
      activationDataType: 'f16',
      loraPath: '/lora/adapter.bin',
      audioLoraPath: '/lora/audio.bin',
      loraRank: 16,
      streamToolCalls: true,
      toolCallChannelName: 'my_tool_call',
      forceLoad: true,
      exactStats: true,
    };

    await TestRenderer.act(async () => {
      renderHook(() => useModel('https://example.com/model.litertlm', {
        ...settings,
        autoLoad: true,
        sha256: 'cd'.repeat(32),
        enableMemoryTracking: true,
        maxMemorySnapshots: 8,
      }));
    });

    expect(mockLiteRTLM.loadModel.mock.calls[0][1]).toEqual(settings);
  });

  it('should pass legacy maxTokens through when new fields are not set', async () => {
    let hookResult: any;

    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/model.litertlm', {
        autoLoad: true,
        maxTokens: 512,
      }));
    });

    expect(mockLiteRTLM.loadModel).toHaveBeenCalled();
    const callArgs = mockLiteRTLM.loadModel.mock.calls[0];
    const config = callArgs[1];
    expect(config).toMatchObject({ maxTokens: 512 });
    expect(config.maxContextTokens).toBeUndefined();
    expect(config.maxOutputTokens).toBeUndefined();
  });

  it('should pass both new fields alongside legacy maxTokens when all are set', async () => {
    let hookResult: any;

    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/model.litertlm', {
        autoLoad: true,
        maxTokens: 512,
        maxContextTokens: 4096,
        maxOutputTokens: 1024,
      }));
    });

    expect(mockLiteRTLM.loadModel).toHaveBeenCalled();
    const callArgs = mockLiteRTLM.loadModel.mock.calls[0];
    const config = callArgs[1];
    expect(config).toMatchObject({
      maxTokens: 512,
      maxContextTokens: 4096,
      maxOutputTokens: 1024,
    });
  });
});

describe('useModel lifecycle races', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('closes the instance when unmounted while a load is in flight', async () => {
    let resolveLoad!: () => void;
    mockLiteRTLM.loadModel.mockImplementationOnce(
      () => new Promise<void>((resolve) => { resolveLoad = resolve; }),
    );

    let hookResult: any;
    await TestRenderer.act(async () => {
      hookResult = renderHook(() =>
        useModel('https://example.com/model.litertlm', { autoLoad: true }),
      );
    });
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(1);
    expect(hookResult.result.current.isReady).toBe(false);

    await TestRenderer.act(async () => {
      hookResult.unmount();
    });
    expect(mockLiteRTLM.close).toHaveBeenCalled();

    // Late resolution after unmount must not throw or crash the renderer.
    await TestRenderer.act(async () => {
      resolveLoad();
    });
  });

  it('reloads when the config changes', async () => {
    let hookResult: any;
    await TestRenderer.act(async () => {
      hookResult = renderHook(
        (props: { temperature: number }) =>
          useModel('https://example.com/model.litertlm', {
            autoLoad: true,
            temperature: props.temperature,
          }),
        { temperature: 0.5 },
      );
    });
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(1);
    expect(mockLiteRTLM.loadModel.mock.calls[0][1]).toMatchObject({ temperature: 0.5 });

    await TestRenderer.act(async () => {
      hookResult.rerender({ temperature: 0.9 });
    });
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(2);
    expect(mockLiteRTLM.loadModel.mock.calls[1][1]).toMatchObject({ temperature: 0.9 });
  });

  it('does not reload when an equivalent inline config is re-rendered', async () => {
    let hookResult: any;
    await TestRenderer.act(async () => {
      hookResult = renderHook(
        (props: { tick: number }) => {
          // A new config object, with a new tools array, on every render
          void props.tick;
          return useModel('https://example.com/model.litertlm', {
            autoLoad: true,
            temperature: 0.5,
            tools: [{ name: 't', description: 'd', parametersJson: '{}' }],
          });
        },
        { tick: 1 },
      );
    });
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(1);

    await TestRenderer.act(async () => {
      hookResult.rerender({ tick: 2 });
    });
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(1);
  });

  it('recovers from a failed load when load() is retried', async () => {
    mockLiteRTLM.loadModel.mockRejectedValueOnce(new Error('boom'));

    let hookResult: any;
    await TestRenderer.act(async () => {
      hookResult = renderHook(() =>
        useModel('https://example.com/model.litertlm', { autoLoad: true }),
      );
    });
    expect(hookResult.result.current.error).toBe('boom');
    expect(hookResult.result.current.isReady).toBe(false);

    await TestRenderer.act(async () => {
      await hookResult.result.current.load();
    });
    expect(hookResult.result.current.error).toBeNull();
    expect(hookResult.result.current.isReady).toBe(true);
  });

  it('supports calling load() repeatedly without autoLoad', async () => {
    let hookResult: any;
    await TestRenderer.act(async () => {
      hookResult = renderHook(() =>
        useModel('https://example.com/model.litertlm', { autoLoad: false }),
      );
    });
    expect(mockLiteRTLM.loadModel).not.toHaveBeenCalled();

    await TestRenderer.act(async () => {
      await hookResult.result.current.load();
    });
    await TestRenderer.act(async () => {
      await hookResult.result.current.load();
    });
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(2);
    expect(hookResult.result.current.isReady).toBe(true);
  });

  /** Hold the next model download open; call what it returns to end it. */
  function holdDownload() {
    let finish!: (path: string) => void;
    let fail!: (e: Error) => void;
    mockModelStore.downloadFile.mockImplementationOnce(
      () => new Promise<string>((resolve, reject) => { finish = resolve; fail = reject; }),
    );
    return { finish: (path: string) => finish(path), fail: (e: Error) => fail(e) };
  }

  const settle = () => TestRenderer.act(async () => { await new Promise((r) => setTimeout(r, 0)); });

  /** useModel(url), its load of A.litertlm still downloading and switched to B.litertlm meanwhile */
  async function switchDuringDownload() {
    const download = holdDownload();
    let hookResult: any;
    await TestRenderer.act(async () => {
      hookResult = renderHook((props: { url: string }) => useModel(props.url), {
        url: 'https://example.com/A.litertlm',
      });
    });
    hookResult.rerender({ url: '/models/B.litertlm' });
    await settle();
    expect(hookResult.result.current.isReady).toBe(true);
    return { hookResult, download };
  }

  it('is ready without an error after Strict Mode mounts it twice', async () => {
    const result: { current: any } = { current: null };
    const Probe = () => {
      result.current = useModel('/models/model.litertlm');
      return null;
    };
    await TestRenderer.act(async () => {
      TestRenderer.create(React.createElement(React.StrictMode, null, React.createElement(Probe)));
    });
    await settle();
    expect(result.current).toMatchObject({ isReady: true, error: null, errorCode: null });
  });

  it('keeps the model it switched to when the first one finishes downloading later', async () => {
    const { hookResult, download } = await switchDuringDownload();
    await TestRenderer.act(async () => { download.finish('/mock/path/A.litertlm'); });
    await settle();
    expect(hookResult.result.current).toMatchObject({ isReady: true, error: null });
    expect(mockLiteRTLM.loadModel.mock.calls.map(([path]) => path)).toEqual(['/models/B.litertlm']);
  });

  it('shows no error when the download it switched away from fails', async () => {
    const { hookResult, download } = await switchDuringDownload();
    await TestRenderer.act(async () => { download.fail(new Error('network down')); });
    await settle();
    expect(hookResult.result.current).toMatchObject({ isReady: true, error: null, errorCode: null });
  });

  it('loads again when a tracking option replaces its instance', async () => {
    let hookResult: any;
    await TestRenderer.act(async () => {
      hookResult = renderHook(
        (props: { track: boolean }) => useModel('/models/a.litertlm', { enableMemoryTracking: props.track }),
        { track: false },
      );
    });
    hookResult.rerender({ track: true });
    await settle();
    expect(mockLiteRTLM.close).toHaveBeenCalledTimes(1);
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(2);
    expect(hookResult.result.current.isReady).toBe(true);
  });

  it('logs nothing when it unmounts during a download', async () => {
    const consoleError = jest.spyOn(console, 'error').mockImplementation(() => {});
    const download = holdDownload();
    let hookResult: any;
    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/A.litertlm'));
    });
    consoleError.mockClear();
    hookResult.unmount();
    await TestRenderer.act(async () => { download.finish('/mock/path/A.litertlm'); });
    await settle();
    expect(consoleError).not.toHaveBeenCalled();
    consoleError.mockRestore();
  });

  it('deleteModel() frees the engine that holds the model', async () => {
    let hookResult: any;
    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/model.litertlm'));
    });
    await TestRenderer.act(async () => { await hookResult.result.current.deleteModel(); });
    expect(mockLiteRTLM.unload).toHaveBeenCalledTimes(1);
    expect(mockModelStore.deleteFile).toHaveBeenCalledWith('model.litertlm');
    expect(hookResult.result.current.isReady).toBe(false);
  });

  it('hands out its instance and tracker without waiting for a load', () => {
    const { result } = renderHook(() => useModel('/models/a.litertlm', { autoLoad: false, enableMemoryTracking: true }));
    expect(result.current.model).not.toBeNull();
    expect(result.current.memoryTracker).not.toBeNull();
  });

  it('loads again for another checksum', async () => {
    let hookResult: any;
    await TestRenderer.act(async () => {
      hookResult = renderHook((props: { sha256: string }) => useModel('/models/a.litertlm', props), {
        sha256: 'ab'.repeat(32),
      });
    });
    hookResult.rerender({ sha256: 'cd'.repeat(32) });
    await settle();
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(2);
  });

  it('is not ready while it loads another config', async () => {
    let hookResult: any;
    await TestRenderer.act(async () => {
      hookResult = renderHook((config: { topK: number }) => useModel('/models/a.litertlm', config), { topK: 1 });
    });
    expect(hookResult.result.current.isReady).toBe(true);
    let finish!: () => void;
    mockLiteRTLM.loadModel.mockImplementationOnce(() => new Promise<void>((resolve) => { finish = resolve; }));
    hookResult.rerender({ topK: 2 });
    await settle();
    expect(hookResult.result.current.isReady).toBe(false);
    await TestRenderer.act(async () => finish());
    expect(hookResult.result.current.isReady).toBe(true);
  });

  it('describes the loaded model and what it needs, and forgets the last warning', async () => {
    const result = await ready();
    TestRenderer.act(() => mockLiteRTLM.setMemoryWarningCallback.mock.lastCall![0]('low'));
    expect(result.current.memoryWarning).toBe('low');
    mockModelStore.getFileSizeBytes.mockReturnValueOnce(1e9);
    mockLiteRTLM.getMemoryUsage.mockReturnValueOnce({ ...mockLiteRTLM.getMemoryUsage(), availableMemoryBytes: 8e9 });
    await TestRenderer.act(async () => { await result.current.load(); });
    expect(result.current.modelInfo?.path).toBe('/models/a.litertlm');
    expect(result.current.memoryEstimate?.modelBytes).toBeGreaterThanOrEqual(1e9);
    expect(result.current.memoryForecast?.contextTokensUsed).toBe(128);
    expect(result.current.memoryWarning).toBeNull();

    mockLiteRTLM.getContextTokenCount.mockReturnValueOnce(300);
    await TestRenderer.act(async () => { await result.current.generate('hi'); });
    expect(result.current.memoryForecast?.contextTokensUsed).toBe(300);
  });

  it('generate() rejects without a model', async () => {
    const { result } = renderHook(() => useModel('/models/a.litertlm', { autoLoad: false }));
    await expect(result.current.generate('hi')).rejects.toThrow('Model not ready');
    expect(mockLiteRTLM.execute).not.toHaveBeenCalled();
  });

  /** useModel() with its model loaded */
  async function ready() {
    let hookResult: any;
    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('/models/a.litertlm'));
    });
    expect(hookResult.result.current.isReady).toBe(true);
    return hookResult.result as { current: ReturnType<typeof useModel> };
  }

  it("a cancelled generate() isn't an error, and the next one clears a failure", async () => {
    const result = await ready();
    const generate = async (failure?: string, code?: string) => {
      if (failure) mockLiteRTLM.execute.mockImplementationOnce(() => Promise.reject(new Error(failure)));
      await TestRenderer.act(async () => {
        const reply = result.current.generate('hi');
        if (failure) await expect(reply).rejects.toMatchObject({ code });
        else await reply;
      });
    };
    await generate('[LiteRTLM:execute:CANCELLED] The conversation was reset', 'INFERENCE_CANCELLED');
    expect(result.current).toMatchObject({ error: null, errorCode: null });
    await generate('[LiteRTLM:execute:INTERNAL] Task failed', 'INFERENCE_FAILED');
    expect(result.current).toMatchObject({ error: 'Task failed', errorCode: 'INFERENCE_FAILED', isGenerating: false, isReady: true });
    await generate();
    expect(result.current).toMatchObject({ error: null, errorCode: null });
  });

  it('reset() refreshes the memory forecast', async () => {
    const result = await ready();
    mockModelStore.getFileSizeBytes.mockReturnValueOnce(1000);
    mockLiteRTLM.getMemoryUsage.mockReturnValueOnce({ ...mockLiteRTLM.getMemoryUsage(), availableMemoryBytes: 8e9 });
    mockLiteRTLM.getContextTokenCount.mockReturnValueOnce(4000);
    await TestRenderer.act(async () => { await result.current.load(); });
    expect(result.current.memoryForecast?.nearingLimit).toBe(true);
    mockLiteRTLM.getContextTokenCount.mockReturnValueOnce(0);
    TestRenderer.act(() => result.current.reset());
    expect(result.current.memoryForecast?.nearingLimit).toBe(false);
  });

  it('unload() frees the engine and leaves the hook ready to load again', async () => {
    const result = await ready();
    await TestRenderer.act(async () => { await result.current.unload(); });
    expect(mockLiteRTLM.unload).toHaveBeenCalledTimes(1);
    expect(result.current).toMatchObject({ isReady: false, modelInfo: null, downloadProgress: 0, error: null });
    await TestRenderer.act(async () => { await result.current.load(); });
    expect(result.current.isReady).toBe(true);
  });

  it('is not ready any more once Android frees the engine under memory pressure', async () => {
    const result = await ready();
    const warn = mockLiteRTLM.setMemoryWarningCallback.mock.lastCall![0];
    mockLiteRTLM.isReady.mockReturnValueOnce(true);
    TestRenderer.act(() => warn('moderate'));
    expect(result.current).toMatchObject({ isReady: true, memoryWarning: 'moderate' });
    mockLiteRTLM.isReady.mockReturnValueOnce(false);
    TestRenderer.act(() => warn('critical'));
    expect(result.current).toMatchObject({ isReady: false, memoryWarning: 'critical' });
  });

  it("deleteModel() of another file leaves the hook's model ready", async () => {
    let hookResult: any;
    await TestRenderer.act(async () => {
      hookResult = renderHook(() => useModel('https://example.com/model.litertlm'));
    });
    await TestRenderer.act(async () => { await hookResult.result.current.deleteModel('old.litertlm'); });
    expect(mockModelStore.deleteFile).toHaveBeenCalledWith('old.litertlm');
    expect(mockLiteRTLM.unload).not.toHaveBeenCalled();
    expect(hookResult.result.current.isReady).toBe(true);
  });
});
