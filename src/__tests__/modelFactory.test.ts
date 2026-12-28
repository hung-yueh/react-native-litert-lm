import { toolResultPart } from '../core/tools';
import { createLLM } from '../modelFactory';
import {
  mockLiteRTLM,
  mockModelInspector,
  mockModelStore,
  mockNativeModelInfo,
} from '../__mocks__/react-native-nitro-modules';

describe('modelFactory Security & Proxy Unit Tests', () => {
  let llm: ReturnType<typeof createLLM>;

  beforeEach(() => {
    jest.clearAllMocks();
    llm = createLLM({ enableMemoryTracking: true });
  });

  it('should allow secure HTTPS downloads and strip query parameters', async () => {
    await llm.loadModel('https://example.com/model.litertlm?token=123');

    expect(mockLiteRTLM.downloadModel).toHaveBeenCalledWith(
      'https://example.com/model.litertlm?token=123',
      'model.litertlm',
      expect.any(Function)
    );
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledWith('/mock/path/model.litertlm', undefined);
  });

  it('should pass download options (sha256, headers, onProgress) through to the native download', async () => {
    const onProgress = jest.fn();
    await llm.loadModel('https://example.com/model.litertlm', undefined, {
      sha256: 'AB'.repeat(32),
      headers: { Authorization: 'Bearer t' },
      onProgress,
    });

    expect(mockModelStore.downloadFile).toHaveBeenCalledWith(
      'https://example.com/model.litertlm',
      'model.litertlm',
      JSON.stringify({ Authorization: 'Bearer t' }),
      'ab'.repeat(32),
      expect.any(Function),
    );
    expect(onProgress).toHaveBeenCalledWith(1.0);
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledWith('/mock/path/model.litertlm', undefined);
  });

  it('should still accept a progress callback as the third argument', async () => {
    const onProgress = jest.fn();
    await llm.loadModel('https://example.com/model.litertlm', undefined, onProgress);

    expect(mockModelStore.downloadFile).toHaveBeenCalledWith(
      'https://example.com/model.litertlm',
      'model.litertlm',
      '{}',
      '',
      expect.any(Function),
    );
    expect(onProgress).toHaveBeenCalledWith(1.0);
  });

  it('should refuse an invalid sha256 before downloading or loading', async () => {
    await expect(
      llm.loadModel('https://example.com/model.litertlm', undefined, { sha256: 'abc' }),
    ).rejects.toMatchObject({ code: 'INVALID_INPUT' });
    expect(mockModelStore.downloadFile).not.toHaveBeenCalled();
    expect(mockLiteRTLM.loadModel).not.toHaveBeenCalled();
  });

  /** A native download that runs until the test finishes it. */
  function holdDownload() {
    let finish!: (path: string) => void;
    mockModelStore.downloadFile.mockImplementationOnce(
      () => new Promise<string>((resolve) => { finish = resolve; }),
    );
    return (path: string) => finish(path);
  }

  it('should not load the model into an instance closed while it was downloading', async () => {
    const finish = holdDownload();
    const load = llm.loadModel('https://example.com/model.litertlm');
    llm.close();
    finish('/mock/path/model.litertlm');

    await expect(load).rejects.toMatchObject({ code: 'MODEL_NOT_LOADED' });
    expect(mockLiteRTLM.loadModel).not.toHaveBeenCalled();
    expect(mockLiteRTLM.close).toHaveBeenCalled();
    // And nothing loads into it afterwards
    await expect(llm.loadModel('/mock/path/model.litertlm')).rejects.toMatchObject({ code: 'MODEL_NOT_LOADED' });
    expect(mockLiteRTLM.loadModel).not.toHaveBeenCalled();
  });

  it('should not load the model into an instance unloaded while it was downloading', async () => {
    const finish = holdDownload();
    const load = llm.loadModel('https://example.com/model.litertlm');
    await llm.unload();
    finish('/mock/path/model.litertlm');

    await expect(load).rejects.toMatchObject({ code: 'MODEL_NOT_LOADED' });
    expect(mockLiteRTLM.loadModel).not.toHaveBeenCalled();
    // An unloaded instance loads again
    await llm.loadModel('/mock/path/model.litertlm');
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(1);
  });

  it('lets the latest loadModel() win over an older one that is still downloading', async () => {
    const finish = holdDownload();
    const older = llm.loadModel('https://example.com/older.litertlm');
    await llm.loadModel('/models/newer.litertlm');
    finish('/mock/path/older.litertlm');

    await expect(older).rejects.toMatchObject({ code: 'MODEL_NOT_LOADED' });
    expect(mockLiteRTLM.loadModel.mock.calls.map(([path]) => path)).toEqual(['/models/newer.litertlm']);
    expect(llm.getModelInfo()?.path).toBe('/models/newer.litertlm');
  });

  it('rejects a load that unload() overtook in the engine, and records no model', async () => {
    let finishNative!: () => void;
    mockLiteRTLM.loadModel.mockImplementationOnce(
      () => new Promise<void>((resolve) => { finishNative = resolve; }),
    );
    const load = llm.loadModel('/models/a.litertlm');
    await new Promise((r) => setTimeout(r, 0)); // the engine is loading now
    expect(mockLiteRTLM.loadModel).toHaveBeenCalledTimes(1);
    await llm.unload();
    finishNative(); // native resolves a load it freed again

    await expect(load).rejects.toMatchObject({ code: 'MODEL_NOT_LOADED' });
    expect(llm.getModelInfo()).toBeNull();
  });

  it('keeps a load whose successor fails before it reaches the engine', async () => {
    let finishNative!: () => void;
    mockLiteRTLM.loadModel.mockImplementationOnce(
      () => new Promise<void>((resolve) => { finishNative = resolve; }),
    );
    const load = llm.loadModel('/models/a.litertlm');
    await new Promise((r) => setTimeout(r, 0)); // the engine is loading now
    mockModelStore.downloadFile.mockRejectedValueOnce(new Error('HTTP 404'));
    await expect(llm.loadModel('https://example.com/b.litertlm')).rejects.toMatchObject({ code: 'DOWNLOAD_FAILED' });
    finishNative();

    await expect(load).resolves.toBeUndefined();
    expect(llm.getModelInfo()?.path).toBe('/models/a.litertlm');
  });

  it('forgets the previous model when the load that replaces it fails', async () => {
    await llm.loadModel('/models/first.litertlm');
    expect(llm.getModelInfo()).not.toBeNull();
    // Native frees the loaded model before it loads the next one
    mockLiteRTLM.loadModel.mockRejectedValueOnce(new Error('[LiteRTLM:load:INTERNAL] no engine'));
    await expect(llm.loadModel('/models/second.litertlm')).rejects.toMatchObject({ code: 'ENGINE_INIT_FAILED' });

    expect(llm.getModelInfo()).toBeNull();
    expect(llm.getMemoryForecast()).toBeNull();
  });

  it('keeps the loaded model when a load is refused before it reaches the engine', async () => {
    await llm.loadModel('/models/first.litertlm');
    mockModelInspector.inspect.mockResolvedValueOnce({ ...mockNativeModelInfo(), modelType: 'embedding' as any });
    await expect(llm.loadModel('/models/embedder.litertlm')).rejects.toMatchObject({ code: 'MODEL_TYPE_MISMATCH' });

    expect(llm.getModelInfo()?.path).toBe('/models/first.litertlm');
  });

  it('should successfully proxy sendMessage and record memory metrics', async () => {
    const response = await llm.sendMessage("Test prompt");

    expect(response).toBe("Mock token");
    expect(mockLiteRTLM.execute).toHaveBeenCalledWith(
      [{ type: "text", text: "Test prompt" }],
      undefined,
      undefined,
    );
    expect(mockLiteRTLM.getMemoryUsage).toHaveBeenCalled();
    expect(llm.memoryTracker?.getSnapshotCount()).toBe(1); // sendMessage records one
  });

  it('should hand a chat to restore and its system prompt to native, and record memory metrics', () => {
    const history = JSON.stringify([{ role: 'user', content: 'hi' }]);
    llm.resetConversation(history, 'Be brief.');

    expect(mockLiteRTLM.resetConversation).toHaveBeenCalledWith(history, 'Be brief.', undefined, undefined);
    expect(mockLiteRTLM.getMemoryUsage).toHaveBeenCalled();
  });

  it('should hand ExecuteOptions to native from every entry point', async () => {
    const options = { maxOutputTokens: 64, responseSchema: '{}' };
    const parts = [{ type: 'text' as const, text: 'hi' }];
    const conversation = llm.createConversation();
    await llm.execute(parts, undefined, options);
    await llm.execute(parts, () => {}, options);
    await llm.executeWithEvents(parts, () => {}, options);
    await conversation.execute(parts, undefined, options);
    await conversation.executeWithEvents(parts, () => {}, options);
    expect((mockLiteRTLM.execute as jest.Mock).mock.calls.map((call) => call[2])).toEqual(Array(5).fill(options));
  });

  // Nitro throws when a method is called on anything but the native object
  it("should call native's own methods on the native object, not on the proxy", () => {
    llm.getStats();
    expect(mockLiteRTLM.getStats.mock.contexts[0]).toBe(mockLiteRTLM);
  });

  it('should type events by the channels it was created with', async () => {
    llm = createLLM({ streamChannels: [{ type: 'thinking', start: '<think>', end: '</think>' }] });
    (mockLiteRTLM.execute as jest.Mock).mockImplementationOnce(async (_parts, onToken) => {
      onToken('<think>hm</think>hi', true);
      return 'hi';
    });
    const events: string[] = [];
    await llm.executeWithEvents([{ type: 'text', text: 'x' }], (e) => events.push(`${e.type}:${e.text}`));
    expect(events).toEqual(['thinking:hm', 'token:hi', 'token:']);
  });

  it.each([
    ['sendMessageWithImage', ['hi', '/a.jpg'], { type: 'image', path: '/a.jpg' }],
    ['sendMessageWithAudio', ['hi', '/a.wav'], { type: 'audio', path: '/a.wav' }],
    ['sendMultimodalMessage', [[{ type: 'text', text: 'hi' }, { type: 'image', path: '/a.jpg' }]], { type: 'image', path: '/a.jpg' }],
  ])('should send the text and the media of %s()', async (method, args, media) => {
    await (llm as any)[method](...args);
    expect(mockLiteRTLM.execute).toHaveBeenCalledWith([{ type: 'text', text: 'hi' }, media], undefined, undefined);
  });

  it('should successfully proxy sendMessageAsync and record memory metrics when done', async () => {
    const onToken = jest.fn();
    await llm.sendMessageAsync("Async prompt", onToken);

    expect(onToken).toHaveBeenCalledWith("Mock ", false);
    expect(onToken).toHaveBeenCalledWith("token", true);
    expect(mockLiteRTLM.execute).toHaveBeenCalledWith(
      [{ type: "text", text: "Async prompt" }],
      expect.any(Function),
      undefined,
    );
    expect(mockLiteRTLM.getMemoryUsage).toHaveBeenCalled();
  });

  it('should successfully proxy sendMessageWithImageAsync and record memory metrics when done', async () => {
    const onToken = jest.fn();
    await llm.sendMessageWithImageAsync("Vision prompt", "/path/to/image.jpg", onToken);

    expect(onToken).toHaveBeenCalledWith("Mock vision ", false);
    expect(onToken).toHaveBeenCalledWith("token", true);
    expect(mockLiteRTLM.execute).toHaveBeenCalledWith(
      [
        { type: "text", text: "Vision prompt" },
        { type: "image", path: "/path/to/image.jpg" },
      ],
      expect.any(Function),
      undefined,
    );
    expect(mockLiteRTLM.getMemoryUsage).toHaveBeenCalled();
  });

  it('should successfully proxy sendMessageWithAudioAsync and record memory metrics when done', async () => {
    const onToken = jest.fn();
    await llm.sendMessageWithAudioAsync("Audio prompt", "/path/to/audio.wav", onToken);

    expect(onToken).toHaveBeenCalledWith("Mock audio ", false);
    expect(onToken).toHaveBeenCalledWith("token", true);
    expect(mockLiteRTLM.execute).toHaveBeenCalledWith(
      [
        { type: "text", text: "Audio prompt" },
        { type: "audio", path: "/path/to/audio.wav" },
      ],
      expect.any(Function),
      undefined,
    );
    expect(mockLiteRTLM.getMemoryUsage).toHaveBeenCalled();
  });

  it('should successfully access memoryTracker and getSnapshots when memory tracking is enabled', () => {
    expect(llm.memoryTracker).toBeDefined();
    expect(llm.memoryTracker?.getCapacity()).toBe(256);
  });

  it('should not initialize memoryTracker when enableMemoryTracking option is false', () => {
    const untrackedLLM = createLLM({ enableMemoryTracking: false });
    expect(untrackedLLM.memoryTracker).toBeUndefined();
  });

  it('should forward maxContextTokens and maxOutputTokens config to native loadModel', async () => {
    const config = {
      backend: 'cpu' as const,
      maxContextTokens: 8192,
      maxOutputTokens: 2048,
    };

    await llm.loadModel('/local/path/model.litertlm', config);

    expect(mockLiteRTLM.loadModel).toHaveBeenCalledWith(
      '/local/path/model.litertlm',
      config
    );
  });

  it('should forward legacy maxTokens config to native loadModel for backward compat', async () => {
    const config = {
      backend: 'cpu' as const,
      maxTokens: 512,
    };

    await llm.loadModel('/local/path/model.litertlm', config);

    expect(mockLiteRTLM.loadModel).toHaveBeenCalledWith(
      '/local/path/model.litertlm',
      config
    );
  });

  it('should forward execute call exactly to native execute', async () => {
    const parts = [
      { type: 'image' as const, path: '/path/to/image.jpg', imageBuffer: new ArrayBuffer(10) }
    ];
    await llm.execute(parts);
    expect(mockLiteRTLM.execute).toHaveBeenCalledWith(parts, undefined, undefined);
  });

  it('should strip file:// prefix from paths in execute parts before forwarding to native execute', async () => {
    const parts = [
      { type: 'image' as const, path: 'file:///path/to/image.jpg', imageBuffer: new ArrayBuffer(10) }
    ];
    await llm.execute(parts);
    expect(mockLiteRTLM.execute).toHaveBeenCalledWith([
      { type: 'image' as const, path: '/path/to/image.jpg', imageBuffer: expect.any(ArrayBuffer) }
    ], undefined, undefined);
  });

  it('should decode the percent-encoding of a file:// URI', async () => {
    await llm.execute([{ type: 'image', path: 'file:///photos/My%20caf%C3%A9.jpg' }]);
    expect(mockLiteRTLM.execute).toHaveBeenLastCalledWith([{ type: 'image', path: '/photos/My café.jpg' }], undefined, undefined);
  });

  // A lone half of a surrogate pair aborts the process in the engine's JSON parser on Android
  it.each([
    ['whole emoji', '😀 ok', '😀 ok'],
    ['an emoji cut in half', 'Paris 😀'.slice(0, 7), 'Paris \ufffd'],
    ['two halves in a row', '\ud83d\ud83d', '\ufffd\ufffd'],
    ['a lone second half', '\ude00!', '\ufffd!'],
    ['a literal backslash-u', '\\ud83d', '\\ud83d'],
  ])('should hand native well-formed JSON: %s', async (_name, sent, received) => {
    await llm.execute([toolResultPart('search', { text: sent })]);
    const part = (mockLiteRTLM.execute as jest.Mock).mock.lastCall![0][0];
    expect(JSON.parse(part.responseJson)).toEqual({ text: received });

    llm.resetConversation(JSON.stringify([{ role: 'user', content: sent }]));
    const historyJson = (mockLiteRTLM.resetConversation as jest.Mock).mock.lastCall![0];
    expect(JSON.parse(historyJson)).toEqual([{ role: 'user', content: received }]);

    const tool = { name: 'search', description: 'Search', parametersJson: JSON.stringify({ description: sent }) };
    await llm.loadModel('/models/test.litertlm', { tools: [tool] });
    const config = (mockLiteRTLM.loadModel as jest.Mock).mock.lastCall![1];
    expect(JSON.parse(config.tools[0].parametersJson)).toEqual({ description: received });
  });
});
