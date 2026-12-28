import { createLLM } from '../modelFactory';
import { mockLiteRTLM } from '../__mocks__/react-native-nitro-modules';

const mockGetHistory = mockLiteRTLM.getHistory as jest.Mock;
const mockExecute = mockLiteRTLM.execute as jest.Mock;

describe('multi-conversation manager', () => {
  let llm: ReturnType<typeof createLLM>;

  beforeEach(() => {
    jest.clearAllMocks();
    mockGetHistory.mockReturnValue([]);
    llm = createLLM();
  });

  it('does not touch resetConversation when no conversations are created', async () => {
    await llm.execute([{ type: 'text', text: 'hi' }]);
    expect(mockLiteRTLM.resetConversation).not.toHaveBeenCalled();
  });

  it('activates a conversation on first execute (empty transcript, no seed)', async () => {
    const conv = llm.createConversation();
    await conv.execute([{ type: 'text', text: 'hi' }]);

    expect(mockLiteRTLM.resetConversation).toHaveBeenCalledTimes(1);
    expect(mockLiteRTLM.resetConversation).toHaveBeenCalledWith(undefined, undefined, undefined, undefined);
    expect(mockLiteRTLM.execute).toHaveBeenCalledTimes(1);
  });

  it('passes the per-conversation systemPrompt override on switch', async () => {
    const conv = llm.createConversation({ systemPrompt: 'You are pirate.' });
    await conv.execute([{ type: 'text', text: 'hi' }]);

    expect(mockLiteRTLM.resetConversation).toHaveBeenCalledWith(undefined, 'You are pirate.', undefined, undefined);
  });

  it('passes the per-conversation speculative decoding switch', async () => {
    const conv = llm.createConversation({ speculativeDecoding: true });
    await conv.execute([{ type: 'text', text: 'hi' }]);

    expect(mockLiteRTLM.resetConversation).toHaveBeenCalledWith(undefined, undefined, undefined, 'on');
  });

  it('passes speculative decoding through a manual resetConversation()', () => {
    llm.resetConversation(undefined, 'Be brief.', true);
    expect(mockLiteRTLM.resetConversation).toHaveBeenLastCalledWith(undefined, 'Be brief.', undefined, 'on');
  });

  it('passes a speculative-decoding mode as the mode, not the boolean', async () => {
    const conv = llm.createConversation({ speculativeDecoding: 'adaptive' });
    await conv.execute([{ type: 'text', text: 'hi' }]);
    expect(mockLiteRTLM.resetConversation).toHaveBeenLastCalledWith(undefined, undefined, undefined, 'adaptive');

    llm.resetConversation(undefined, undefined, undefined, 'off');
    expect(mockLiteRTLM.resetConversation).toHaveBeenLastCalledWith(undefined, undefined, undefined, 'off');
  });

  it('drops an on/adaptive mode for a loaded bundle without a drafter, but keeps off', async () => {
    const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    await llm.loadModel('/m/plain.litertlm', { backend: 'cpu' }); // the mock bundle declares no drafter
    const conv = llm.createConversation({ speculativeDecoding: 'adaptive' });
    await conv.execute([{ type: 'text', text: 'hi' }]);
    expect(mockLiteRTLM.resetConversation).toHaveBeenLastCalledWith(undefined, undefined, undefined, undefined);
    expect(warn.mock.calls.some((c) => String(c[0]).includes('no multi-token-prediction drafter'))).toBe(true);

    llm.resetConversation(undefined, undefined, undefined, 'off');
    expect(mockLiteRTLM.resetConversation).toHaveBeenLastCalledWith(undefined, undefined, undefined, 'off');
    warn.mockRestore();
  });

  it('does not reset again for consecutive executes on the same conversation', async () => {
    const conv = llm.createConversation();
    await conv.execute([{ type: 'text', text: 'one' }]);
    await conv.execute([{ type: 'text', text: 'two' }]);

    expect(mockLiteRTLM.resetConversation).toHaveBeenCalledTimes(1);
    expect(mockLiteRTLM.execute).toHaveBeenCalledTimes(2);
  });

  it('replays the saved transcript when switching back to a conversation', async () => {
    const historyA = [
      { role: 'user', content: 'question A' },
      { role: 'model', content: 'answer A' },
    ];
    const convA = llm.createConversation();
    const convB = llm.createConversation();

    await convA.execute([{ type: 'text', text: 'question A' }]);

    // Switching to B snapshots A's native history…
    mockGetHistory.mockReturnValueOnce(historyA);
    await convB.execute([{ type: 'text', text: 'question B' }]);
    expect(mockLiteRTLM.resetConversation).toHaveBeenLastCalledWith(undefined, undefined, undefined, undefined);

    // …and switching back to A replays that snapshot.
    mockGetHistory.mockReturnValueOnce([
      { role: 'user', content: 'question B' },
    ]);
    await convA.execute([{ type: 'text', text: 'follow-up A' }]);
    expect(mockLiteRTLM.resetConversation).toHaveBeenLastCalledWith(
      JSON.stringify(historyA),
      undefined,
      undefined,
      undefined,
    );
  });

  it('treats top-level execute as the default conversation once handles exist', async () => {
    const conv = llm.createConversation();
    await conv.execute([{ type: 'text', text: 'in conversation' }]);

    mockGetHistory.mockReturnValueOnce([
      { role: 'user', content: 'in conversation' },
    ]);
    await llm.execute([{ type: 'text', text: 'top level' }]);

    // Default conversation had no prior transcript → plain reset.
    expect(mockLiteRTLM.resetConversation).toHaveBeenLastCalledWith(undefined, undefined, undefined, undefined);
    expect(mockLiteRTLM.execute).toHaveBeenCalledTimes(2);
  });

  it('getHistory returns the live native history when active, snapshot otherwise', async () => {
    const historyA = [{ role: 'user', content: 'a' }];
    const convA = llm.createConversation();
    const convB = llm.createConversation();

    await convA.execute([{ type: 'text', text: 'a' }]);
    mockGetHistory.mockReturnValue(historyA);
    expect(convA.getHistory()).toEqual(historyA); // live

    await convB.execute([{ type: 'text', text: 'b' }]);
    mockGetHistory.mockReturnValue([]);
    expect(convA.getHistory()).toEqual(historyA); // snapshot survives the switch
  });

  it("llm.getHistory() stays the default conversation's while a handle holds the context", async () => {
    const main = [{ role: 'user', content: 'main question' }];
    const side = [{ role: 'user', content: 'side question' }];
    const conv = llm.createConversation();
    mockGetHistory.mockReturnValue(main);
    await conv.execute([{ type: 'text', text: 'side question' }]);
    mockGetHistory.mockReturnValue(side);

    expect(conv.getHistory()).toEqual(side);
    expect(llm.getHistory()).toEqual(main);
  });

  it('release() hands the context back to the default conversation and rejects further use', async () => {
    const conv = llm.createConversation();
    await conv.execute([{ type: 'text', text: 'hi' }]);

    await conv.release();
    // Releasing the active conversation switches back to default.
    expect(mockLiteRTLM.resetConversation).toHaveBeenCalledTimes(2);

    await expect(conv.execute([{ type: 'text', text: 'again' }])).rejects.toThrow(
      /has been released/,
    );
    expect(() => conv.getHistory()).toThrow(/has been released/);
  });

  it('serializes interleaved executes so switches never overlap generations', async () => {
    const order: string[] = [];
    mockExecute.mockImplementation(async (parts: Array<{ text?: string }>) => {
      order.push(parts[0]?.text ?? '');
      return 'ok';
    });

    const convA = llm.createConversation();
    const convB = llm.createConversation();
    await Promise.all([
      convA.execute([{ type: 'text', text: '1-A' }]),
      convB.execute([{ type: 'text', text: '2-B' }]),
      convA.execute([{ type: 'text', text: '3-A' }]),
    ]);

    expect(order).toEqual(['1-A', '2-B', '3-A']);
    // Three switches: →A, →B, →A (no dedup possible with interleaving).
    expect(mockLiteRTLM.resetConversation).toHaveBeenCalledTimes(3);
  });

  it("a load forgets the last model's saved transcripts and the active conversation", async () => {
    const saved = llm.createConversation();
    const active = llm.createConversation();
    await saved.execute([{ type: 'text', text: 'hi' }]);
    mockGetHistory.mockReturnValue([{ role: 'user', content: 'hi' }]);
    await active.execute([{ type: 'text', text: 'hello' }]);

    await llm.loadModel('https://example.com/model.litertlm');

    mockGetHistory.mockReturnValue([]);
    for (const conv of [active, saved]) {
      mockLiteRTLM.resetConversation.mockClear();
      await conv.execute([{ type: 'text', text: 'after reload' }]);
      expect(mockLiteRTLM.resetConversation).toHaveBeenCalledWith(undefined, undefined, undefined, undefined);
    }
  });

  it('release() waits for the message that is generating', async () => {
    const conv = llm.createConversation();
    let finish!: (reply: string) => void;
    mockExecute.mockImplementationOnce(() => new Promise((resolve) => { finish = resolve; }));
    const reply = conv.execute([{ type: 'text', text: 'hi' }]);
    await new Promise((resolve) => setTimeout(resolve, 0));

    mockLiteRTLM.resetConversation.mockClear();
    const released = conv.release();
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(mockLiteRTLM.resetConversation).not.toHaveBeenCalled();
    finish('hello');
    await expect(reply).resolves.toBe('hello');
    await released;
    expect(mockLiteRTLM.resetConversation).toHaveBeenCalledTimes(1);
  });

  it.each(['loadModel', 'unload'] as const)(
    "%s() ends the model's conversations when it starts: a release() meanwhile replays nothing",
    async (replacing) => {
      const conv = llm.createConversation();
      mockGetHistory.mockReturnValue([{ role: 'user', content: 'My name is Ada.' }]);
      await conv.execute([{ type: 'text', text: 'hi' }]);

      let finish!: () => void;
      const native = mockLiteRTLM[replacing] as jest.Mock;
      native.mockImplementationOnce(() => new Promise<void>((resolve) => { finish = resolve; }));
      const replaced =
        replacing === 'loadModel' ? llm.loadModel('/m/next.litertlm', { backend: 'cpu' }) : llm.unload();
      await new Promise((resolve) => setTimeout(resolve, 0));
      expect(native).toHaveBeenCalled();

      mockLiteRTLM.resetConversation.mockClear();
      await conv.release();
      finish();
      await replaced;
      expect(mockLiteRTLM.resetConversation).not.toHaveBeenCalled();
    },
  );

  describe('manual resets', () => {
    const mockReset = mockLiteRTLM.resetConversation as jest.Mock;

    it('a manual reset keeps the turns of the conversation that held the context', async () => {
      const turns = [
        { role: 'user', content: 'question' },
        { role: 'model', content: 'answer' },
      ];
      const conv = llm.createConversation();
      await conv.execute([{ type: 'text', text: 'question' }]);

      mockGetHistory.mockReturnValue(turns);
      llm.resetConversation(); // the default conversation takes the context
      mockGetHistory.mockReturnValue([]);
      expect(conv.getHistory()).toEqual(turns);

      await conv.execute([{ type: 'text', text: 'follow-up' }]);
      expect(mockReset).toHaveBeenLastCalledWith(JSON.stringify(turns), undefined, undefined, undefined);
    });

    it('switching back to the default conversation keeps the options of its last manual reset', async () => {
      llm.resetConversation(undefined, 'You are a pirate.', true);
      const conv = llm.createConversation();
      await conv.execute([{ type: 'text', text: 'in conversation' }]);

      await llm.execute([{ type: 'text', text: 'top level' }]);
      expect(mockReset).toHaveBeenLastCalledWith(undefined, 'You are a pirate.', undefined, 'on');
    });

    it("a load forgets the default conversation's reset options", async () => {
      llm.resetConversation(undefined, 'You are a pirate.');
      await llm.loadModel('https://example.com/model.litertlm');
      const conv = llm.createConversation();
      await conv.execute([{ type: 'text', text: 'in conversation' }]);

      await llm.execute([{ type: 'text', text: 'top level' }]);
      expect(mockReset).toHaveBeenLastCalledWith(undefined, undefined, undefined, undefined);
    });
  });
  describe('a message the engine failed', () => {
    const turns = [
      { role: 'user', content: 'My name is Ada.' },
      { role: 'model', content: 'Hello, Ada.' },
    ];
    const failed = () => Promise.reject(new Error('[LiteRTLM:execute:INTERNAL] Task failed with state: 5'));

    it('replays its turns into a fresh conversation on the next message', async () => {
      mockExecute.mockImplementationOnce(failed);
      mockGetHistory.mockReturnValue(turns);
      await expect(llm.execute([{ type: 'text', text: 'hi' }])).rejects.toMatchObject({ code: 'INFERENCE_FAILED' });
      expect(mockLiteRTLM.resetConversation).not.toHaveBeenCalled();

      await llm.execute([{ type: 'text', text: 'What is my name?' }]);
      expect(mockLiteRTLM.resetConversation).toHaveBeenCalledTimes(1);
      expect(mockLiteRTLM.resetConversation).toHaveBeenLastCalledWith(
        JSON.stringify(turns),
        undefined,
        undefined,
        undefined,
      );
      // …and only once: the replayed conversation holds the context again
      await llm.execute([{ type: 'text', text: 'again' }]);
      expect(mockLiteRTLM.resetConversation).toHaveBeenCalledTimes(1);
    });

    it('replays a conversation handle with its own options', async () => {
      const conv = llm.createConversation({ systemPrompt: 'Be brief.' });
      await conv.execute([{ type: 'text', text: 'hi' }]);
      mockExecute.mockImplementationOnce(failed);
      mockGetHistory.mockReturnValue(turns);
      await expect(conv.execute([{ type: 'text', text: 'more' }])).rejects.toMatchObject({ code: 'INFERENCE_FAILED' });

      await conv.execute([{ type: 'text', text: 'next' }]);
      expect(mockLiteRTLM.resetConversation).toHaveBeenLastCalledWith(
        JSON.stringify(turns),
        'Be brief.',
        undefined,
        undefined,
      );
    });

    it('needs no replay after a cancelled message', async () => {
      mockExecute.mockImplementationOnce(() =>
        Promise.reject(new Error('[LiteRTLM:execute:CANCELLED] cancelled')),
      );
      await expect(llm.execute([{ type: 'text', text: 'hi' }])).rejects.toMatchObject({
        code: 'INFERENCE_CANCELLED',
      });
      await llm.execute([{ type: 'text', text: 'next' }]);
      expect(mockLiteRTLM.resetConversation).not.toHaveBeenCalled();
    });

    it('needs no replay after a message native rejected before the engine saw it', async () => {
      mockExecute.mockImplementationOnce(() =>
        Promise.reject(new Error('[LiteRTLM:execute:NOT_FOUND:INVALID_INPUT] Image file not found: /nope.jpg')),
      );
      await expect(
        llm.execute([{ type: 'image', path: '/nope.jpg' }]),
      ).rejects.toMatchObject({ code: 'INVALID_INPUT' });
      await llm.execute([{ type: 'text', text: 'next' }]);
      expect(mockLiteRTLM.resetConversation).not.toHaveBeenCalled();
    });

    it.each([
      'Not enough space left in the context window for the input',
      'Max number of tokens reached, the context window is full.',
    ])('needs no replay after "%s"', async (message) => {
      mockExecute.mockImplementationOnce(() =>
        Promise.reject(new Error(`[LiteRTLM:execute:RESOURCE_EXHAUSTED] ${message}`)),
      );
      await expect(llm.execute([{ type: 'text', text: 'more' }])).rejects.toMatchObject({ code: 'CONTEXT_FULL' });
      await llm.execute([{ type: 'text', text: 'next' }]);
      expect(mockLiteRTLM.resetConversation).not.toHaveBeenCalled();
    });

    it('a failure the engine returned synchronously is handled the same way', async () => {
      mockExecute.mockImplementationOnce(() => {
        throw new Error('[LiteRTLM:execute:INTERNAL] Task failed with state: 7');
      });
      mockGetHistory.mockReturnValue(turns);
      await expect(llm.execute([{ type: 'text', text: 'hi' }])).rejects.toMatchObject({
        code: 'INFERENCE_FAILED',
      });
      await llm.execute([{ type: 'text', text: 'next' }]);
      expect(mockLiteRTLM.resetConversation).toHaveBeenLastCalledWith(
        JSON.stringify(turns),
        undefined,
        undefined,
        undefined,
      );
    });
  });
});
