/**
 * Tests for the incremental stream-event parser that turns raw LiteRT-LM
 * token streams into typed token / toolCall / thinking events.
 */
import {
  createStreamEventParser,
  DEFAULT_CHANNELS,
  type StreamEvent,
} from "../core/streamEvents";

/** Run a whole stream through the parser and collect every event. */
function collect(chunks: string[]): StreamEvent[] {
  const parser = createStreamEventParser();
  const events: StreamEvent[] = [];
  for (const chunk of chunks) {
    events.push(...parser.push(chunk));
  }
  events.push(...parser.finish());
  return events;
}

/** Re-join events of one type. */
function textOf(events: StreamEvent[], type: string): string {
  return events
    .filter((e) => e.type === type)
    .map((e) => e.text)
    .join("");
}

describe("createStreamEventParser — plain streams", () => {
  it("passes plain tokens through unchanged", () => {
    const events = collect(["Hello ", "world"]);
    expect(textOf(events, "token")).toBe("Hello world");
    expect(events.filter((e) => e.type !== "token")).toHaveLength(0);
  });

  it("emits exactly one done event, last", () => {
    const events = collect(["Hi"]);
    expect(events.filter((e) => e.done)).toHaveLength(1);
    expect(events[events.length - 1]).toEqual({
      type: "token",
      text: "",
      done: true,
    });
  });

  it("does not treat a lone '<' or non-marker tags as channels", () => {
    const events = collect(["1 < 2 ", "and <b>bold</b>"]);
    expect(textOf(events, "token")).toBe("1 < 2 and <b>bold</b>");
  });
});

describe("createStreamEventParser — channel extraction", () => {
  it("splits tool-call content out of the stream", () => {
    const events = collect([
      'Sure: <tool_call>{"name":"getWeather"}</tool_call> done',
    ]);
    expect(textOf(events, "token")).toBe("Sure:  done");
    expect(textOf(events, "toolCall")).toBe('{"name":"getWeather"}');
  });

  it("splits thinking content out of the stream", () => {
    const events = collect([
      "<thinking>step 1: consider</thinking>The answer is 42.",
    ]);
    expect(textOf(events, "thinking")).toBe("step 1: consider");
    expect(textOf(events, "token")).toBe("The answer is 42.");
  });

  it("handles markers split across chunk boundaries", () => {
    const events = collect([
      "call: <tool",
      "_call>{\"a\":",
      "1}</tool_",
      "call> after",
    ]);
    expect(textOf(events, "token")).toBe("call:  after");
    expect(textOf(events, "toolCall")).toBe('{"a":1}');
  });

  it("handles one-character-at-a-time streaming", () => {
    const raw = "x<tool_call>y</tool_call>z";
    const events = collect(raw.split(""));
    expect(textOf(events, "token")).toBe("xz");
    expect(textOf(events, "toolCall")).toBe("y");
  });

  it("handles multiple channels interleaved in one stream", () => {
    const events = collect([
      "<thinking>hm</thinking>a<tool_call>t1</tool_call>b<tool_call>t2</tool_call>",
    ]);
    expect(textOf(events, "thinking")).toBe("hm");
    expect(textOf(events, "token")).toBe("ab");
    expect(textOf(events, "toolCall")).toBe("t1t2");
  });

  it("flushes an unterminated channel as channel content on finish", () => {
    const events = collect(["<tool_call>{\"partial\":true}"]);
    expect(textOf(events, "toolCall")).toBe('{"partial":true}');
    expect(events[events.length - 1]!.done).toBe(true);
  });

  it("gives back a reply's end that only looks like the start of a marker", () => {
    expect(textOf(collect(["a ", "<tool"]), "token")).toBe("a <tool");
  });

  it("does not emit held-back partial markers as text mid-stream", () => {
    const parser = createStreamEventParser();
    const first = parser.push("text <tool");
    // "<tool" could become "<tool_call>" — must not leak into token text yet
    expect(first.map((e) => e.text).join("")).toBe("text ");
    const rest = [...parser.push("box>"), ...parser.finish()];
    // "<toolbox>" was not a marker after all — text is preserved
    expect(rest.map((e) => e.text).join("")).toBe("<toolbox>");
  });
});

describe("createStreamEventParser — adversarial inputs", () => {
  it("treats nested start markers inside a channel as channel content", () => {
    const events = collect([
      "<tool_call>a<thinking>b</thinking>c</tool_call>ok",
    ]);
    // Inside tool_call only </tool_call> matters; thinking markers are content.
    expect(textOf(events, "toolCall")).toBe("a<thinking>b</thinking>c");
    expect(textOf(events, "thinking")).toBe("");
    expect(textOf(events, "token")).toBe("ok");
  });

  it("handles an empty channel without emitting spurious events", () => {
    const events = collect(["before<tool_call></tool_call>after"]);
    expect(textOf(events, "toolCall")).toBe("");
    expect(textOf(events, "token")).toBe("beforeafter");
    expect(events.filter((e) => e.type === "toolCall")).toHaveLength(0);
  });

  it("holds back a partial END marker inside a channel across chunks", () => {
    const parser = createStreamEventParser();
    const events: StreamEvent[] = [];
    events.push(...parser.push("<tool_call>{\"x\":1}</tool_"));
    // "</tool_" could complete to "</tool_call>" — must not leak into toolCall text
    expect(textOf(events, "toolCall")).toBe('{"x":1}');
    events.push(...parser.push("call>done"));
    events.push(...parser.finish());
    expect(textOf(events, "toolCall")).toBe('{"x":1}');
    expect(textOf(events, "token")).toBe("done");
  });

  it("keeps a marker-lookalike that never completes inside channel content", () => {
    const events = collect(["<thinking>a </thin", "ker> b</thinking>c"]);
    expect(textOf(events, "thinking")).toBe("a </thinker> b");
    expect(textOf(events, "token")).toBe("c");
  });

  it("flushes an unterminated thinking channel started in the last chunk", () => {
    const events = collect(["answer<thinking>never closed"]);
    expect(textOf(events, "token")).toBe("answer");
    expect(textOf(events, "thinking")).toBe("never closed");
    expect(events[events.length - 1]!.done).toBe(true);
  });

  it("handles back-to-back channels with no plain text between them", () => {
    const events = collect([
      "<thinking>t</thinking><tool_call>c</tool_call>",
    ]);
    expect(textOf(events, "thinking")).toBe("t");
    expect(textOf(events, "toolCall")).toBe("c");
    expect(textOf(events, "token")).toBe("");
  });
});

describe("createStreamEventParser — custom channels", () => {
  it("supports custom marker definitions", () => {
    const parser = createStreamEventParser([
      { type: "thinking", start: "<start_of_thought>", end: "<end_of_thought>" },
    ]);
    const events = [
      ...parser.push("<start_of_thought>deep<end_of_thought>shallow"),
      ...parser.finish(),
    ];
    expect(textOf(events, "thinking")).toBe("deep");
    expect(textOf(events, "token")).toBe("shallow");
  });

  it("exports sane defaults", () => {
    expect(DEFAULT_CHANNELS.map((c) => c.type).sort()).toEqual([
      "thinking",
      "toolCall",
    ]);
  });

  it("ignores pushes after finish", () => {
    const parser = createStreamEventParser();
    parser.push("a");
    parser.finish();
    expect(parser.push("b")).toEqual([]);
    expect(parser.finish()).toEqual([]);
  });
});
