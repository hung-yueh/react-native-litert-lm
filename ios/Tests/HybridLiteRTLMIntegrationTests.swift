import XCTest
import NitroModules
import CLiteRTLM
@testable import LiteRTLM

/// Integration smoke tests that run REAL inference in the simulator.
///
/// Skipped (cleanly, via XCTSkip) unless a `.litertlm` model path is provided:
///
///   xcodebuild test -workspace LLMTest.xcworkspace \
///     -scheme react-native-litert-lm-Unit-Tests -sdk iphonesimulator \
///     -destination 'platform=iOS Simulator,name=iPhone 17' \
///     TEST_RUNNER_LITERTLM_TEST_MODEL=$HOME/.litert-models/gemma-4-E2B-it.litertlm
///
/// Written for Gemma 4 E2B (text mode); other text `.litertlm` bundles should
/// pass everything except the instruction-following assertions.
///
/// These exercise the v0.15 surfaces end-to-end: the opaque stream-chunk
/// callback, the system-prompt content payload, LLGuidance constrained
/// decoding, per-message generation controls, and transcript replay.
final class HybridLiteRTLMIntegrationTests: XCTestCase {

    // MARK: - Shared engine (loaded once for the whole suite)

    static var sharedBridge: HybridLiteRTLM?
    static var loadError: Error?

    static var modelPath: String? {
        guard let path = ProcessInfo.processInfo.environment["LITERTLM_TEST_MODEL"],
              FileManager.default.fileExists(atPath: path) else { return nil }
        return path
    }

    /// Backend for the shared engine: `LITERTLM_TEST_BACKEND=gpu` (pass it as
    /// `TEST_RUNNER_LITERTLM_TEST_BACKEND=gpu` to xcodebuild); default CPU.
    static var testBackend: Backend {
        ProcessInfo.processInfo.environment["LITERTLM_TEST_BACKEND"] == "gpu" ? .gpu : .cpu
    }

    /// Greedy sampling + tiny output budget: deterministic and fast on CPU.
    static func makeConfig(
        systemPrompt: String? = nil,
        tools: [ToolDefinition]? = nil,
        multimodal: Bool? = false,
        chatTemplate: String? = nil,
        maxVisionTokensPerImage: Double? = nil,
        gpu: GpuOptions? = nil,
        backend: Backend? = nil,
        exactStats: Bool? = nil,
        maxContextTokens: Double = 2048,
        singleThreadedExecution: Bool? = nil,
        speculativeDecodingMode: SpeculativeDecodingMode? = nil
    ) -> LLMConfig {
        LLMConfig(
            systemPrompt: systemPrompt,
            backend: backend ?? testBackend,
            maxContextTokens: maxContextTokens,
            maxOutputTokens: 64,
            maxTokens: nil,
            temperature: 0.0,
            topK: 1,
            topP: 1.0,
            multimodal: multimodal,
            tools: tools,
            enableSpeculativeDecoding: nil,
            speculativeDecodingMode: speculativeDecodingMode,
            chatTemplate: chatTemplate,
            enableStructuredOutput: true,
            thinking: ThinkingOptions(enabled: false, tokenBudget: nil),
            numThreads: nil,
            maxVisionTokensPerImage: maxVisionTokensPerImage,
            gpu: gpu,
            singleThreadedExecution: singleThreadedExecution,
            prefillChunkSize: nil,
            activationDataType: nil,
            loraPath: nil,
            audioLoraPath: nil,
            loraRank: nil,
            streamToolCalls: nil,
            toolCallChannelName: nil,
            forceLoad: true,
            exactStats: exactStats
        )
    }

    static func makeOptions(
        maxOutputTokens: Double? = nil,
        responseSchema: String? = nil,
        responseRegex: String? = nil,
        repetitionPenalty: Double? = nil,
        noRepeatNgramSize: Double? = nil,
        suppressTokens: [Double]? = nil,
        thinking: ThinkingOptions? = nil
    ) -> ExecuteOptions {
        ExecuteOptions(
            maxOutputTokens: maxOutputTokens,
            visualTokenBudget: nil,
            responseSchema: responseSchema,
            responseRegex: responseRegex,
            repetitionPenalty: repetitionPenalty,
            presencePenalty: nil,
            frequencyPenalty: nil,
            penaltyWindowSize: nil,
            noRepeatNgramSize: noRepeatNgramSize,
            noRepeatNgramWindowSize: nil,
            suppressTokens: suppressTokens,
            thinking: thinking
        )
    }

    func ensureLoaded() async throws -> HybridLiteRTLM {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL to a .litertlm path")
        }
        if let error = Self.loadError { throw error }
        if let bridge = Self.sharedBridge { return bridge }
        let bridge = HybridLiteRTLM()
        do {
            // The default most apps load with: no exactStats, so no benchmark mode.
            _ = try await bridge.loadModel(modelPath: path, config: Self.makeConfig()).await()
        } catch {
            Self.loadError = error
            throw error
        }
        Self.sharedBridge = bridge
        return bridge
    }

    private func textPart(_ text: String) -> MultimodalPart {
        MultimodalPart(type: .text, text: text, path: nil, imageBuffer: nil, audioBuffer: nil, name: nil, responseJson: nil)
    }

    private func run(
        _ bridge: HybridLiteRTLM,
        _ prompt: String,
        options: ExecuteOptions? = nil,
        onToken: ((String, Bool) -> Void)? = nil
    ) async throws -> String {
        try await bridge.execute(
            parts: [textPart(prompt)],
            onToken: onToken,
            options: options
        ).await()
    }

    // MARK: - Tests (alphabetical order = execution order)

    /// Throughput baseline for engine bumps — reported, not gated. One warm-up
    /// plus three measured runs of a fixed prompt under greedy sampling. TTFT
    /// is each message's own; decode tok/s and the token count come from the
    /// engine (exactStats, getStats()), so this loads an engine of its own: the
    /// shared one stays in the default. Sorts first, before the shared engine
    /// loads, and frees its own before the next test.
    func test0_BenchmarkDecodeThroughput() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        let bridge = HybridLiteRTLM()
        defer { try? bridge.close() }
        let loadStart = Date()
        _ = try await bridge.loadModel(modelPath: path, config: Self.makeConfig(exactStats: true)).await()
        let loadSeconds = Date().timeIntervalSince(loadStart)

        let prompt = "Write a detailed paragraph about the history of the bicycle."
        var ttfts: [Double] = []
        var rates: [Double] = []
        for run in 0..<4 {
            try bridge.resetConversation(historyJson: nil, systemPrompt: nil)
            _ = try await self.run(bridge, prompt,
                                   options: Self.makeOptions(maxOutputTokens: 128)) { _, _ in }
            let stats = try bridge.getStats()
            print(String(format: "[bench] run %d: ttft=%.0fms decode=%.2f tok/s completion=%.0f tok",
                         run, stats.timeToFirstToken, stats.tokensPerSecond, stats.completionTokens))
            if run == 0 { continue } // warm-up
            ttfts.append(stats.timeToFirstToken)
            rates.append(stats.tokensPerSecond)
        }
        func median(_ xs: [Double]) -> Double { xs.sorted()[xs.count / 2] }
        print(String(format: "[bench] SUMMARY backend=%@ load=%.1fs median_ttft=%.0fms median_decode=%.2f tok/s",
                     bridge.backend.stringValue, loadSeconds, median(ttfts), median(rates)))
        XCTAssertGreaterThan(median(rates), 0, "engine reported no decode throughput")
    }

    /// v0.15 stream-chunk callback: tokens arrive incrementally and terminate.
    func test1_StreamingDeliversTokensAndCompletes() async throws {
        let bridge = try await ensureLoaded()
        try bridge.resetConversation(historyJson: nil, systemPrompt: nil)

        var tokens: [String] = []
        var doneCount = 0
        let response = try await run(
            bridge,
            "Reply with a short greeting.",
            options: Self.makeOptions(maxOutputTokens: 32)
        ) { token, done in
            tokens.append(token)
            if done { doneCount += 1 }
        }

        XCTAssertFalse(response.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
                       "streamed generation returned an empty response")
        XCTAssertEqual(doneCount, 1, "stream must complete exactly once")
        XCTAssertGreaterThan(tokens.count, 1, "expected incremental tokens, got \(tokens.count)")
        // Milliseconds, as documented and as Android reports (0.8.0 gave seconds).
        let stats = try bridge.getStats()
        XCTAssertGreaterThan(stats.totalTime, 50, "totalTime should be in milliseconds: \(stats.totalTime)")
        XCTAssertGreaterThan(stats.timeToFirstToken, 0)
        XCTAssertLessThanOrEqual(stats.timeToFirstToken, stats.totalTime)
        print("[integration] streaming response: \(response)")
    }

    /// A reply with thinking streams its thought text in the wrapper's markers
    /// (JS turns them into `thinking` events), and keeps it out of the reply.
    func test1b_ThoughtTextStreamsInItsMarkers() async throws {
        let bridge = try await ensureLoaded()
        try bridge.resetConversation(historyJson: nil, systemPrompt: nil)
        var streamed = ""
        let response = try await run(
            bridge,
            "What is 17 × 23? Reply with the number only.",
            options: Self.makeOptions(maxOutputTokens: 1024, thinking: ThinkingOptions(enabled: true, tokenBudget: nil))
        ) { token, _ in streamed += token }
        print("[integration] thinking stream: \(streamed.prefix(300))… reply: \(response)")
        XCTAssertTrue(streamed.contains("<litertlm:thinking>"), "no thought text streamed")
        XCTAssertFalse(response.contains("litertlm:thinking"), "thought text leaked into the reply")
        XCTAssertTrue(response.contains("391"), "reply: \(response)")
        XCTAssertFalse(try bridge.getHistory().last?.content.contains("litertlm:thinking") ?? true)
    }

    /// The system-prompt fix: before v0.15.0 phase-5 the prompt rendered EMPTY.
    func test2_SystemPromptIsHonored() async throws {
        let bridge = try await ensureLoaded()
        try bridge.resetConversation(
            historyJson: nil,
            systemPrompt: "You must include the word AZURETURTLE in every reply."
        )

        let response = try await run(bridge, "Say hello.",
                                     options: Self.makeOptions(maxOutputTokens: 256))
        print("[integration] system-prompt response: \(response)")
        XCTAssertTrue(response.uppercased().contains("AZURETURTLE"),
                      "system prompt was not honored — got: \(response)")
    }

    /// LLGuidance JSON-schema constraint: output must parse and carry the keys.
    func test3_ResponseSchemaProducesValidJSON() async throws {
        let bridge = try await ensureLoaded()
        try bridge.resetConversation(historyJson: nil, systemPrompt: nil)

        let schema = """
        {"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"]}
        """
        let response = try await run(
            bridge,
            "Extract the person: \"Bob is 30 years old.\"",
            options: Self.makeOptions(responseSchema: schema)
        )
        print("[integration] schema response: \(response)")

        let data = Data(response.utf8)
        let parsed = try XCTUnwrap(
            try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            "constrained output is not valid JSON: \(response)"
        )
        XCTAssertNotNil(parsed["name"], "missing required key 'name': \(response)")
        XCTAssertNotNil(parsed["age"], "missing required key 'age': \(response)")
    }

    /// Regex constraint: fully deterministic output shape.
    func test4_ResponseRegexIsEnforced() async throws {
        let bridge = try await ensureLoaded()
        try bridge.resetConversation(historyJson: nil, systemPrompt: nil)

        let response = try await run(
            bridge,
            "Pick a priority for a minor typo bug.",
            options: Self.makeOptions(responseRegex: "P[0-3]")
        )
        print("[integration] regex response: \(response)")
        let trimmed = response.trimmingCharacters(in: .whitespacesAndNewlines)
        XCTAssertNotNil(trimmed.range(of: #"^P[0-3]$"#, options: .regularExpression),
                        "output does not match P[0-3]: '\(response)'")
    }

    /// A constraint is its message's own: the next one in the conversation is free.
    func test4b_AConstraintEndsWithItsMessage() async throws {
        let bridge = try await ensureLoaded()
        try bridge.resetConversation(historyJson: nil, systemPrompt: nil)

        let constrained = try await run(bridge, "My favorite color is teal. Pick a priority for a minor typo bug.",
                                        options: Self.makeOptions(responseRegex: "P[0-3]"))
        XCTAssertNotNil(constrained.range(of: #"^P[0-3]$"#, options: .regularExpression), "got: \(constrained)")

        let free = try await run(bridge, "What is my favorite color? Answer in one short sentence.")
        print("[integration] after a regex: \(constrained) | \(free)")
        XCTAssertTrue(free.lowercased().contains("teal"), "still constrained, or the turn is lost: \(free)")
    }

    /// Transcript replay (the createConversation switching primitive).
    func test5_TranscriptReplayRecallsSeededFacts() async throws {
        let bridge = try await ensureLoaded()
        let transcript = """
        [{"role":"user","content":"My lucky number is 47. Acknowledge briefly."},
         {"role":"model","content":"Understood — your lucky number is 47."}]
        """
        try bridge.resetConversation(historyJson: transcript, systemPrompt: nil)

        // getHistory must mirror the seeded transcript immediately.
        let history = try bridge.getHistory()
        XCTAssertEqual(history.count, 2)
        XCTAssertEqual(history.first?.role, .user)

        let response = try await run(
            bridge,
            "What is my lucky number? Reply with just the number.",
            options: Self.makeOptions(maxOutputTokens: 16)
        )
        print("[integration] replay response: \(response)")
        XCTAssertTrue(response.contains("47"),
                      "replayed context was not used — got: \(response)")
    }

    /// Per-message generation controls must not break generation.
    func test6_GenerationControlsSmoke() async throws {
        let bridge = try await ensureLoaded()
        try bridge.resetConversation(historyJson: nil, systemPrompt: nil)

        // Includes suppressTokens + thinking (both platforms since LiteRT-LM 0.17.0).
        let response = try await run(
            bridge,
            "Describe the moon in one sentence.",
            options: Self.makeOptions(
                maxOutputTokens: 48,
                repetitionPenalty: 1.2,
                noRepeatNgramSize: 3,
                suppressTokens: [128010],
                thinking: ThinkingOptions(enabled: false, tokenBudget: 0)
            )
        )
        print("[integration] controls response: \(response)")
        XCTAssertFalse(response.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
    }

    /// Tool calls must reach the JS-visible stream as `<tool_call>{json}</tool_call>`
    /// markers (the executeWithEvents protocol) — never as raw message JSON.
    func test7_ToolCallStreamsAsMarkers() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        // Free the suite's shared engine so two models never sit in memory.
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil
        let weatherTool = ToolDefinition(
            name: "get_current_weather",
            description: "Get the current weather for a location.",
            parametersJson: """
            {"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}
            """
        )
        let bridge = HybridLiteRTLM()
        defer { try? bridge.close() }
        _ = try await bridge.loadModel(
            modelPath: path,
            config: Self.makeConfig(tools: [weatherTool])
        ).await()

        var rawTokens: [String] = []
        let response = try await run(
            bridge,
            "What is the weather in Paris right now? Use the tool.",
            options: Self.makeOptions(maxOutputTokens: 96)
        ) { token, _ in
            rawTokens.append(token)
        }

        print("[integration][5b] tool-call streamed tokens: \(rawTokens)")
        print("[integration][5b] tool-call final response: \(response)")
        let joined = rawTokens.joined()
        XCTAssertTrue(joined.contains("<tool_call>") || response.contains("<tool_call>"),
                      "tool call did not reach the stream as a marker — got: \(response)")
        XCTAssertFalse(joined.contains("\"tool_calls\"") || response.contains("\"tool_calls\""),
                       "raw message JSON leaked into the token stream: \(response)")

        // The marker payload must be the documented {name, arguments} JSON shape.
        if let start = response.range(of: "<tool_call>"),
           let end = response.range(of: "</tool_call>") {
            let payload = String(response[start.upperBound..<end.lowerBound])
            let parsed = try XCTUnwrap(
                try? JSONSerialization.jsonObject(with: Data(payload.utf8)) as? [String: Any],
                "marker payload is not valid JSON: \(payload)"
            )
            XCTAssertEqual(parsed["name"] as? String, "get_current_weather")
            XCTAssertNotNil(parsed["arguments"], "marker payload missing 'arguments'")
        } else {
            XCTFail("no complete <tool_call>…</tool_call> pair in response: \(response)")
        }
    }

    /// The agent loop: the model calls a tool, the app answers with a tool
    /// result, and the reply uses it. The exchange lands in getHistory() as
    /// structured turns and survives a replay into a new conversation.
    func test8_ToolResultRoundTrip() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        // Free the suite's shared engine so two models never sit in memory.
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil
        let weatherTool = ToolDefinition(
            name: "get_current_weather",
            description: "Get the current weather for a location.",
            parametersJson: """
            {"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}
            """
        )
        let bridge = HybridLiteRTLM()
        defer { try? bridge.close() }
        _ = try await bridge.loadModel(modelPath: path, config: Self.makeConfig(tools: [weatherTool])).await()

        let call = try await run(bridge, "What is the weather in Paris right now? Use the tool.",
                                 options: Self.makeOptions(maxOutputTokens: 96))
        print("[integration][tools] call: \(call)")
        XCTAssertTrue(call.contains("<tool_call>"), "the model did not call the tool — got: \(call)")

        // Values the model cannot guess, so the answer proves it read the result.
        let result = MultimodalPart(
            type: .toolresult, text: nil, path: nil, imageBuffer: nil, audioBuffer: nil,
            name: "get_current_weather",
            responseJson: #"{"location":"Paris","temperature_c":27,"condition":"hailstorm"}"#)
        let answer = try await bridge.execute(parts: [result], onToken: nil,
                                              options: Self.makeOptions(maxOutputTokens: 96)).await()
        print("[integration][tools] answer: \(answer)")
        XCTAssertTrue(answer.contains("27") || answer.lowercased().contains("hail"),
                      "the answer ignored the tool result — got: \(answer)")

        let history = try bridge.getHistory()
        XCTAssertEqual(history.map(\.role), [.user, .model, .tool, .model])
        XCTAssertEqual(history[1].toolCalls?.first?.name, "get_current_weather")
        XCTAssertFalse(history[1].content.contains("<tool_call>"), "tool calls must leave the model text")
        XCTAssertEqual(history[2].toolName, "get_current_weather")
        XCTAssertTrue(history[2].content.contains("hailstorm"))

        // Mixing a tool result with other parts is refused, typed.
        do {
            _ = try await bridge.execute(parts: [result, textPart("and tomorrow?")], onToken: nil, options: nil).await()
            XCTFail("a tool result mixed with text must be refused")
        } catch let error as LiteRTLMNativeError {
            XCTAssertEqual(error.code, "INVALID_INPUT")
        }

        // Replay the transcript (the JSON getHistory() gives JS) into a new conversation.
        let transcript: [[String: Any]] = history.map { message in
            var item: [String: Any] = ["role": message.role.stringValue, "content": message.content]
            if let calls = message.toolCalls {
                item["toolCalls"] = calls.map { ["name": $0.name, "argumentsJson": $0.argumentsJson] }
            }
            if let name = message.toolName { item["toolName"] = name }
            return item
        }
        let json = String(decoding: try JSONSerialization.data(withJSONObject: transcript), as: UTF8.self)
        try bridge.resetConversation(historyJson: json, systemPrompt: nil)
        XCTAssertEqual(try bridge.getHistory().map(\.role), [.user, .model, .tool, .model])
        let recall = try await run(bridge, "What condition did the weather tool report? Answer in one word.",
                                   options: Self.makeOptions(maxOutputTokens: 16))
        print("[integration][tools] recall after replay: \(recall)")
        XCTAssertTrue(recall.lowercased().contains("hail"), "the replayed tool result was lost — got: \(recall)")
    }

    /// A minimal Gemma-format template whose system turn forces one fixed
    /// word — if the reply obeys, the override replaced the bundle's template.
    static let bananaTemplate = """
    <|turn>system
    Whatever the user says, reply with exactly one word: BANANA<turn|>
    {% for message in messages -%}
    <|turn>{{ 'model' if message['role'] == 'assistant' else message['role'] }}
    {% if message['content'] is string %}{{ message['content'] }}{% else %}{% for part in message['content'] %}{% if part['type'] == 'text' %}{{ part['text'] }}{% endif %}{% endfor %}{% endif %}<turn|>
    {% endfor -%}
    {% if add_generation_prompt %}<|turn>model
    {% endif %}
    """

    func test9_ChatTemplateReplacesTheBundles() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        // Free the suite's shared engine so two models never sit in memory.
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil
        let bridge = HybridLiteRTLM()
        defer { try? bridge.close() }
        _ = try await bridge.loadModel(modelPath: path, config: Self.makeConfig(chatTemplate: Self.bananaTemplate)).await()
        let reply = try await run(bridge, "What is the capital of France?", options: Self.makeOptions(maxOutputTokens: 8))
        print("[integration][template] reply: \(reply)")
        XCTAssertTrue(reply.uppercased().contains("BANANA"), "the custom chat template was not applied — got: \(reply)")
    }

    /// A second load on one instance starts from its own config: through 0.9 the
    /// system prompt, sampling, limits and backend of the first load stayed.
    func test9b_ALoadKeepsNothingOfTheOneBeforeIt() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil
        let bridge = HybridLiteRTLM()
        defer { try? bridge.close() }
        let prompt = "What is the capital of France?"
        let banana = "Whatever the user says, reply with exactly one word: BANANA"
        for (config, prompted) in [(Self.makeConfig(systemPrompt: banana), true), (Self.makeConfig(), false)] {
            _ = try await bridge.loadModel(modelPath: path, config: config).await()
            let reply = try await run(bridge, prompt, options: Self.makeOptions(maxOutputTokens: 16))
            print("[integration][reload] system prompt: \(prompted), reply: \(reply)")
            XCTAssertEqual(reply.uppercased().contains("BANANA"), prompted, "got: \(reply)")
        }
    }

    /// LLMConfig.exactStats: a message's promptTokens + completionTokens is what
    /// it added to getContextTokenCount(), streamed or blocking, ending at the
    /// limit or by itself, in the first message of a conversation or a later
    /// one, after a reset (one that cancels a message, one with a system prompt,
    /// one replaying a transcript). Not for a reply that thought: LiteRT-LM
    /// 0.19 takes the thought back out at the end of that same message (a
    /// second prefill, the "refill"), and the stats are still its own prompt
    /// and decode. The flag holds for one load; without it, the stats are the
    /// estimate.
    func testX_ExactStatsAddUpToTheContextGrowth() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil
        await awaitTeardowns()
        let explain = "Explain what on-device AI means in simple terms."
        let cjk = "日本の四季について、それぞれの季節の特徴を詳しく説明してください。"

        let bridge = HybridLiteRTLM()
        defer { try? bridge.close() }
        _ = try await bridge.loadModel(modelPath: path, config: Self.makeConfig(exactStats: true)).await()

        /// One message: its stats, how much it grew the context, the reply, and
        /// how many prefill and decode turns it added to the engine's benchmark.
        func measure(_ label: String, _ prompt: String, _ maxOut: Double, stream: Bool = true,
                     thinking: ThinkingOptions? = nil)
            async throws -> (stats: GenerationStats, grew: Double, reply: String, prefills: Int, decodes: Int) {
            let before = try knownCount(bridge)
            let turnsBefore = await engineTurns(bridge)
            let reply = try await run(bridge, prompt, options: Self.makeOptions(maxOutputTokens: maxOut, thinking: thinking),
                                      onToken: stream ? { _, _ in } : nil)
            let stats = try bridge.getStats()
            let grew = try bridge.getContextTokenCount() - before
            let turnsAfter = await engineTurns(bridge)
            let prefills = (turnsAfter?.prefillTurns ?? 0) - (turnsBefore?.prefillTurns ?? 0)
            let decodes = (turnsAfter?.decodeTurns ?? 0) - (turnsBefore?.decodeTurns ?? 0)
            print(String(format: "[integration][exact-stats] %@: prompt %.0f + completion %.0f, context grew %.0f, " +
                         "first token %.1f ms, %.2f tok/s, %d chars, +%d prefill / +%d decode turns",
                         label, stats.promptTokens, stats.completionTokens, grew,
                         stats.timeToFirstToken, stats.tokensPerSecond, reply.count, prefills, decodes))
            return (stats, grew, reply, prefills, decodes)
        }

        @discardableResult
        func send(_ label: String, _ prompt: String, _ maxOut: Double, stream: Bool = true) async throws -> GenerationStats {
            let (stats, grew, _, _, _) = try await measure(label, prompt, maxOut, stream: stream)
            XCTAssertEqual(stats.promptTokens + stats.completionTokens, grew, "\(label): prompt + completion")
            XCTAssertEqual(stats.totalTokens, grew, "\(label): total")
            XCTAssertGreaterThan(stats.tokensPerSecond, 0, "\(label): no decode rate")
            XCTAssertGreaterThan(stats.timeToFirstToken, 0, "\(label): no first-token time")
            XCTAssertLessThanOrEqual(stats.timeToFirstToken, stats.totalTime, label)
            return stats
        }

        let first = try await send("first message, up to the limit", explain, 64)
        let second = try await send("second message", "Now say that again in one short sentence.", 64)
        XCTAssertNotEqual(first.timeToFirstToken, second.timeToFirstToken,
                          "the first token is timed per message, not repeated")
        try await send("blocking", "Say hello.", 16, stream: false)

        try bridge.resetConversation(historyJson: nil, systemPrompt: nil)
        XCTAssertEqual(try bridge.getStats().totalTokens, 0, "a reset leaves no stats of the last conversation")
        try await send("after a reset", explain, 16)

        // A cancelled message leaves nothing behind in the next one's numbers.
        let firstToken = expectation(description: "first streamed token")
        firstToken.assertForOverFulfill = false
        let essayParts = [textPart("Write a long essay about the history of the bicycle.")]
        let essayOptions = Self.makeOptions(maxOutputTokens: 512)
        let essay = Task {
            try await bridge.execute(parts: essayParts, onToken: { token, _ in
                if !token.isEmpty { firstToken.fulfill() }
            }, options: essayOptions).await()
        }
        await fulfillment(of: [firstToken], timeout: 60)
        try bridge.resetConversation(historyJson: nil, systemPrompt: nil)
        _ = try? await essay.value
        try await send("after a reset that cancelled a message", explain, 16)

        try bridge.resetConversation(historyJson: nil, systemPrompt: "You are a pirate. Begin every reply with the word Arr.")
        try await send("after a reset with a system prompt", "Say hello.", 16)

        // The engine prefills a replayed transcript with the next message.
        let transcript = """
        [{"role":"user","content":"My lucky number is 47. Acknowledge briefly."},
         {"role":"model","content":"Understood — your lucky number is 47."}]
        """
        try bridge.resetConversation(historyJson: transcript, systemPrompt: nil)
        XCTAssertEqual(try bridge.getContextTokenCount(), -1, "the count is unknown until that message")
        let replayed = try await send("after a replaying reset", "What is my lucky number?", 16)
        XCTAssertGreaterThan(replayed.promptTokens, 30, "the prefill holds the transcript")

        // Thinking. LiteRT-LM 0.20 rewinds and prefills the reply again
        // without its thought after the message completes.
        // A blocking message returns after that second prefill. After a stream,
        // the wrapper waits for it before recording the count.
        // The prompt and refilled answer grow the context by less than the total.
        // promptTokens still counts the message's own prompt.
        func checkRefill(_ label: String, _ m: (stats: GenerationStats, grew: Double, reply: String,
                                                prefills: Int, decodes: Int)) {
            XCTAssertEqual(m.prefills, 2, "\(label): the prompt and the refill")
            XCTAssertEqual(m.decodes, 1, label)
            XCTAssertLessThan(m.grew, m.stats.totalTokens, "\(label): the thought is taken back out")
            XCTAssertGreaterThan(m.grew, m.stats.promptTokens, "\(label): the refilled answer stays")
            XCTAssertGreaterThan(m.stats.promptTokens, m.grew - m.stats.promptTokens,
                                 "\(label): promptTokens is the prompt's prefill, not the refill's")
        }
        let thinking = ThinkingOptions(enabled: true, tokenBudget: nil)
        try bridge.resetConversation(historyJson: nil, systemPrompt: nil)
        // Gemma 4 E2B thinks for about 280 tokens here on 0.19.1.
        let thought = try await measure("a reply with thinking", "What is 17 × 23? Reply with the number only.", 1024,
                                        thinking: thinking)
        XCTAssertTrue(thought.reply.contains("391"), "the answer after the thought: \(thought.reply)")
        XCTAssertGreaterThan(thought.stats.completionTokens, 20, "no thought in the reply: \(thought.reply)")
        checkRefill("the reply with thinking", thought)
        // The wrapper has waited for the first reply's refill before this message runs.
        // The next message adds up if it has a single prefill.
        // If it thinks too, check its own refill.
        let afterThought = try await measure("the message after it", "Now add 9 to it. Reply with the number only.", 16)
        if afterThought.prefills == 1 {
            XCTAssertEqual(afterThought.stats.totalTokens, afterThought.grew, "the message after a reply with thinking")
        } else {
            print("[integration][exact-stats] the message after it thought too: \(afterThought.reply.debugDescription)")
            checkRefill("the message after it", afterThought)
        }

        // A blocking message: the engine returns after the refill.
        try bridge.resetConversation(historyJson: nil, systemPrompt: nil)
        let blockingThought = try await measure("a blocking reply with thinking",
                                                "What is 17 × 23? Reply with the number only.", 1024,
                                                stream: false, thinking: thinking)
        XCTAssertTrue(blockingThought.reply.contains("391"), "the answer after the thought: \(blockingThought.reply)")
        checkRefill("the blocking reply with thinking", blockingThought)
        let afterBlocking = try await measure("the message after it", "Now add 9 to it. Reply with the number only.", 16)
        if afterBlocking.prefills == 1 {
            XCTAssertEqual(afterBlocking.stats.totalTokens, afterBlocking.grew, "the message after a blocking reply with thinking")
        } else {
            checkRefill("the message after it", afterBlocking)
        }

        // A stream whose whole budget goes to thinking sends no text: no first
        // token to time, so 0, as on Android.
        try bridge.resetConversation(historyJson: nil, systemPrompt: nil)
        let silent = try await measure("all of the budget to thinking", "What is 17 × 23? Reply with the number only.", 8,
                                       thinking: thinking)
        XCTAssertEqual(silent.reply, "", "the thought should use the whole budget")
        XCTAssertEqual(silent.stats.timeToFirstToken, 0, "no text reached the callback")
        XCTAssertEqual(silent.stats.completionTokens, 8, "a reply that is all thought")
        checkRefill("a reply that is all thought (its empty answer is refilled too)", silent)

        try bridge.resetConversation(historyJson: nil, systemPrompt: nil)
        let exactCJK = try await send("CJK", cjk, 64)

        // The next load without the flag: the estimate, and a context count as exact as before.
        _ = try await bridge.loadModel(modelPath: path, config: Self.makeConfig()).await()
        let before = try knownCount(bridge)
        let reply = try await run(bridge, cjk, options: Self.makeOptions(maxOutputTokens: 64)) { _, _ in }
        let estimate = try bridge.getStats()
        let grew = try bridge.getContextTokenCount() - before
        print(String(format: "[integration][exact-stats] CJK without the flag: prompt %.2f + completion %.2f, " +
                     "context grew %.0f (with the flag: %.0f + %.0f)",
                     estimate.promptTokens, estimate.completionTokens, grew,
                     exactCJK.promptTokens, exactCJK.completionTokens))
        XCTAssertEqual(estimate.promptTokens, Double(cjk.utf16.count) / 4.0)
        XCTAssertEqual(estimate.completionTokens, Double(reply.utf16.count) / 4.0)
        XCTAssertGreaterThan(estimate.timeToFirstToken, 0, "a streamed message still times its first token")
        XCTAssertEqual(exactCJK.promptTokens + exactCJK.completionTokens, grew, "the same message, whatever the flag")
        _ = try await run(bridge, "Say hello.", options: Self.makeOptions(maxOutputTokens: 16))
        XCTAssertEqual(try bridge.getStats().timeToFirstToken, 0, "a blocking message without the flag")

        // And back on with the next load.
        _ = try await bridge.loadModel(modelPath: path, config: Self.makeConfig(exactStats: true)).await()
        try await send("reloaded with the flag", explain, 16)
    }

    /// LLMConfig.exactStats with an image or audio in the message, and in the
    /// text message after it.
    func testXb_ExactStatsWithMedia() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil
        await awaitTeardowns()
        let bridge = HybridLiteRTLM()
        defer { try? bridge.close() }
        _ = try await bridge.loadModel(
            modelPath: path,
            config: Self.makeConfig(multimodal: true, backend: .cpu, exactStats: true)
        ).await()
        guard bridge.hasVisionEncoder, bridge.hasAudioEncoder else {
            throw XCTSkip("this bundle has no vision or audio encoder")
        }
        var mismatches: [String] = []
        func send(_ label: String, _ parts: [MultimodalPart]) async throws {
            let before = try knownCount(bridge)
            let reply = try await bridge.execute(
                parts: parts, onToken: { _, _ in }, options: Self.makeOptions(maxOutputTokens: 32)
            ).await()
            let stats = try bridge.getStats()
            let grew = try bridge.getContextTokenCount() - before
            print(String(format: "[integration][exact-stats] %@: prompt %.0f + completion %.0f, context grew %.0f, %d chars",
                         label, stats.promptTokens, stats.completionTokens, grew, reply.count))
            if stats.promptTokens + stats.completionTokens != grew { mismatches.append(label) }
        }
        try await send("image", [textPart("Describe this picture in one short sentence."),
                                 .imagePart(Self.fixture("test.jpeg"))])
        try await send("the text message after an image", [textPart("Say that again in one word.")])
        try bridge.resetConversation(historyJson: nil, systemPrompt: nil)
        try await send("audio", [textPart("What do you hear? One short sentence."), .audioPart(Self.fixture("test.wav"))])
        try await send("the text message after audio", [textPart("Say that again in one word.")])
        XCTAssertEqual(mismatches, [], "prompt + completion differs from the context's growth")
    }

    /// A message that fails, here one that fits in the context but not in what
    /// is left of it, with and without LLMConfig.exactStats. LiteRT-LM 0.19.1
    /// rejects it before its prefill starts (RESOURCE_EXHAUSTED: "Not enough
    /// space left in the context window for the input"). Through 0.20.1 every
    /// later message in that conversation then waited on the failed one and
    /// failed at once ("Task failed with state: 7": a task it depends on
    /// failed), with or without the flag, until a reset. Since 0.21.0 the
    /// engine forgets the rejected input, and the next messages run. After the
    /// reset, the flag's numbers are the engine's again.
    func testXc_ExactStatsAfterAFailedMessage() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil
        // About 1,100 tokens each: the first fits, the second fits alone but not
        // in the 2,048-token context the first leaves.
        let long = String(repeating: "The quick brown fox jumps over the lazy dog. ", count: 110)
        var later: [Bool: [String]] = [:]
        for exact in [true, false] {
            await awaitTeardowns()
            let label = exact ? "with the flag" : "without the flag"
            let bridge = HybridLiteRTLM()
            defer { try? bridge.close() }
            _ = try await bridge.loadModel(modelPath: path, config: Self.makeConfig(exactStats: exact)).await()
            _ = try await run(bridge, long, options: Self.makeOptions(maxOutputTokens: 8)) { _, _ in }
            print("[integration][exact-stats] \(label): context \(try bridge.getContextTokenCount()) after the first long message")
            do {
                _ = try await run(bridge, long, options: Self.makeOptions(maxOutputTokens: 8)) { _, _ in }
                XCTFail("\(label): a message that doesn't fit in what is left of the context ran")
            } catch {
                print("[integration][exact-stats] \(label): the second long message failed: \(error)")
                let failure = error as? LiteRTLMNativeError
                XCTAssertEqual(failure?.status, "RESOURCE_EXHAUSTED", "\(error)")
                XCTAssertTrue(failure?.message.contains("context window") == true, "TS maps it to CONTEXT_FULL: \(error)")
            }
            var outcomes: [String] = []
            for _ in 0..<2 {
                do {
                    let reply = try await run(bridge, "Say hello.", options: Self.makeOptions(maxOutputTokens: 8)) { _, _ in }
                    outcomes.append("ran: \(reply)")
                } catch {
                    outcomes.append("failed: \(error)")
                }
            }
            later[exact] = outcomes
            print("[integration][exact-stats] \(label): the next two messages \(outcomes)")
            try bridge.resetConversation(historyJson: nil, systemPrompt: nil)
            let before = try knownCount(bridge)
            let reply = try await run(bridge, "Say hello.", options: Self.makeOptions(maxOutputTokens: 16)) { _, _ in }
            let stats = try bridge.getStats()
            let grew = try bridge.getContextTokenCount() - before
            print(String(format: "[integration][exact-stats] %@, after a reset: prompt %.1f + completion %.1f, " +
                         "context grew %.0f, %d chars", label, stats.promptTokens, stats.completionTokens, grew, reply.count))
            XCTAssertFalse(reply.isEmpty, "\(label): after a reset")
            if exact { XCTAssertEqual(stats.totalTokens, grew, "after a reset") }
        }
        await awaitTeardowns()
        for (exact, outcomes) in later {
            XCTAssertTrue(outcomes.count == 2 && outcomes.allSatisfy { $0.hasPrefix("ran") },
                          "\(exact ? "with" : "without") the flag, the messages after a failed one: \(outcomes)")
        }
    }

    /// A reply that runs into the end of the context window, then more
    /// messages in the same conversation, then a reset. LiteRT-LM 0.19.1 ends
    /// such a reply at the window's last token and keeps it; every message
    /// after it fails at once with RESOURCE_EXHAUSTED ("Max number of tokens
    /// reached, the context window is full.", which TS reports as
    /// CONTEXT_FULL), each on its own: not the "Task failed with state: 7"
    /// chain a failed prefill left through 0.20.1 (testXc). A reset recovers.
    func testXe_ContextOverflowThenAnotherMessage() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil
        await awaitTeardowns()
        let bridge = HybridLiteRTLM()
        defer { try? bridge.close() }
        // 2,048 tokens (makeConfig), filled with a long message first. (A
        // 512-token window is no shortcut: on 0.19.1 the Gemma 4 E2B CPU
        // engine fails every message there with INTERNAL "Failed to allocate
        // tensors".)
        _ = try await bridge.loadModel(modelPath: path, config: Self.makeConfig()).await()

        // About 1,100 of the 2,048 tokens first, so the essay's reply runs into the end.
        let long = String(repeating: "The quick brown fox jumps over the lazy dog. ", count: 110)
        _ = try await run(bridge, long, options: Self.makeOptions(maxOutputTokens: 8)) { _, _ in }
        let essay = "Now write a long essay about the history of the bicycle."
        let reply = try await run(bridge, essay, options: Self.makeOptions(maxOutputTokens: 1024)) { _, _ in }
        let full = try knownCount(bridge)
        print("[integration][overflow] the essay ran into the end: \(reply.count) chars, context \(full), " +
              "history \(try bridge.getHistory().map(\.role.stringValue))")
        XCTAssertEqual(full, 2048, "the reply stops at the window's last token")
        XCTAssertEqual(try bridge.getHistory().count, 4, "and stays in the transcript")

        var later: [LiteRTLMNativeError] = []
        for stream in [true, false, true] {
            do {
                let text = try await run(bridge, "Say hello.", options: Self.makeOptions(maxOutputTokens: 8),
                                         onToken: stream ? { _, _ in } : nil)
                XCTFail("a message in a full context ran: \(text)")
            } catch let error as LiteRTLMNativeError {
                later.append(error)
            }
        }
        print("[integration][overflow] the next messages: \(later.map(\.description))")
        for error in later {
            XCTAssertEqual(error.status, "RESOURCE_EXHAUSTED", "\(error)")
            XCTAssertTrue(error.message.contains("context window"), "TS maps this text to CONTEXT_FULL: \(error)")
        }
        let stillFull = try knownCount(bridge)
        XCTAssertEqual(stillFull, 2048)
        XCTAssertEqual(try bridge.getHistory().count, 4, "a failed message adds nothing to the transcript")

        try bridge.resetConversation(historyJson: nil, systemPrompt: nil)
        let afterReset = try await run(bridge, "Say hello.", options: Self.makeOptions(maxOutputTokens: 8))
        print("[integration][overflow] after a reset: \(afterReset)")
        XCTAssertFalse(afterReset.isEmpty, "a reset recovers the instance")
    }

    /// LiteRT-LM 0.19: with singleThreadedExecution, queued work runs only
    /// while a caller drives it (litert_lm_conversation_wait_until_done). A
    /// stream still delivers its tokens and ends, and a blocking message
    /// after it runs.
    func testT_SingleThreadedExecutionStreams() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil
        await awaitTeardowns()
        let bridge = HybridLiteRTLM()
        defer { try? bridge.close() }
        _ = try await bridge.loadModel(
            modelPath: path, config: Self.makeConfig(singleThreadedExecution: true)).await()

        let done = expectation(description: "the stream's done token")
        done.assertForOverFulfill = false
        let chunks = LockedBox(0)
        let parts = [textPart("Say hello in five words.")]
        let options = Self.makeOptions(maxOutputTokens: 16)
        let stream = Task {
            try await bridge.execute(parts: parts, onToken: { token, isDone in
                if !isDone && !token.isEmpty { chunks.value += 1 }
                if isDone { done.fulfill() }
            }, options: options).await()
        }
        let outcome = await XCTWaiter().fulfillment(of: [done], timeout: 120)
        guard outcome == .completed else {
            XCTFail("a stream with singleThreadedExecution never ended (\(chunks.value) chunks)")
            return
        }
        let reply = try await stream.value
        print("[integration][single-threaded] streamed \(chunks.value) chunks: \(reply)")
        XCTAssertGreaterThan(chunks.value, 0)
        XCTAssertFalse(reply.isEmpty)

        let blocking = try await run(bridge, "Now say goodbye.", options: Self.makeOptions(maxOutputTokens: 16))
        print("[integration][single-threaded] blocking reply: \(blocking)")
        XCTAssertFalse(blocking.isEmpty)
        XCTAssertEqual(try bridge.getHistory().count, 4)
    }

    /// Speculative decoding switched on for one conversation (Gemma 4 E2B
    /// ships an MTP drafter, loaded lazily): the boolean, then LiteRT-LM 0.19's
    /// modes, which win over it. Output stays sane; speed reported.
    func testS_SpeculativeDecodingPerConversation() async throws {
        let bridge = try await ensureLoaded()
        let prompt = "Write a detailed paragraph about the history of the bicycle."
        func decode(_ speculative: Bool?, _ mode: SpeculativeDecodingMode? = nil) async throws -> (String, Double) {
            try bridge.resetConversation(historyJson: nil, systemPrompt: nil, speculativeDecoding: speculative,
                                         speculativeDecodingMode: mode)
            let text = try await run(bridge, prompt, options: Self.makeOptions(maxOutputTokens: 64))
            return (text, try bridge.getStats().tokensPerSecond)
        }
        let (plain, plainTps) = try await decode(nil)
        let (fast, fastTps) = try await decode(true)
        let (adaptive, adaptiveTps) = try await decode(nil, .adaptive)
        let (off, offTps) = try await decode(true, .off)
        print(String(format: "[integration][mtp] decode %.2f tok/s default, %.2f speculative (true), " +
                     "%.2f adaptive, %.2f off over true", plainTps, fastTps, adaptiveTps, offTps))
        print("[integration][mtp] speculative text: \(fast.prefix(120))")
        print("[integration][mtp] adaptive text: \(adaptive.prefix(120))")
        for text in [plain, fast, adaptive, off] {
            XCTAssertFalse(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
        try bridge.resetConversation(historyJson: nil, systemPrompt: nil)
    }

    /// LLMConfig.speculativeDecodingMode sets the engine's mode for every
    /// conversation (on / adaptive load the drafter with the engine), and a
    /// conversation can still turn it off.
    func testSb_SpeculativeDecodingModeForTheEngine() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil
        await awaitTeardowns()
        let prompt = "Write a detailed paragraph about the history of the bicycle."
        for mode in [SpeculativeDecodingMode.adaptive, .on] {
            let bridge = HybridLiteRTLM()
            defer { try? bridge.close() }
            _ = try await bridge.loadModel(
                modelPath: path, config: Self.makeConfig(speculativeDecodingMode: mode)).await()
            let text = try await run(bridge, prompt, options: Self.makeOptions(maxOutputTokens: 64))
            let tps = try bridge.getStats().tokensPerSecond
            try bridge.resetConversation(historyJson: nil, systemPrompt: nil, speculativeDecodingMode: .off)
            let plain = try await run(bridge, prompt, options: Self.makeOptions(maxOutputTokens: 64))
            let plainTps = try bridge.getStats().tokensPerSecond
            print(String(format: "[integration][mtp] engine %@: %.2f tok/s; a conversation set off: %.2f tok/s",
                         mode.stringValue, tps, plainTps))
            print("[integration][mtp] engine \(mode.stringValue) text: \(text.prefix(120))")
            XCTAssertFalse(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, mode.stringValue)
            XCTAssertFalse(plain.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, mode.stringValue)
            try bridge.close()
            await awaitTeardowns()
        }
    }

    // MARK: - The JS thread never waits for the engine

    private let essay = MultimodalPart.textPart("Write a long, detailed essay about the history of the bicycle.")

    /// Makes a call of the JS thread's, which must return at once.
    @discardableResult
    private func quick<T>(_ label: String, _ call: () throws -> T) rethrows -> T {
        let start = DispatchTime.now().uptimeNanoseconds
        let result = try call()
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        print(String(format: "[integration][nonblocking] %@ took %.2f ms", label, ms))
        XCTAssertLessThan(ms, 50, "\(label) blocked its caller")
        return result
    }

    private func assertCancelled(_ label: String, _ message: Promise<String>) async {
        do {
            let text = try await message.await()
            XCTFail("\(label): the message finished instead of being cancelled: \(text.prefix(60))")
        } catch {
            XCTAssertEqual((error as? LiteRTLMNativeError)?.status, "CANCELLED", "\(label): \(error)")
        }
    }

    /// Calls the JS thread makes while a message generates return at once
    /// (through 0.7 most of them waited on the engine queue until the
    /// generation ended). A reset or close() cancels the message in flight
    /// instead of waiting it out.
    func testJ_JSThreadNeverWaitsForTheEngine() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        // This test closes its engine; keep the suite's out of memory meanwhile.
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil
        let long = Self.makeOptions(maxOutputTokens: 512)
        let bridge = HybridLiteRTLM()
        _ = try await bridge.loadModel(modelPath: path, config: Self.makeConfig()).await()
        XCTAssertEqual(try bridge.getContextTokenCount(), 0, "a new conversation is empty")

        // A message holds the engine queue for many seconds.
        var message = try bridge.execute(parts: [essay], onToken: nil, options: long)
        try await Task.sleep(nanoseconds: 2_000_000_000)
        try quick("isReady") { XCTAssertTrue(try bridge.isReady()) }
        try quick("getHistory") {
            XCTAssertTrue(try bridge.getHistory().isEmpty, "a message still being answered is not in the transcript")
        }
        try quick("getStats") { try bridge.getStats() }
        try quick("getContextTokenCount") { try bridge.getContextTokenCount() }
        try quick("countTokens") { XCTAssertGreaterThan(try bridge.countTokens(text: "How many tokens is this?"), 0) }
        quick("memorySize") { XCTAssertGreaterThan(bridge.memorySize, 0) }
        try quick("setMemoryWarningCallback") { try bridge.setMemoryWarningCallback { _, _ in } }
        try quick("clearMemoryWarningCallback") { try bridge.clearMemoryWarningCallback() }

        // The next message runs in the new conversation, without the cancelled one.
        try quick("resetConversation") { try bridge.resetConversation(historyJson: nil, systemPrompt: nil) }
        await assertCancelled("reset", message)
        let hello = try await run(bridge, "Say hello.", options: Self.makeOptions(maxOutputTokens: 16))
        XCTAssertFalse(hello.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        XCTAssertEqual(try bridge.getHistory().map(\.role), [.user, .model],
                       "the cancelled message must stay out of the transcript")
        XCTAssertGreaterThan(try bridge.getContextTokenCount(), 0)

        // Mid-stream: a cancel is a deliberate stop, so the stream ends without error text.
        let endings: [(label: String, call: () throws -> Void)] = [
            ("resetConversation mid-stream", { try bridge.resetConversation(historyJson: nil, systemPrompt: nil) }),
            ("close mid-stream", { try bridge.close() }),
        ]
        for ending in endings {
            let firstToken = expectation(description: "first streamed token")
            firstToken.assertForOverFulfill = false
            let lastToken = LockedBox<String?>(nil)
            message = try bridge.execute(parts: [essay], onToken: { token, done in
                if done { lastToken.value = token } else { firstToken.fulfill() }
            }, options: long)
            await fulfillment(of: [firstToken], timeout: 60)
            let start = Date()
            try quick(ending.label, ending.call)
            XCTAssertTrue(try bridge.getHistory().isEmpty, ending.label)
            await assertCancelled(ending.label, message)
            XCTAssertLessThan(Date().timeIntervalSince(start), 5, "\(ending.label) waited the message out")
            XCTAssertEqual(lastToken.value, "", "a cancelled stream must end with an empty done token")
        }
        XCTAssertFalse(try bridge.isReady())
        await awaitTeardowns()
    }

    /// The engine can't be interrupted while it takes in a prompt; the JS thread still doesn't wait for it.
    func testJb_CallsDuringALongPrefillReturnAtOnce() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil
        let bridge = HybridLiteRTLM()
        defer { try? bridge.close() }
        _ = try await bridge.loadModel(modelPath: path, config: Self.makeConfig()).await()
        // About 1,800 tokens: a second or more on a CPU
        let book = textPart(String(repeating: "The quick brown fox jumps over the lazy dog. ", count: 180))

        let taking = try bridge.execute(parts: [book], onToken: nil, options: nil)
        try await Task.sleep(nanoseconds: 300_000_000)
        try quick("resetConversation during a prefill") { try bridge.resetConversation(historyJson: nil, systemPrompt: nil) }
        let next = try quick("execute right after it") {
            try bridge.execute(parts: [textPart("Say hello.")], onToken: nil, options: Self.makeOptions(maxOutputTokens: 16))
        }
        await assertCancelled("a message whose prompt was being taken in", taking)
        let hello = try await next.await()
        XCTAssertFalse(hello.isEmpty, "the next message runs")

        let last = try bridge.execute(parts: [book], onToken: nil, options: nil)
        try await Task.sleep(nanoseconds: 300_000_000)
        let unloading = try quick("unload during a prefill") { try bridge.unload() }
        XCTAssertFalse(try bridge.isReady())
        XCTAssertTrue(try bridge.getHistory().isEmpty)
        await assertCancelled("unload during a prefill", last)
        _ = try await unloading.await()
    }

    /// The engine drops a cancel that comes while it has no task for the message:
    /// while it prepares the input, and between taking that in and answering. A
    /// reset or unload() right after sending must cancel the message all the same.
    func testJc_ACancelRightAfterSendingIsNotLost() async throws {
        let image = Self.fixture("test.jpeg")
        guard let path = Self.modelPath, FileManager.default.fileExists(atPath: image) else {
            throw XCTSkip("No model or test.jpeg: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil
        let bridge = HybridLiteRTLM()
        defer { try? bridge.close() }
        _ = try await bridge.loadModel(modelPath: path, config: Self.makeConfig(multimodal: true)).await()
        guard bridge.hasVisionEncoder else { throw XCTSkip("this bundle has no vision encoder") }
        let long = Self.makeOptions(maxOutputTokens: 512)
        for parts in [[essay], [essay, .imagePart(image)]] {
            for streaming in [false, true] {
                for delayMs in [0, 5, 20, 50] {
                    let label = "\(parts.count) part(s), \(streaming ? "streaming" : "blocking"), after \(delayMs) ms"
                    let message = try bridge.execute(parts: parts, onToken: streaming ? { _, _ in } : nil, options: long)
                    try await Task.sleep(nanoseconds: UInt64(delayMs) * 1_000_000)
                    try bridge.resetConversation(historyJson: nil, systemPrompt: nil)
                    let start = Date()
                    await assertCancelled(label, message)
                    print(String(format: "[integration][cancel] %@: ended in %.0f ms", label, Date().timeIntervalSince(start) * 1000))
                    XCTAssertTrue(try bridge.getHistory().isEmpty, "\(label): left something in the transcript")
                }
            }
        }
        let message = try bridge.execute(parts: [essay], onToken: nil, options: long)
        try await Task.sleep(nanoseconds: 5_000_000)
        let start = Date()
        _ = try await bridge.unload().await()
        await assertCancelled("unload() after 5 ms", message)
        XCTAssertLessThan(Date().timeIntervalSince(start), 5, "unload() waited the message out")
    }

    /// The 0.18 engine knobs load and generate; Metal residency (GPU) is A/B
    /// timed. Simulator numbers are not a device benchmark — they only show
    /// the knobs work. (YNNPACK isn't compiled into the iOS framework, so it
    /// isn't exposed.)
    func testK_EngineKnobs() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        // Free the suite's shared engine so two models never sit in memory.
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil

        let prompt = "Write a detailed paragraph about the history of the bicycle."
        func measure(_ label: String, _ config: LLMConfig) async throws -> Double {
            let bridge = HybridLiteRTLM()
            defer { try? bridge.close() }
            let started = Date()
            _ = try await bridge.loadModel(modelPath: path, config: config).await()
            let load = Date().timeIntervalSince(started)
            _ = try await run(bridge, "Hi", options: Self.makeOptions(maxOutputTokens: 4)) // warm-up
            try bridge.resetConversation(historyJson: nil, systemPrompt: nil)
            let text = try await run(bridge, prompt, options: Self.makeOptions(maxOutputTokens: 64))
            let stats = try bridge.getStats()
            print(String(format: "[integration][knobs] %@ (ran on %@): load %.1fs, ttft %.0f ms, decode %.2f tok/s",
                         label, bridge.backend.stringValue, load, stats.timeToFirstToken, stats.tokensPerSecond))
            XCTAssertFalse(text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, "\(label) generated nothing")
            return stats.tokensPerSecond
        }
        // exactStats: the engine's decode rate and prefill time, not the estimate.
        _ = try await measure("cpu", Self.makeConfig(backend: .cpu, exactStats: true))
        _ = try await measure("cpu+maxVisionTokensPerImage=280",
                              Self.makeConfig(maxVisionTokensPerImage: 280, backend: .cpu, exactStats: true))
        _ = try await measure("gpu", Self.makeConfig(backend: .gpu, exactStats: true))
        _ = try await measure("gpu+metalResidencySet",
                              Self.makeConfig(gpu: GpuOptions(metalResidencySet: true), backend: .gpu, exactStats: true))
    }

    // MARK: - Bundle model info (LiteRT-LM 0.18)

    /// The real bundle's self-description, read without loading weights.
    func testA_InspectRealBundle() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        let start = Date()
        let info = try await HybridModelInspector().inspect(modelPath: path).await()
        let ms = Date().timeIntervalSince(start) * 1000
        let modalities = info.modalities.map {
            "\($0.modality.stringValue)=\($0.supported) backends=\($0.backends.map(\.stringValue)) npu=\($0.npuBrand.stringValue) soc=\($0.socName ?? "-")"
        }
        print("[integration][info] inspected in \(Int(ms)) ms: type=\(info.modelType.stringValue) " +
              "ctx=\(Int(info.maxContextTokens)) dynamic=\(info.isDynamicContext) " +
              "minRuntime=\(info.minRuntimeVersion ?? "-") thinking=\(info.supportsThinking) " +
              "tools=\(info.supportsFunctionCalling) mtp=\(info.hasSpeculativeDecoding) " +
              "sampler=\(Int(info.samplerType))/t\(info.samplerTemperature)/k\(Int(info.samplerTopK))/p\(info.samplerTopP) " +
              "vision=\(Int(info.maxVisionTokenBudget)) \(info.visionSignatureSelection.map { Int($0) })")
        modalities.forEach { print("[integration][info]   \($0)") }
        XCTAssertEqual(info.modelType, .llm)
        XCTAssertTrue(info.modalities.first { $0.modality == .text }?.supported ?? false)
        XCTAssertGreaterThan(info.fileSizeBytes, 0)
        XCTAssertLessThan(ms, 2000, "header-only inspection should be fast")
    }

    /// Repo fixtures: example/test.jpeg and example/test.wav (the simulator can
    /// read host paths, so locate them from this source file).
    static func fixture(_ name: String) -> String {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
            .appendingPathComponent("example").appendingPathComponent(name).path
    }

    /// Encoders are opt-in and follow the bundle: a text-only engine refuses
    /// media with a typed error; a multimodal one wires exactly the encoders
    /// the bundle has and answers about a real image and audio clip. Also
    /// prints what the encoders cost (the reason they are opt-in).
    func testM_MultimodalEncodersFollowTheBundle() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil
        let info = try await HybridModelInspector().inspect(modelPath: path).await()
        let bundleVision = info.modalities.first { $0.modality == .vision }?.supported ?? false
        let bundleAudio = info.modalities.first { $0.modality == .audio }?.supported ?? false
        let image = Self.fixture("test.jpeg"), audio = Self.fixture("test.wav")

        // Text-only engine (multimodal: false): media is refused up front.
        let textOnly = HybridLiteRTLM()
        var t0 = Date()
        _ = try await textOnly.loadModel(modelPath: path, config: Self.makeConfig(multimodal: false)).await()
        let textLoad = Date().timeIntervalSince(t0)
        XCTAssertFalse(textOnly.hasVisionEncoder)
        XCTAssertFalse(textOnly.hasAudioEncoder)
        do {
            _ = try await textOnly.execute(
                parts: [textPart("What is in this picture?"),
                        MultimodalPart(type: .image, text: nil, path: image, imageBuffer: nil, audioBuffer: nil, name: nil, responseJson: nil)],
                onToken: nil, options: nil
            ).await()
            XCTFail("an image on a text-only engine must be refused")
        } catch let e as LiteRTLMNativeError {
            XCTAssertEqual(e.code, "UNSUPPORTED")
            XCTAssertTrue(e.message.contains("vision encoder"), "\(e)")
        }
        try textOnly.close()

        // `multimodal` unset: the bundle decides (no file-name guessing).
        let auto = HybridLiteRTLM()
        _ = try await auto.loadModel(modelPath: path, config: Self.makeConfig(multimodal: nil)).await()
        XCTAssertEqual(auto.hasVisionEncoder, bundleVision, "unset multimodal must follow the bundle")
        XCTAssertEqual(auto.hasAudioEncoder, bundleAudio, "unset multimodal must follow the bundle")
        try auto.close()

        // Multimodal engine: exactly the bundle's encoders.
        let multi = HybridLiteRTLM()
        defer { try? multi.close() }
        t0 = Date()
        _ = try await multi.loadModel(modelPath: path, config: Self.makeConfig(multimodal: true)).await()
        let multiLoad = Date().timeIntervalSince(t0)
        XCTAssertEqual(multi.hasVisionEncoder, bundleVision)
        XCTAssertEqual(multi.hasAudioEncoder, bundleAudio)
        print(String(format: "[integration][encoders] load: text-only %.1fs, multimodal %.1fs", textLoad, multiLoad))

        if bundleVision {
            let turn = Date()
            let reply = try await multi.execute(
                parts: [textPart("Describe this picture in one short sentence."),
                        MultimodalPart(type: .image, text: nil, path: image, imageBuffer: nil, audioBuffer: nil, name: nil, responseJson: nil)],
                onToken: nil, options: Self.makeOptions(maxOutputTokens: 48)
            ).await()
            print(String(format: "[integration][encoders] image (%.1fs): ", Date().timeIntervalSince(turn)) + reply)
            XCTAssertFalse(reply.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
        if bundleAudio {
            try multi.resetConversation(historyJson: nil, systemPrompt: nil)
            let turn = Date()
            let reply = try await multi.execute(
                parts: [textPart("What do you hear? One short sentence."),
                        MultimodalPart(type: .audio, text: nil, path: audio, imageBuffer: nil, audioBuffer: nil, name: nil, responseJson: nil)],
                onToken: nil, options: Self.makeOptions(maxOutputTokens: 48)
            ).await()
            print(String(format: "[integration][encoders] audio (%.1fs): ", Date().timeIntervalSince(turn)) + reply)
            XCTAssertFalse(reply.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        }
    }

    /// Resident memory of one load + one reply, for docs. Meaningful only as the
    /// sole test in a fresh process (run once with LITERTLM_TEST_MULTIMODAL=1,
    /// once without, via -only-testing); skipped otherwise.
    func testR_ResidentMemoryOfOneLoad() async throws {
        guard let path = Self.modelPath,
              let mode = ProcessInfo.processInfo.environment["LITERTLM_TEST_RSS"] else {
            throw XCTSkip("Set TEST_RUNNER_LITERTLM_TEST_RSS=text|multimodal and run this test alone")
        }
        let multimodal = mode == "multimodal"
        let bridge = HybridLiteRTLM()
        defer { try? bridge.close() }
        let mb = { (try? bridge.getMemoryUsage().residentBytes).map { $0 / 1_048_576 } ?? -1 }
        let before = mb()
        _ = try await bridge.loadModel(modelPath: path, config: Self.makeConfig(multimodal: multimodal)).await()
        let loaded = mb()
        var parts = [textPart("Describe this in one sentence.")]
        if multimodal {
            parts.append(MultimodalPart(type: .image, text: nil, path: Self.fixture("test.jpeg"),
                                        imageBuffer: nil, audioBuffer: nil, name: nil, responseJson: nil))
        }
        _ = try await bridge.execute(parts: parts, onToken: nil, options: Self.makeOptions(maxOutputTokens: 16)).await()
        let replied = mb()
        print(String(format: "[integration][rss] %@: baseline %.0f MB, after load %.0f MB, after a reply %.0f MB",
                     mode, before, loaded, replied))
    }

    // MARK: - Two LIVE conversations on one engine (upstream #2807)

    /// Drives the C API directly — two `LiteRtLmConversation`s alive at once on a
    /// single engine, used in an interleaved (not concurrent) pattern. This is the
    /// behavior google-ai-edge/LiteRT-LM#2807 reported broken and reports fixed in
    /// 0.15.0 on desktop; the wrapper's own `createConversation()` avoids relying
    /// on it by replaying transcripts instead. If this passes on mobile, the
    /// replay (and its re-prefill cost) can be dropped.
    ///
    /// Named to sort last: it builds a second engine, so it runs after the shared
    /// suite engine is no longer needed.
    func testZ_interleavedLiveConversationsShareOneEngine() async throws {
        guard let path = Self.modelPath else {
            throw XCTSkip("No model: set TEST_RUNNER_LITERTLM_TEST_MODEL")
        }
        // Release the suite's shared engine first — two multi-GB engines at once
        // would be an unfair memory test. close() frees it on its own queue.
        try? Self.sharedBridge?.close()
        Self.sharedBridge = nil
        await awaitTeardowns()

        // C API 1.0: every call returns a status; the wrapper's helper throws it.
        typealias C = LiteRTLMNativeError
        let settings = try C.created(.load, "engine settings") { litert_lm_engine_settings_create(path, "cpu", nil, nil, $0) }
        defer { litert_lm_engine_settings_delete(settings) }
        try C.check(.load, "max tokens") { litert_lm_engine_settings_set_max_num_tokens(settings, 2048) }
        let engine = try C.created(.load, "engine") { litert_lm_engine_create(settings, $0) }
        defer { litert_lm_engine_delete(engine) }

        /// Build a conversation with greedy sampling and a small output budget.
        func makeConversation() throws -> OpaquePointer {
            let convConfig = try C.created(.load, "conversation config") { litert_lm_conversation_config_create($0) }
            defer { litert_lm_conversation_config_delete(convConfig) }
            let sessionConfig = try C.created(.load, "session config") { litert_lm_session_config_create($0) }
            defer { litert_lm_session_config_delete(sessionConfig) }

            try C.check(.load, "max output") { litert_lm_session_config_set_max_output_tokens(sessionConfig, 32) }
            let sampler = try C.created(.load, "sampler") { litert_lm_sampler_params_create(kLiteRtLmSamplerTypeTopP, $0) }
            defer { litert_lm_sampler_params_delete(sampler) }
            try C.check(.load, "top-k") { litert_lm_sampler_params_set_top_k(sampler, 1) }
            try C.check(.load, "top-p") { litert_lm_sampler_params_set_top_p(sampler, 1.0) }
            try C.check(.load, "temperature") { litert_lm_sampler_params_set_temperature(sampler, 0.0) }
            try C.check(.load, "seed") { litert_lm_sampler_params_set_seed(sampler, 0) }
            try C.check(.load, "sampler") { litert_lm_session_config_set_sampler_params(sessionConfig, sampler) }
            try C.check(.load, "session") { litert_lm_conversation_config_set_session_config(convConfig, sessionConfig) }
            return try C.created(.load, "conversation") { litert_lm_conversation_create(engine, convConfig, $0) }
        }

        let convA = try makeConversation()
        defer { litert_lm_conversation_delete(convA) }

        let convB: OpaquePointer
        do { convB = try makeConversation() } catch {
            XCTFail("SECOND live conversation on one engine could not be created — " +
                    "the C API still enforces one conversation per engine: \(error)")
            return
        }
        defer { litert_lm_conversation_delete(convB) }

        /// Send one user turn and return the model's text.
        func send(_ conversation: OpaquePointer, _ text: String) throws -> String {
            let payload: [String: Any] = ["role": "user", "content": text]
            guard let data = try? JSONSerialization.data(withJSONObject: payload),
                  let msgJson = String(data: data, encoding: .utf8) else { return "" }
            let response = try C.created(.execute, "send") {
                litert_lm_conversation_send_message(conversation, msgJson, nil, nil, $0)
            }
            defer { litert_lm_json_response_delete(response) }
            guard let raw = try C.read(.execute, "reply", nil, { litert_lm_json_response_get_string(response, $0) })
            else { return "" }
            return extractTextFromResponseForTest(String(cString: raw))
        }

        // Interleave: seed A, advance B, then ask A about its own fact.
        let ackA = try send(convA, "My lucky number is 47. Acknowledge briefly.")
        print("[integration][2807] A ack: \(ackA)")
        let tokensAfterA = HybridLiteRTLM.tokenCount(convA)

        let ackB = try send(convB, "My favorite animal is the axolotl. Acknowledge briefly.")
        print("[integration][2807] B ack: \(ackB)")
        let answerB = try send(convB, "What is my favorite animal? One word.")
        print("[integration][2807] B recall: \(answerB)")

        // B must actually have advanced, or A's recall proves nothing.
        XCTAssertTrue(answerB.lowercased().contains("axolotl"),
                      "conversation B did not carry its own turn — test would be vacuous: \(answerB)")

        let answerA = try send(convA, "What is my lucky number? Reply with just the number.")
        let tokensAfterRecall = HybridLiteRTLM.tokenCount(convA)
        print("[integration][2807] A recall: \(answerA)")
        print("[integration][2807] A token count: after seed \(tokensAfterA), after recall \(tokensAfterRecall)")

        XCTAssertTrue(answerA.contains("47"),
                      "INTERLEAVED RECALL FAILED — conversation A lost its state after B generated. " +
                      "Got: \(answerA)")
    }
}

/// A value the engine's callback thread writes and the test reads.
final class LockedBox<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: T
    init(_ value: T) { stored = value }
    var value: T {
        get { lock.lock(); defer { lock.unlock() }; return stored }
        set { lock.lock(); defer { lock.unlock() }; stored = newValue }
    }
}

private extension HybridLiteRTLMIntegrationTests {
    /// The context's token count, 0 while it is unknown, as after a reset with a transcript.
    func knownCount(_ bridge: HybridLiteRTLM) throws -> Double {
        max(0, try bridge.getContextTokenCount())
    }

    /// The engine's benchmark turn counts for `bridge`'s conversation (exactStats),
    /// read on its queue once the work queued so far has run.
    func engineTurns(_ bridge: HybridLiteRTLM) async -> HybridLiteRTLM.EngineTurnMark? {
        await withCheckedContinuation { done in
            bridge.queue.async { done.resume(returning: (try? bridge.conversation?.get()).flatMap(HybridLiteRTLM.engineTurnMark)) }
        }
    }

    /// Wait until every engine that close() or unload() has queued for
    /// freeing so far is gone.
    func awaitTeardowns() async {
        let mark = Teardowns.mark()
        await withCheckedContinuation { (done: CheckedContinuation<Void, Never>) in
            DispatchQueue.global().async {
                Teardowns.wait(through: mark)
                done.resume()
            }
        }
    }

    /// Minimal text extraction for the raw C-API tests (the wrapper's own helper
    /// lives on HybridLiteRTLM, which these tests bypass).
    func extractTextFromResponseForTest(_ json: String) -> String {
        guard let data = json.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return json
        }
        if let text = obj["content"] as? String { return text }
        if let parts = obj["content"] as? [[String: Any]] {
            return parts.compactMap { $0["text"] as? String }.joined()
        }
        return json
    }
}
