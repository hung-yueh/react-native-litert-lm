//
//  HybridLiteRTLM+Execute.swift
//  react-native-litert-lm
//
//  Unified inference pipeline (execute). JS routes via src/inferenceRouting.ts;
//  legacy send* methods below delegate here for direct native hybrid access.
//

import Foundation
import UIKit
import NitroModules
import CLiteRTLM

/// A `MultimodalPart` with its bytes copied: a JS buffer is ours only during the call.
struct InputPart {
    let type: PartType
    let text: String?
    let path: String?
    /// The media's bytes, for a part without a path.
    let data: Data?
    let name: String?
    let responseJson: String?

    init(_ part: MultimodalPart) {
        type = part.type
        text = part.text
        path = part.path
        let buffer = part.type == .image ? part.imageBuffer : part.type == .audio ? part.audioBuffer : nil
        data = part.path == nil ? buffer?.toData(copyIfNeeded: true) : nil
        name = part.name
        responseJson = part.responseJson
    }
}

// MARK: - Images

/// Whether LiteRT-LM's image decoder reads the picture's format (as of 0.21).
/// HEIC, WebP, AVIF and TIFF, which pickers hand out too, fail there.
private func engineReads(_ image: UIImage) -> Bool {
    ["public.jpeg", "public.png", "com.compuserve.gif", "com.microsoft.bmp"].contains(image.cgImage?.utType as String? ?? "")
}

/// `image` as a JPEG of at most `maxDimension`. A turned photo keeps its
/// orientation as the JPEG's tag, which the engine applies.
private func engineJPEG(_ image: UIImage, maxDimension: Int = 1024) -> Data? {
    let scale = min(1, CGFloat(maxDimension) / max(image.size.width, image.size.height))
    let size = CGSize(width: image.size.width * scale, height: image.size.height * scale)
    // Drawing it instead would decode a HEIC photo whole: 400 MB for 48 MP
    return image.preparingThumbnail(of: size)?.jpegData(compressionQuality: 0.9)
}

/// A picture's bytes as the engine can take them: unchanged, whatever its
/// size, unless it is in a format only iOS reads, which becomes a JPEG.
func engineImage(_ data: Data) -> Data {
    guard let image = UIImage(data: data), !engineReads(image) else { return data }
    return engineJPEG(image) ?? data
}

// MARK: - Execute pipeline

extension HybridLiteRTLM {

    /// Only used when legacy native *Async methods are invoked directly (not via createLLM JS proxy).
    func executeVoid(
        parts: [MultimodalPart],
        onToken: @escaping (_ token: String, _ done: Bool) -> Void
    ) throws -> Promise<Void> {
        let voidPromise = Promise<Void>()
        let resultPromise = try execute(parts: parts, onToken: onToken, options: nil)
        resultPromise
            .then { _ in voidPromise.resolve() }
            .catch { voidPromise.reject(withError: $0) }
        return voidPromise
    }

    public func execute(
        parts: [MultimodalPart],
        onToken: ((_ token: String, _ done: Bool) -> Void)?,
        options: ExecuteOptions?
    ) throws -> Promise<String> {
        let input = parts.map(InputPart.init)
        // The conversation this message belongs to
        let epoch = withSnapshot { $0.epoch }
        return Promise.parallel(queue) {
            try self.generate(input, onToken: onToken, options: options, epoch: epoch)
        }
    }

    /// One message, from its parts to its turn in the transcript. On `queue`.
    private func generate(
        _ parts: [InputPart],
        onToken: ((_ token: String, _ done: Bool) -> Void)?,
        options: ExecuteOptions?,
        epoch: Int
    ) throws -> String {
        try requireValid(parts, options)
        var tempFiles: [String] = []
        defer { tempFiles.forEach { try? FileManager.default.removeItem(atPath: $0) } }
        // Media first, so a missing file is named even when no model is loaded.
        let input = try inputOf(parts, &tempFiles)
        let conversation = try self.conversation(for: options, epoch: epoch)
        try requireEncoders(parts)
        let args = try makeOptionalArgs(options)
        defer { if let args = args { litert_lm_conversation_optional_args_delete(args) } }
        // exactStats: the engine's turns so far; this message's are the next ones.
        let mark = config?.exactStats == true ? Self.engineTurnMark(conversation) : nil

        let startTime = Date()
        defer { withSnapshot { $0.generating = nil } }
        let reply: String, endTime: Date, firstTokenTime: Date?
        do {
            try startGenerating(in: conversation, epoch: epoch)
            if let onToken = onToken {
                let stream = ReplyStream(onToken: onToken)
                try LiteRTLMNativeError.check(.execute, "Failed to start streaming") {
                    litert_lm_conversation_send_message_stream(
                        conversation, input.message, nil, args,
                        ReplyStream.callback, Unmanaged.passUnretained(stream).toOpaque())
                }
                // Also waits until the engine has taken a reply in again without
                // its thought. With singleThreadedExecution, this runs the stream.
                litert_lm_conversation_wait_until_done(conversation)
                try stream.wait()
                reply = stream.text
                endTime = stream.endTime
                // All of the budget went to thinking, say: no first token, so 0, as on Android.
                firstTokenTime = stream.firstTokenTime ?? startTime
            } else {
                let response = try LiteRTLMNativeError.created(.execute, "Inference failed") {
                    litert_lm_conversation_send_message(conversation, input.message, nil, args, $0)
                }
                defer { litert_lm_json_response_delete(response) }
                let json = try LiteRTLMNativeError.read(.execute, "Failed to read the reply", nil) {
                    litert_lm_json_response_get_string(response, $0)
                }
                reply = EngineMessage(json: json.map { String(cString: $0) } ?? "").text
                endTime = Date()
                firstTokenTime = nil
            }
        } catch let error as LiteRTLMNativeError {
            // A cancel is a deliberate stop, not a failure to show in the text.
            onToken?(error.status == "CANCELLED" ? "" : "Error: \(error.message)", true)
            throw error
        }

        let response = reply.trimmingCharacters(in: .whitespacesAndNewlines)
        let stats = Self.generationStats(
            engine: mark.flatMap { Self.engineTurn(conversation, since: $0) },
            prompt: input.turns.map(\.content).joined(),
            response: response,
            totalTime: endTime.timeIntervalSince(startTime),
            streamedFirstToken: firstTokenTime?.timeIntervalSince(startTime)
        )
        // Tool calls move out of the text into structured toolCalls.
        let (text, calls) = Self.splitToolCalls(response)
        let turn = Message(role: .model, content: text, toolCalls: calls.isEmpty ? nil : calls, toolName: nil)
        let tokens = Self.tokenCount(conversation)
        withSnapshot { s in
            // Not once a reset, load, unload() or close() has ended the conversation.
            guard s.epoch == epoch else { return }
            s.history += input.turns + [turn]
            s.stats = stats
            s.contextTokens = tokens
        }
        onToken?("", true)
        return response
    }

    /// From here on `cancelGeneration()` reaches the message.
    private func startGenerating(in conversation: OpaquePointer, epoch: Int) throws {
        let isCurrent: Bool = withSnapshot { s in
            guard s.epoch == epoch else { return false }
            s.generating = (conversation, epoch)
            return true
        }
        guard isCurrent else { throw Self.conversationEnded }
    }

    /// Refuses a message whose conversation has ended.
    static var conversationEnded: LiteRTLMNativeError {
        LiteRTLMNativeError(
            .execute, status: "CANCELLED", code: "INFERENCE_CANCELLED",
            "The conversation was reset or the model unloaded before this message ran.")
    }

    // MARK: - Input

    /// Refuses parts and options that can't make a message, before anything runs.
    private func requireValid(_ parts: [InputPart], _ options: ExecuteOptions?) throws {
        func invalid(_ detail: String) -> LiteRTLMNativeError {
            LiteRTLMNativeError(.execute, status: "INVALID_ARGUMENT", code: "INVALID_INPUT", detail)
        }
        // The engine would fail the message for it without saying it was the schema
        if let schema = options?.responseSchema,
           (try? JSONSerialization.jsonObject(with: Data(schema.utf8), options: .fragmentsAllowed)) == nil {
            throw invalid("responseSchema is not valid JSON")
        }
        // Without a model, that is what to report
        if options?.responseSchema != nil || options?.responseRegex != nil,
           conversation != nil, config?.enableStructuredOutput != true {
            throw LiteRTLMNativeError(
                .execute, status: "FAILED_PRECONDITION", code: "INVALID_CONFIG",
                "responseSchema/responseRegex require enableStructuredOutput: true in the loadModel() config.")
        }
        // A tool-result message is a 'tool' turn: results only, each naming its tool.
        let results = parts.filter { $0.type == .toolresult }
        if !results.isEmpty && results.count != parts.count {
            throw invalid("A message of tool results takes only toolResult parts; send any text in the next message.")
        }
        if results.contains(where: { ($0.name ?? "").isEmpty }) {
            throw invalid("A toolResult part needs the name of the tool it answers.")
        }
        if let part = parts.first(where: { [.image, .audio].contains($0.type) && $0.path == nil && $0.data == nil }) {
            throw invalid("\(part.type == .image ? "Image" : "Audio") part needs a path or a buffer")
        }
    }

    private func requireEncoders(_ parts: [InputPart]) throws {
        let missing: String
        if !hasVisionEncoder && parts.contains(where: { $0.type == .image }) {
            missing = "vision"
        } else if !hasAudioEncoder && parts.contains(where: { $0.type == .audio }) {
            missing = "audio"
        } else {
            return
        }
        throw LiteRTLMNativeError(
            .execute, status: "FAILED_PRECONDITION", code: "UNSUPPORTED",
            "This model was loaded without its \(missing) encoder. Pass multimodal: true to " +
            "loadModel() (inspectModel() shows whether the bundle has one).")
    }

    /// The engine's message JSON, and the turns the message adds to
    /// getHistory(). Files made for the engine to read are added to
    /// `tempFiles`, for the caller to delete.
    private func inputOf(_ parts: [InputPart], _ tempFiles: inout [String]) throws -> (message: String, turns: [Message]) {
        // One tool turn per result
        let results = parts.filter { $0.type == .toolresult }.map { (name: $0.name ?? "", json: $0.responseJson ?? "null") }
        if !results.isEmpty {
            return (try Self.toolMessageJson(results),
                    results.map { Message(role: .tool, content: $0.json, toolCalls: nil, toolName: $0.name) })
        }

        func mediaFile(_ part: InputPart, _ label: String, _ ext: String) throws -> String {
            if let path = part.path {
                guard FileManager.default.fileExists(atPath: path) else {
                    throw LiteRTLMNativeError(.execute, status: "NOT_FOUND", code: "INVALID_INPUT",
                                              "\(label) file not found: \(path)")
                }
                return path
            }
            let file = try saveDataToTempFile(part.data!, ext: ext)
            tempFiles.append(file)
            return file
        }

        var content: [[String: String]] = []
        var labels: [String] = []
        for part in parts {
            switch part.type {
            case .text:
                content.append(["type": "text", "text": part.text ?? ""])
                labels.append(part.text ?? "")
            case .image:
                let path = try mediaFile(part, "Image", "jpg")
                let enginePath = scaleImageIfNeeded(path)
                if enginePath != path { tempFiles.append(enginePath) }
                content.append(["type": "image", "path": enginePath])
                labels.append("[Image]")
            case .audio:
                content.append(["type": "audio", "path": try mediaFile(part, "Audio", "wav")])
                labels.append("[Audio]")
            case .toolresult:
                break // a message of its own, above
            }
        }
        let onlyText = content.count == 1 ? content[0]["text"] : nil
        let message: [String: Any] = ["role": "user", "content": onlyText ?? content]
        let json = String(decoding: try JSONSerialization.data(withJSONObject: message), as: UTF8.self)
        let turn = labels.joined(separator: " ").trimmingCharacters(in: .whitespaces)
        return (json, [Message(role: .user, content: turn, toolCalls: nil, toolName: nil)])
    }

    /// The picture at `imagePath` as the engine can take it: that file when the
    /// engine reads its format and it is no larger than `maxDimension`, else a
    /// JPEG copy, which the caller deletes. The cap keeps memory down: the engine
    /// decodes a picture whole before it scales it to the model's input.
    func scaleImageIfNeeded(_ imagePath: String, maxDimension: Int = 1024) -> String {
        guard let image = UIImage(contentsOfFile: imagePath) else { return imagePath }
        if engineReads(image), max(image.size.width, image.size.height) <= CGFloat(maxDimension) { return imagePath }
        guard let jpeg = engineJPEG(image, maxDimension: maxDimension) else { return imagePath }
        do {
            return try saveDataToTempFile(jpeg, ext: "jpg")
        } catch {
            NSLog("[LiteRTLM] Failed to write scaled image to temp file: \(error.localizedDescription)")
            return imagePath
        }
    }

    private func saveDataToTempFile(_ data: Data, ext: String) throws -> String {
        let tmp = (NSTemporaryDirectory() as NSString)
            .appendingPathComponent("litert_buf_\(UUID().uuidString).\(ext)")
        try data.write(to: URL(fileURLWithPath: tmp))
        return tmp
    }

    // MARK: - Message options

    /// Build per-message optional args from ExecuteOptions; nil when there
    /// are none. Throws the engine's reason when it rejects one. The caller
    /// frees the result with `litert_lm_conversation_optional_args_delete`.
    func makeOptionalArgs(_ options: ExecuteOptions?) throws -> OpaquePointer? {
        guard let options = options else { return nil }
        let hasPenalty = options.repetitionPenalty != nil
            || options.presencePenalty != nil
            || options.frequencyPenalty != nil
            || options.penaltyWindowSize != nil
        let hasNgram = options.noRepeatNgramSize != nil
            || options.noRepeatNgramWindowSize != nil
        let hasAny = options.maxOutputTokens != nil
            || options.visualTokenBudget != nil
            || options.responseSchema != nil
            || options.responseRegex != nil
            || options.suppressTokens != nil
            || options.thinking != nil
            || hasPenalty
            || hasNgram
        guard hasAny else { return nil }

        func set(_ what: String, _ call: () -> LiteRtLmStatusCode) throws {
            try LiteRTLMNativeError.check(.execute, "Failed to set \(what)", call)
        }
        func create(_ what: String, _ call: (UnsafeMutablePointer<OpaquePointer?>) -> LiteRtLmStatusCode) throws -> OpaquePointer {
            try LiteRTLMNativeError.created(.execute, "Failed to allocate \(what)", call)
        }

        let args = try create("the message options") { litert_lm_conversation_optional_args_create($0) }
        do {
            if let maxOut = options.maxOutputTokens.map({ Int32(js: $0) }) {
                try set("maxOutputTokens \(maxOut)") {
                    litert_lm_conversation_optional_args_set_max_output_tokens(args, maxOut)
                }
            }
            if let budget = options.visualTokenBudget.map({ Int32(js: $0) }) {
                try set("visualTokenBudget \(budget)") {
                    litert_lm_conversation_optional_args_set_visual_token_budget(args, budget)
                }
            }
            // v0.15: constrained decoding. Schema takes precedence over regex.
            if let schema = options.responseSchema {
                try set("responseSchema") {
                    schema.withCString {
                        litert_lm_conversation_optional_args_set_constraint(args, kLiteRtLmConstraintTypeJsonSchema, $0)
                    }
                }
            } else if let regex = options.responseRegex {
                try set("responseRegex") {
                    regex.withCString {
                        litert_lm_conversation_optional_args_set_constraint(args, kLiteRtLmConstraintTypeRegex, $0)
                    }
                }
            }
            // v0.15: per-turn generation controls. Each opaque config is copied by
            // the engine on set, so it is deleted immediately after (same
            // create/set/delete convention as the sampler params).
            if hasPenalty {
                let penalty = try create("a repetition penalty config") { litert_lm_repetition_penalty_config_create($0) }
                defer { litert_lm_repetition_penalty_config_delete(penalty) }
                if let v = options.repetitionPenalty {
                    try set("repetitionPenalty") { litert_lm_repetition_penalty_config_set_repetition_penalty(penalty, Float(v)) }
                }
                if let v = options.presencePenalty {
                    try set("presencePenalty") { litert_lm_repetition_penalty_config_set_presence_penalty(penalty, Float(v)) }
                }
                if let v = options.frequencyPenalty {
                    try set("frequencyPenalty") { litert_lm_repetition_penalty_config_set_frequency_penalty(penalty, Float(v)) }
                }
                if let v = options.penaltyWindowSize {
                    try set("penaltyWindowSize") { litert_lm_repetition_penalty_config_set_window_size(penalty, Int32(js: v)) }
                }
                try set("the repetition penalties") {
                    litert_lm_conversation_optional_args_set_repetition_penalty_config(args, penalty)
                }
            }
            if hasNgram {
                let ngram = try create("a no-repeat n-gram config") { litert_lm_no_repeat_ngram_config_create($0) }
                defer { litert_lm_no_repeat_ngram_config_delete(ngram) }
                if let v = options.noRepeatNgramSize {
                    try set("noRepeatNgramSize") { litert_lm_no_repeat_ngram_config_set_no_repeat_ngram_size(ngram, Int32(js: v)) }
                }
                if let v = options.noRepeatNgramWindowSize {
                    try set("noRepeatNgramWindowSize") { litert_lm_no_repeat_ngram_config_set_window_size(ngram, Int32(js: v)) }
                }
                try set("the no-repeat n-gram config") {
                    litert_lm_conversation_optional_args_set_no_repeat_ngram_config(args, ngram)
                }
            }
            if let tokens = options.suppressTokens {
                let suppress = try create("a suppress-tokens config") { litert_lm_suppress_tokens_config_create($0) }
                defer { litert_lm_suppress_tokens_config_delete(suppress) }
                let ids = tokens.map { Int32(js: $0) }
                try set("suppressTokens") {
                    ids.withUnsafeBufferPointer {
                        litert_lm_suppress_tokens_config_set_suppress_tokens(suppress, $0.baseAddress, $0.count)
                    }
                }
                try set("the suppressed tokens") {
                    litert_lm_conversation_optional_args_set_suppress_tokens_config(args, suppress)
                }
            }
            if let thinking = options.thinking {
                let thinkingConfig = try create("a thinking config") { litert_lm_thinking_config_create($0) }
                defer { litert_lm_thinking_config_delete(thinkingConfig) }
                try set("thinking.enabled") {
                    litert_lm_thinking_config_set_enable_thinking(thinkingConfig, thinking.enabled ?? true)
                }
                if let budget = thinking.tokenBudget.map({ Int32(js: $0) }) {
                    try set("thinking.tokenBudget \(budget)") {
                        litert_lm_thinking_config_set_thinking_token_budget(thinkingConfig, budget)
                    }
                }
                try set("the thinking options") {
                    litert_lm_conversation_optional_args_set_thinking_config(args, thinkingConfig)
                }
            }
        } catch {
            litert_lm_conversation_optional_args_delete(args)
            throw error
        }
        return args
    }

    // MARK: - Stats

    /// The engine's numbers for one message (`LLMConfig.exactStats`).
    struct EngineTurn {
        let promptTokens: Int
        let prefillTokensPerSecond: Double
        let completionTokens: Int
        let decodeTokensPerSecond: Double
    }

    /// How many prefill and decode turns a conversation's benchmark holds.
    struct EngineTurnMark {
        let prefillTurns: Int
        let decodeTurns: Int
    }

    /// Read `conversation`'s benchmark info (benchmark mode only).
    private static func withBenchmarkInfo<T>(_ conversation: OpaquePointer, _ body: (OpaquePointer) throws -> T?) -> T? {
        guard let info = try? LiteRTLMNativeError.created(.execute, "Failed to read the benchmark info", {
            litert_lm_conversation_get_benchmark_info(conversation, $0)
        }) else { return nil }
        defer { litert_lm_benchmark_info_delete(info) }
        return (try? body(info)) ?? nil
    }

    private static func turnCounts(_ info: OpaquePointer) throws -> EngineTurnMark {
        let prefill = try LiteRTLMNativeError.read(.execute, "Failed to count the prefill turns", 0) {
            litert_lm_benchmark_info_get_num_prefill_turns(info, $0)
        }
        let decode = try LiteRTLMNativeError.read(.execute, "Failed to count the decode turns", 0) {
            litert_lm_benchmark_info_get_num_decode_turns(info, $0)
        }
        return EngineTurnMark(prefillTurns: prefill, decodeTurns: decode)
    }

    /// The engine's turn counts before a message is sent, or nil if it can't say.
    static func engineTurnMark(_ conversation: OpaquePointer) -> EngineTurnMark? {
        withBenchmarkInfo(conversation) { try turnCounts($0) }
    }

    /// One message's numbers: the first prefill and decode turns added since
    /// `mark`, or nil if the engine can't say (the stats are then estimated).
    /// The first prefill is the prompt; a reply with a thought adds a second,
    /// of the reply without it.
    static func engineTurn(_ conversation: OpaquePointer, since mark: EngineTurnMark) -> EngineTurn? {
        withBenchmarkInfo(conversation) { info in
            let now = try turnCounts(info)
            guard now.prefillTurns > mark.prefillTurns, now.decodeTurns > mark.decodeTurns else { return nil }
            let prefill = mark.prefillTurns, decode = mark.decodeTurns
            return EngineTurn(
                promptTokens: try LiteRTLMNativeError.read(.execute, "Failed to read a prefill turn", 0) {
                    litert_lm_benchmark_info_get_prefill_token_count_at(info, prefill, $0)
                },
                prefillTokensPerSecond: try LiteRTLMNativeError.read(.execute, "Failed to read a prefill rate", 0) {
                    litert_lm_benchmark_info_get_prefill_tokens_per_sec_at(info, prefill, $0)
                },
                completionTokens: try LiteRTLMNativeError.read(.execute, "Failed to read a decode turn", 0) {
                    litert_lm_benchmark_info_get_decode_token_count_at(info, decode, $0)
                },
                decodeTokensPerSecond: try LiteRTLMNativeError.read(.execute, "Failed to read a decode rate", 0) {
                    litert_lm_benchmark_info_get_decode_tokens_per_sec_at(info, decode, $0)
                }
            )
        }
    }

    /// What getStats() reports for a finished message: the engine's prefill
    /// and decode turns for it when it has them, else about 4 characters per
    /// token, counted in UTF-16 code units as Android and JavaScript count a
    /// string's length. `streamedFirstToken` is nil for a blocking message,
    /// which has no first token to time: that reports its prefill's time, or 0
    /// without the engine's numbers. Seconds in; GenerationStats reports
    /// milliseconds, as documented and as Android does.
    static func generationStats(
        engine: EngineTurn?,
        prompt: String,
        response: String,
        totalTime: TimeInterval,
        streamedFirstToken: TimeInterval?
    ) -> GenerationStats {
        let promptTokens = engine.map { Double($0.promptTokens) } ?? Double(prompt.utf16.count) / 4.0
        let completionTokens = engine.map { Double($0.completionTokens) } ?? Double(response.utf16.count) / 4.0
        var prefillTime = 0.0
        if let engine = engine, engine.prefillTokensPerSecond > 0 {
            prefillTime = Double(engine.promptTokens) / engine.prefillTokensPerSecond
        }
        return GenerationStats(
            promptTokens: promptTokens,
            completionTokens: completionTokens,
            totalTokens: promptTokens + completionTokens,
            timeToFirstToken: (streamedFirstToken ?? prefillTime) * 1000,
            totalTime: totalTime * 1000,
            tokensPerSecond: engine?.decodeTokensPerSecond ?? (totalTime > 0 ? completionTokens / totalTime : 0)
        )
    }
}
