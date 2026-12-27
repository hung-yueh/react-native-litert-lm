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



// MARK: - Preprocessed parts for thread-safety

struct PreprocessedPart {
    enum Kind {
        case text(String)
        case imagePath(String)
        case imageData(Data)
        case audioPath(String)
        case audioData(Data)
        /// A tool's result: its name and the result as JSON.
        case toolResult(name: String, json: String)
    }
    let kind: Kind
    let label: String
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
        let promise = Promise<String>()
        // The conversation this message belongs to (see Snapshot.epoch).
        let epoch = withSnapshot { $0.epoch }

        // Structured output needs the constraint provider, which is initialized
        // at conversation creation — fail fast with an actionable error.
        if (options?.responseSchema != nil || options?.responseRegex != nil) && !enableStructuredOutput {
            promise.reject(withError: LiteRTLMNativeError(
                .execute, status: "FAILED_PRECONDITION", code: "INVALID_CONFIG",
                "responseSchema/responseRegex require enableStructuredOutput: true in the loadModel() config."))
            return promise
        }

        // Preprocess all JSI-bound data on the caller thread synchronously
        var preprocessed: [PreprocessedPart] = []
        func refuseEmpty(_ label: String) -> Promise<String> {
            promise.reject(withError: LiteRTLMNativeError(
                .execute, status: "INVALID_ARGUMENT", code: "INVALID_INPUT", "\(label) part needs a path or a buffer"))
            return promise
        }
        for part in parts {
            switch part.type {
            case .text:
                let txt = part.text ?? ""
                preprocessed.append(PreprocessedPart(kind: .text(txt), label: txt))
            case .image:
                if let path = part.path {
                    preprocessed.append(PreprocessedPart(kind: .imagePath(path), label: "[Image]"))
                } else if let buf = part.imageBuffer {
                    let data = buf.toData(copyIfNeeded: true)
                    preprocessed.append(PreprocessedPart(kind: .imageData(data), label: "[Image]"))
                } else {
                    return refuseEmpty("Image")
                }
            case .audio:
                if let path = part.path {
                    preprocessed.append(PreprocessedPart(kind: .audioPath(path), label: "[Audio]"))
                } else if let buf = part.audioBuffer {
                    let data = buf.toData(copyIfNeeded: true)
                    preprocessed.append(PreprocessedPart(kind: .audioData(data), label: "[Audio]"))
                } else {
                    return refuseEmpty("Audio")
                }
            case .toolresult:
                preprocessed.append(PreprocessedPart(
                    kind: .toolResult(name: part.name ?? "", json: part.responseJson ?? "null"), label: ""))
            }
        }

        // A tool-result message is a 'tool' turn: results only, each naming its tool.
        let toolResults: [(name: String, json: String)] = preprocessed.compactMap {
            if case .toolResult(let name, let json) = $0.kind { return (name, json) }
            return nil
        }
        if !toolResults.isEmpty {
            if toolResults.count != preprocessed.count {
                promise.reject(withError: LiteRTLMNativeError(
                    .execute, status: "INVALID_ARGUMENT", code: "INVALID_INPUT",
                    "A message of tool results takes only toolResult parts; send any text in the next message."))
                return promise
            }
            if toolResults.contains(where: { $0.name.isEmpty }) {
                promise.reject(withError: LiteRTLMNativeError(
                    .execute, status: "INVALID_ARGUMENT", code: "INVALID_INPUT",
                    "A toolResult part needs the name of the tool it answers."))
                return promise
            }
        }

        let userLabel = preprocessed.map { $0.label }.joined(separator: " ").trimmingCharacters(in: .whitespaces)
        // What this message adds to getHistory(): one user turn, or one tool turn per result.
        let inputTurns: [Message] = toolResults.isEmpty
            ? [Message(role: .user, content: userLabel, toolCalls: nil, toolName: nil)]
            : toolResults.map { Message(role: .tool, content: $0.json, toolCalls: nil, toolName: $0.name) }

        queue.async {
            // Reset, closed or reloaded since this call: the message belonged
            // to a conversation that no longer exists.
            guard self.withSnapshot({ $0.epoch }) == epoch else {
                promise.reject(withError: LiteRTLMNativeError(
                    .execute, status: "CANCELLED", code: "INFERENCE_CANCELLED",
                    "The conversation was reset or the model unloaded before this message ran."))
                return
            }

            // Validate and materialize media inputs first so callers get a
            // specific file-not-found error even when no model is loaded.
            let payload: (json: String, tempFiles: [String])
            do { payload = try self.buildExecutePayload(preprocessed) }
            catch { promise.reject(withError: error); return }

            let msgJson = payload.json
            let tempFiles = payload.tempFiles
            let cleanup = { tempFiles.forEach { try? FileManager.default.removeItem(atPath: $0) } }

            guard let conversation = self.conversation else {
                cleanup()
                // A failed resetConversation() leaves no conversation; say why.
                promise.reject(withError: self.conversationFailure ?? LiteRTLMNativeError(
                    .execute, status: "FAILED_PRECONDITION", code: "MODEL_NOT_LOADED",
                    "No model loaded. Call loadModel() first."))
                return
            }

            if let missing = self.missingEncoder(for: preprocessed) {
                cleanup()
                promise.reject(withError: LiteRTLMNativeError(
                    .execute, status: "FAILED_PRECONDITION", code: "UNSUPPORTED",
                    "This model was loaded without its \(missing) encoder. Pass multimodal: true to " +
                    "loadModel() (inspectModel() shows whether the bundle has one)."))
                return
            }

            // exactStats: this message's numbers are the engine's first turns
            // added after this point, so a stream still generating ends first.
            if self.exactStats {
                self.awaitStreams()
                // A reset or close during the wait cancelled this conversation.
                guard self.withSnapshot({ $0.epoch }) == epoch else {
                    cleanup()
                    promise.reject(withError: LiteRTLMNativeError(
                        .execute, status: "CANCELLED", code: "INFERENCE_CANCELLED",
                        "The conversation was reset or the model unloaded before this message ran."))
                    return
                }
            }

            if let onToken = onToken {
                self.runExecuteStreaming(
                    conversation: conversation,
                    msgJson: msgJson,
                    inputTurns: inputTurns,
                    epoch: epoch,
                    onToken: onToken,
                    promise: promise,
                    cleanup: cleanup,
                    options: options
                )
            } else {
                self.runExecuteBlocking(
                    conversation: conversation,
                    msgJson: msgJson,
                    inputTurns: inputTurns,
                    epoch: epoch,
                    promise: promise,
                    cleanup: cleanup,
                    options: options
                )
            }
        }

        return promise
    }

    // MARK: - Payload / media

    /// The encoder a media part needs that the live engine lacks, if any.
    private func missingEncoder(for parts: [PreprocessedPart]) -> String? {
        for part in parts {
            switch part.kind {
            case .imagePath, .imageData: if !hasVisionEncoder { return "vision" }
            case .audioPath, .audioData: if !hasAudioEncoder { return "audio" }
            case .text, .toolResult: continue
            }
        }
        return nil
    }

    private func validateMediaPath(_ path: String, label: String) throws {
        if !FileManager.default.fileExists(atPath: path) {
            throw LiteRTLMNativeError(.execute, status: "NOT_FOUND", code: "INVALID_INPUT",
                                      "\(label) file not found: \(path)")
        }
    }

    private func buildExecutePayload(_ preprocessed: [PreprocessedPart]) throws -> (json: String, tempFiles: [String]) {
        // execute() admits tool results only as a message of their own.
        let toolResults: [(name: String, json: String)] = preprocessed.compactMap {
            if case .toolResult(let name, let json) = $0.kind { return (name, json) }
            return nil
        }
        if !toolResults.isEmpty {
            return (try Self.toolMessageJson(toolResults), [])
        }

        struct Desc { let kind: String; let text: String?; let file: String? }
        var descs: [Desc] = []
        var temps: [String] = []

        do {
            for part in preprocessed {
                switch part.kind {
                case .toolResult:
                    continue
                case .text(let text):
                    descs.append(Desc(kind: "text", text: text, file: nil))
                case .imagePath(let path):
                    try validateMediaPath(path, label: "Image")
                    let scaled = scaleImageIfNeeded(path)
                    if scaled != path { temps.append(scaled) }
                    descs.append(Desc(kind: "image", text: nil, file: scaled))
                case .imageData(let data):
                    let raw = try saveDataToTempFile(data, ext: "jpg")
                    temps.append(raw)
                    let scaled = scaleImageIfNeeded(raw)
                    if scaled != raw { temps.append(scaled) }
                    descs.append(Desc(kind: "image", text: nil, file: scaled))
                case .audioPath(let path):
                    try validateMediaPath(path, label: "Audio")
                    descs.append(Desc(kind: "audio", text: nil, file: path))
                case .audioData(let data):
                    let raw = try saveDataToTempFile(data, ext: "wav")
                    temps.append(raw)
                    descs.append(Desc(kind: "audio", text: nil, file: raw))
                }
            }
        } catch {
            temps.forEach { try? FileManager.default.removeItem(atPath: $0) }
            throw error
        }

        if descs.count == 1 && descs[0].kind == "text" {
            let payload: [String: Any] = ["role": "user", "content": descs[0].text ?? ""]
            let data = try JSONSerialization.data(withJSONObject: payload, options: [])
            if let jsonString = String(data: data, encoding: .utf8) {
                return (jsonString, temps)
            }
        }

        var contents: [[String: String]] = []
        for d in descs {
            if d.kind == "text" {
                contents.append(["type": "text", "text": d.text ?? ""])
            } else if d.kind == "image" {
                contents.append(["type": "image", "path": d.file ?? ""])
            } else {
                contents.append(["type": "audio", "path": d.file ?? ""])
            }
        }

        let payload: [String: Any] = ["role": "user", "content": contents]
        let data = try JSONSerialization.data(withJSONObject: payload, options: [])
        guard let jsonString = String(data: data, encoding: .utf8) else {
            throw LiteRTLMNativeError(.execute, status: "INTERNAL", "Failed to encode the message payload")
        }
        return (jsonString, temps)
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

    // MARK: - Streaming / blocking runners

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

    private func runExecuteBlocking(
        conversation: OpaquePointer,
        msgJson: String,
        inputTurns: [Message],
        epoch: Int,
        promise: Promise<String>,
        cleanup: @escaping () -> Void,
        options: ExecuteOptions?
    ) {
        let optionalArgs: OpaquePointer?
        do { optionalArgs = try makeOptionalArgs(options) } catch {
            cleanup()
            promise.reject(withError: error)
            return
        }
        defer { if let optionalArgs = optionalArgs { litert_lm_conversation_optional_args_delete(optionalArgs) } }
        // exactStats: the engine's turns so far; this message's are the next ones.
        if exactStats { awaitEngineRefill(conversation) }
        let mark = exactStats ? Self.engineTurnMark(conversation) : nil
        let startTime = Date()
        let result: String
        do {
            let response = try LiteRTLMNativeError.created(.execute, "Inference failed") {
                litert_lm_conversation_send_message(conversation, msgJson, nil, optionalArgs, $0)
            }
            defer { litert_lm_json_response_delete(response) }
            let json = try LiteRTLMNativeError.read(.execute, "Failed to read the reply", nil) {
                litert_lm_json_response_get_string(response, $0)
            }
            result = json.map {
                extractTextFromResponse(String(cString: $0)).trimmingCharacters(in: .whitespacesAndNewlines)
            } ?? ""
        } catch {
            cleanup()
            promise.reject(withError: error)
            return
        }
        let endTime = Date()

        // litert_lm_conversation_send_message returns after the engine's refill.
        commitExecuteTurn(
            epoch: epoch,
            inputTurns: inputTurns,
            modelResponse: result,
            startTime: startTime,
            endTime: endTime,
            firstTokenTime: nil,
            engineMark: mark,
            conversation: conversation
        )
        cleanup()
        promise.resolve(withResult: result)
    }

    /// Record a finished turn in the transcript and stats. Runs on `queue`.
    /// `endTime` is when the turn finished; `firstTokenTime` is when a streamed
    /// turn's first token reached the callback, nil for a blocking turn.
    /// `engineMark` (with `exactStats`) is the engine's turn count from before
    /// the message was sent; its numbers are read here, on `queue`, never in a
    /// stream callback (the engine forbids it, c/engine.h "Threading model").
    /// `conversation` is the one the turn ran in; alive while the epoch holds.
    func commitExecuteTurn(
        epoch: Int,
        inputTurns: [Message],
        modelResponse: String,
        startTime: Date,
        endTime: Date,
        firstTokenTime: Date?,
        engineMark: EngineTurnMark?,
        conversation: OpaquePointer?
    ) {
        // The conversation was reset or closed while this turn ran: it
        // belongs to neither the new transcript nor the new stats. (A reset
        // moves the epoch before it queues the deletion behind this block,
        // so with the epoch unchanged the conversation is still alive.)
        guard withSnapshot({ $0.epoch }) == epoch else { return }
        var engine: EngineTurn?
        if let mark = engineMark, let conversation = conversation {
            engine = Self.engineTurn(conversation, since: mark)
        }
        let stats = Self.generationStats(
            engine: engine,
            prompt: inputTurns.map(\.content).joined(),
            response: modelResponse,
            totalTime: endTime.timeIntervalSince(startTime),
            streamedFirstToken: firstTokenTime?.timeIntervalSince(startTime)
        )
        // Tool calls move out of the text into structured toolCalls.
        let (text, calls) = Self.splitToolCalls(modelResponse)
        let reply = Message(role: .model, content: text, toolCalls: calls.isEmpty ? nil : calls, toolName: nil)
        let contextTokens = conversation.map(Self.tokenCount) ?? -1
        withSnapshot { s in
            guard s.epoch == epoch else { return }
            s.stats = stats
            s.history.append(contentsOf: inputTurns)
            s.history.append(reply)
            s.contextTokens = contextTokens
        }
    }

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

    /// Read `conversation`'s benchmark info (benchmark mode only). On `queue`:
    /// through 0.19.1 GetBenchmarkInfo takes the session's lock, so a stream
    /// callback must never call it during a decode.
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
    /// The first prefill is the prompt. LiteRT-LM 0.20 prefills the reply
    /// again without its thought after the message completes. A blocking
    /// message returns after that second prefill; after a stream,
    /// `awaitEngineRefill` waits for it.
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
