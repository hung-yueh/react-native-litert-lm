//
//  HybridLiteRTLM.swift
//  react-native-litert-lm
//
//  Created by Antigravity on 2026-05-19.
//  Copyright © 2026 Margelo. All rights reserved.
//

import Foundation
import NitroModules
import CLiteRTLM
import os

/// Everything that uses the engine runs on `queue`, in call order. A call that
/// ends a conversation (a reset, a load, unload(), close()) switches what JS
/// sees at once, cancels a message still generating and queues the rest, so no
/// call waits for the engine. The Android class works the same way.
public class HybridLiteRTLM: HybridLiteRTLMSpec_base, HybridLiteRTLMSpec_protocol {

    // MARK: - State the JS thread reads

    /// What the JS thread sees. Reading it never waits for engine work.
    struct Snapshot {
        /// A model is loaded and nothing has been called since that ends it.
        var isLoaded = false
        /// The completed turns.
        var history: [Message] = []
        /// The last completed message's, zeros without one.
        var stats = GenerationStats.zero
        /// Tokens in the conversation as of its last completed message, -1 when unknown.
        var contextTokens: Double = -1
        /// The model of the latest loadModel().
        var modelPath: String?
        var modelSizeBytes = 0
        /// The loaded engine may only be used on `queue` (LLMConfig.singleThreadedExecution).
        var singleThreaded = false
        /// Moves whenever the conversation ends; a message sent before that
        /// doesn't run, or is cancelled.
        var epoch = 0
        /// Moves whenever the model ends; a load that another call has
        /// overtaken isn't put in service.
        var lifecycle = 0
        /// Set by close(): the instance loads nothing after it.
        var closed = false
        /// The conversation a message is running in, and that message's epoch:
        /// from just before it is sent until it has returned.
        var generating: (conversation: OpaquePointer, epoch: Int)?
        var memoryWarningCallback: ((MemoryWarningLevel, MemoryUsage) -> Void)?
        var memoryPressureSource: DispatchSourceMemoryPressure?

        /// A conversation of `transcript`. The engine's follows on `queue`.
        mutating func startConversation(_ transcript: [Message], tokens: Double) {
            epoch += 1
            history = transcript
            stats = .zero
            contextTokens = tokens
        }

        /// No model. `queue` replaces or frees the engine.
        mutating func endModel() {
            lifecycle += 1
            isLoaded = false
            modelPath = nil
            modelSizeBytes = 0
            startConversation([], tokens: -1)
        }
    }
    private let snapshotLock = NSLock()
    private var snapshot = Snapshot()

    /// Read or update the snapshot. Keep the body short: it runs under a lock
    /// the JS thread takes. litert_lm_conversation_cancel_process(), which
    /// doesn't wait, is the only engine call made in one.
    @discardableResult
    func withSnapshot<T>(_ body: (inout Snapshot) -> T) -> T {
        snapshotLock.lock()
        defer { snapshotLock.unlock() }
        return body(&snapshot)
    }

    // MARK: - The engine, used on `queue`

    /// Serial queue for all engine work. A message holds it until its reply is
    /// complete, so nothing the JS thread calls may wait on it.
    let queue = DispatchQueue(label: "dev.litert.engine", qos: .userInteractive)

    /// The live conversation, or why the last reset couldn't create one, which
    /// the next message reports. Nil without a model.
    private(set) var conversation: Result<OpaquePointer, Error>?

    /// A message with a constraint has run in `conversation`; see `conversation(for:epoch:)`.
    private var constrained = false

    let modelStore = HybridModelStore()

    /// Opaque pointer to the LiteRT LM C Engine. Written on `queue` under
    /// `engineLock`, which countTokens() holds while it uses the engine.
    private var engine: OpaquePointer?
    private let engineLock = NSLock()

    /// Memory-pressure events run here, so they arrive even while `queue` is
    /// busy with a load or a generation.
    private let memoryQueue = DispatchQueue(label: "dev.litert.engine.memory", qos: .utility)

    /// The latest load's config. A setting it leaves out takes its default where
    /// it is used, so no load inherits one from the load before it.
    private(set) var config: LLMConfig?
    /// What the latest load asked for; CPU once a failed GPU/NPU init fell back to it. Readable by tests.
    private(set) var backend: Backend = .cpu
    /// Whether the loaded bundle ships a drafter (e.g. Gemma 4's MTP). Without
    /// one, a request to speculate is skipped.
    private var bundleHasDrafter = false
    /// Encoders the live engine was created with; execute() rejects media
    /// parts for a missing one with a typed error instead of an engine failure.
    private(set) var hasVisionEncoder = false
    private(set) var hasAudioEncoder = false

    /// Actual model weight size to inform the JS engine's garbage collection.
    public var memorySize: Int {
        withSnapshot { $0.modelSizeBytes }
    }

    deinit {
        stopMemoryPressureMonitoring()
        freeEngine()
    }

    // MARK: - Core Hybrid Object API

    public func isReady() throws -> Bool {
        withSnapshot { $0.isLoaded }
    }

    public func getHistory() throws -> [Message] {
        withSnapshot { $0.history }
    }

    /// Returns at once. The transcript and stats switch immediately, a message
    /// still generating in the old conversation is cancelled, and `queue`
    /// replaces the conversation before any message sent after this call. A
    /// failure to create the new conversation is reported by the next execute().
    public func resetConversation(
        historyJson: String?,
        systemPrompt: String?,
        speculativeDecoding: Bool? = nil,
        speculativeDecodingMode: SpeculativeDecodingMode? = nil
    ) throws {
        // The mode wins over the boolean; unset inherits the engine's.
        let speculative = SpeculativeDecodingMode.resolve(speculativeDecodingMode, legacy: speculativeDecoding)
        let transcript = Self.parseTranscript(historyJson)
        let epoch: Int = withSnapshot { s in
            // The engine takes a transcript in with the next message; what it
            // holds is unknown until then.
            s.startConversation(transcript, tokens: s.isLoaded && transcript.isEmpty ? 0 : -1)
            return s.epoch
        }
        cancelGeneration()
        queue.async {
            // Skip it if a newer reset, close or load has superseded it.
            guard self.withSnapshot({ $0.epoch }) == epoch else { return }
            self.replaceConversation(transcript, systemPrompt: systemPrompt, speculativeDecoding: speculative)
        }
    }

    public func getStats() throws -> GenerationStats {
        withSnapshot { $0.stats }
    }

    /// The one engine call made off `queue`: tokenizing reads only the
    /// tokenizer, so it needn't wait behind a generation. `engineLock` keeps
    /// the engine from being freed meanwhile.
    ///
    /// With `singleThreadedExecution` the engine must only be called from
    /// one thread at a time (c/engine.h "Threading model"), so it tokenizes
    /// on `queue` instead. The JS thread never waits there for long: while a
    /// message is generating, this gives up after a moment and returns -1.
    public func countTokens(text: String) throws -> Double {
        let (isLoaded, singleThreaded) = withSnapshot { ($0.isLoaded, $0.singleThreaded) }
        guard isLoaded else { return -1.0 }
        return singleThreaded ? countTokensOnQueue(text, wait: .milliseconds(50)) : tokenize(text)
    }

    private func tokenize(_ text: String) -> Double {
        engineLock.lock()
        defer { engineLock.unlock() }
        guard let engine = engine,
              let result = try? LiteRTLMNativeError.created(.execute, "Failed to tokenize", {
                  litert_lm_engine_tokenize(engine, text, $0)
              })
        else { return -1.0 }
        defer { litert_lm_tokenize_result_delete(result) }
        let count = try? LiteRTLMNativeError.read(.execute, "Failed to count the tokens", 0) {
            litert_lm_tokenize_result_get_num_tokens(result, $0)
        }
        return count.map(Double.init) ?? -1.0
    }

    /// Tokenize on `queue`, waiting at most `wait` for it to start. Once it
    /// has started it runs to the end (tokenizing is quick); if it hasn't,
    /// it never will, and the count is -1.
    func countTokensOnQueue(_ text: String, wait: DispatchTimeInterval) -> Double {
        final class Request {
            let lock = NSLock()
            var started = false
            var abandoned = false
            var count = -1.0
        }
        let request = Request()
        let done = DispatchSemaphore(value: 0)
        queue.async {
            request.lock.lock()
            if request.abandoned { request.lock.unlock(); return }
            request.started = true
            request.lock.unlock()
            request.count = self.tokenize(text)
            done.signal()
        }
        if done.wait(timeout: .now() + wait) == .timedOut {
            request.lock.lock()
            let started = request.started
            if !started { request.abandoned = true }
            request.lock.unlock()
            if !started { return -1.0 }
            done.wait()
        }
        return request.count
    }

    /// Tokens in `conversation`'s context (KV cache), or -1 when the engine
    /// can't say. On `queue`.
    static func tokenCount(_ conversation: OpaquePointer) -> Double {
        let count = try? LiteRTLMNativeError.read(.execute, "Failed to count the context's tokens", 0) {
            litert_lm_conversation_get_token_count(conversation, $0)
        }
        return count.map(Double.init) ?? -1
    }
    
    public func getMemoryUsage() throws -> MemoryUsage {
        Self.processMemoryUsage()
    }

    /// Process memory, shared with the embedder (one app, one memory budget).
    static func processMemoryUsage() -> MemoryUsage {
        var residentBytes: Double = 0.0
        var nativeHeapBytes: Double = 0.0
        
        // Retrieve process resident set size (RSS) via Mach basic task info
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size / MemoryLayout<integer_t>.size)
        let kerr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
            }
        }
        
        if kerr == KERN_SUCCESS {
            residentBytes = Double(info.resident_size)
            nativeHeapBytes = Double(info.resident_size)
        }
        
        // os_proc_available_memory reports actual headroom available before Jetsam termination (iOS 13+)
        var availableBytes = Double(os_proc_available_memory())
        #if targetEnvironment(simulator)
        if availableBytes == 0 {
            // iOS Simulator fallback: default to 4GB of simulated headroom, minus resident size
            availableBytes = max(0.0, 4.0 * 1024.0 * 1024.0 * 1024.0 - residentBytes)
        }
        #endif
        
        // Flag memory warning at ~200MB remaining headroom
        let isLowMemory = availableBytes < 200.0 * 1024.0 * 1024.0
        
        return MemoryUsage(
            nativeHeapBytes: nativeHeapBytes,
            residentBytes: residentBytes,
            availableMemoryBytes: availableBytes,
            isLowMemory: isLowMemory
        )
    }
    
    /// Tokens in the context as of the last completed turn (-1 when unknown).
    public func getContextTokenCount() throws -> Double {
        withSnapshot { $0.contextTokens }
    }

    /// Reports not-ready at once and cancels a message still generating; the
    /// promise resolves once `queue` has freed the engine.
    public func unload() throws -> Promise<Void> {
        endModel()
        return teardown()
    }

    public func setMemoryWarningCallback(
        onWarning: @escaping (_ level: MemoryWarningLevel, _ usage: MemoryUsage) -> Void
    ) throws {
        withSnapshot { $0.memoryWarningCallback = onWarning }
        startMemoryPressureMonitoring()
    }

    public func clearMemoryWarningCallback() throws {
        withSnapshot { $0.memoryWarningCallback = nil }
        stopMemoryPressureMonitoring()
    }

    private func startMemoryPressureMonitoring() {
        let source: DispatchSourceMemoryPressure? = withSnapshot { s in
            guard s.memoryPressureSource == nil else { return nil }
            let source = DispatchSource.makeMemoryPressureSource(
                eventMask: [.warning, .critical], queue: memoryQueue)
            s.memoryPressureSource = source
            return source
        }
        guard let source = source else { return }
        source.setEventHandler { [weak self, weak source] in
            guard let self = self, let source = source,
                  let callback = self.withSnapshot({ $0.memoryWarningCallback }) else { return }
            let level: MemoryWarningLevel = source.data.contains(.critical) ? .critical : .moderate
            callback(level, Self.processMemoryUsage())
        }
        source.resume()
    }

    private func stopMemoryPressureMonitoring() {
        let source: DispatchSourceMemoryPressure? = withSnapshot { s in
            defer { s.memoryPressureSource = nil }
            return s.memoryPressureSource
        }
        source?.cancel()
    }

    /// Like `unload()`, for good.
    public func close() throws {
        try clearMemoryWarningCallback()
        withSnapshot { $0.closed = true }
        endModel()
        teardown()
    }

    /// No model, as JS sees it, and no message of its conversation runs on.
    /// Queue what replaces or frees the engine.
    private func endModel() {
        withSnapshot { $0.endModel() }
        cancelGeneration()
    }

    /// Frees the engine once the work queued before this is done, then runs
    /// `after`. A load called from now on, on any instance, waits for the
    /// engine to be gone.
    @discardableResult
    private func teardown(then after: @escaping () throws -> Void = {}) -> Promise<Void> {
        let ticket = Teardowns.begin()
        return Promise.parallel(queue) {
            self.freeEngine()
            Teardowns.end(ticket)
            try after()
        }
    }

    /// Cancels the message that is running, if its conversation has ended. The
    /// engine drops a cancel that comes while it has no task for the message
    /// (it is still preparing the input, or between taking that in and
    /// answering), so this repeats it until the message has returned. It never
    /// waits. Only for a conversation about to be replaced or freed: the
    /// engine can't go on with a cancelled one.
    ///
    /// With `singleThreadedExecution` the message runs to its end: the engine
    /// takes no lock in that mode, so a cancel from another thread could crash.
    private func cancelGeneration() {
        let cancelled: Bool = withSnapshot { s in
            guard let message = s.generating, message.epoch != s.epoch, !s.singleThreaded else { return false }
            litert_lm_conversation_cancel_process(message.conversation)
            return true
        }
        guard cancelled else { return }
        DispatchQueue.global(qos: .userInitiated).asyncAfter(deadline: .now() + .milliseconds(50)) {
            self.cancelGeneration()
        }
    }

    // MARK: - Async Operations

    public func loadModel(modelPath: String, config: LLMConfig?) throws -> Promise<Void> {
        endModel()
        let lifecycle: Int = withSnapshot { s in
            s.modelPath = modelPath
            return s.lifecycle
        }
        let teardownsBefore = Teardowns.mark()
        return Promise.parallel(queue) {
            try self.load(modelPath, config, lifecycle: lifecycle, after: teardownsBefore)
        }
    }

    /// The body of `loadModel`. A load that a later loadModel(), unload(),
    /// deleteModel() or close() has overtaken puts no engine in service, and rejects.
    private func load(_ modelPath: String, _ config: LLMConfig?, lifecycle: Int, after teardowns: Int) throws {
        if withSnapshot({ $0.closed }) {
            throw LiteRTLMNativeError(
                .load, status: "FAILED_PRECONDITION", code: "MODEL_NOT_LOADED",
                "This LiteRTLM instance is closed; create a new one with createLLM().")
        }
        freeEngine()
        // An engine another instance closed before this call is still being
        // freed on its own queue; don't hold both in memory.
        Teardowns.wait(through: teardowns)

        // A framework from another C API version must not be called at all.
        try EngineAPI.requireCompatible(.load)
        // A missing file would otherwise burn through every engine attempt
        // below and surface as a generic creation failure.
        guard FileManager.default.fileExists(atPath: modelPath) else {
            throw LiteRTLMNativeError(
                .load, status: "NOT_FOUND", code: "MODEL_NOT_FOUND", "Model file not found: \(modelPath)")
        }

        self.config = config
        let overtaken = LiteRTLMNativeError(
            .load, status: "CANCELLED", code: "MODEL_NOT_LOADED",
            "\(modelPath) was not loaded: the model was unloaded or replaced meanwhile.")
        guard let engine = try createEngine(modelPath, lifecycle: lifecycle) else { throw overtaken }
        engineLock.lock()
        self.engine = engine
        engineLock.unlock()
        replaceConversation()
        if case .failure(let failure) = conversation {
            freeEngine()
            throw failure
        }

        let attributes = try? FileManager.default.attributesOfItem(atPath: modelPath)
        let inService: Bool = withSnapshot { s in
            // Overtaken while the engine was created: the call that did it frees the engine next.
            guard s.lifecycle == lifecycle else { return false }
            s.isLoaded = true
            s.singleThreaded = config?.singleThreadedExecution ?? false
            s.modelSizeBytes = attributes?[.size] as? Int ?? 0
            // A reset called during the load may bring a transcript; its size is unknown.
            if s.history.isEmpty { s.contextTokens = 0 }
            return true
        }
        if !inService { throw overtaken }
    }

    /// An engine for `modelPath` as configured, else a progressively more
    /// conservative one on the CPU. Nil once another call has overtaken the load.
    private func createEngine(_ modelPath: String, lifecycle: Int) throws -> OpaquePointer? {
        backend = config?.backend ?? .cpu
        // The iOS framework has no NPU backend.
        let main = backend == .cpu ? "cpu" : "gpu"

        // Encoders come from the bundle's own metadata: with `multimodal`
        // unset, every encoder the bundle has loads, on the first backend the
        // engine lists for it that this device can run. `multimodal: false`
        // keeps the engine text-only. Only when the metadata is unreadable
        // does 0.7's choice apply (by file name; GPU vision, CPU audio); that
        // fallback is deprecated and goes in 1.0.
        let plan = ModelBundle.encoderPlan(modelPath)
        let wantEncoders = config?.multimodal ?? (plan != nil || Self.legacyMultimodalHint(modelPath))
        let vision = wantEncoders ? (plan == nil ? "gpu" : plan?.vision) : nil
        let audio = wantEncoders ? (plan == nil ? "cpu" : plan?.audio) : nil
        if config?.multimodal == true, let p = plan, p.vision == nil && p.audio == nil {
            NSLog("[LiteRTLM] multimodal: true, but this bundle has no vision or audio encoder — loading text-only")
        }

        // Whether the bundle ships a drafter; without one, speculation is skipped.
        bundleHasDrafter = (try? ModelBundle.read(modelPath))?.hasSpeculativeDecoding ?? false

        // Fails only for a severity the engine doesn't know.
        litert_lm_set_min_log_level(kLiteRtLmLogSeverityWarning)

        // The requested configuration first, then progressively more
        // conservative CPU ones — each distinct attempt tried once, and never
        // with an encoder the caller didn't ask for or the bundle lacks.
        var attempts = [(main: main, vision: vision, audio: audio)]
        for fallback in [
            ("cpu", vision, audio),                                  // keep the encoders' backends
            ("cpu", vision == nil ? nil : "cpu", audio == nil ? nil : "cpu"), // everything on CPU
            ("cpu", nil as String?, nil as String?),                 // text only
        ] where !attempts.contains(where: { $0.main == fallback.0 && $0.vision == fallback.1 && $0.audio == fallback.2 }) {
            attempts.append(fallback)
        }
        /// The engine's own reason for the most recent failed attempt.
        var lastError: LiteRTLMNativeError?
        for (index, attempt) in attempts.enumerated() {
            if withSnapshot({ $0.lifecycle }) != lifecycle { return nil }
            if index == 1 {
                NSLog("[LiteRTLM] %@ engine failed — trying the CPU fallbacks", main.uppercased())
            }
            let settings: OpaquePointer
            do {
                settings = try LiteRTLMNativeError.created(.load, "Invalid engine settings (\(attempt.main))") { out in
                    withOptionalCString(attempt.vision) { visionC in
                        withOptionalCString(attempt.audio) { audioC in
                            litert_lm_engine_settings_create(modelPath, attempt.main, visionC, audioC, out)
                        }
                    }
                }
            } catch let error as LiteRTLMNativeError {
                lastError = error
                continue
            }
            defer { litert_lm_engine_settings_delete(settings) }
            // A setting the engine rejects ends the load: every attempt would
            // fail on it the same way.
            try configureEngineSettings(settings, modelPath: modelPath)
            do {
                let engine = try LiteRTLMNativeError.created(.load, "Failed to create the engine (\(attempt.main))") {
                    litert_lm_engine_create(settings, $0)
                }
                hasVisionEncoder = attempt.vision != nil
                hasAudioEncoder = attempt.audio != nil
                if index > 0 {
                    NSLog("[LiteRTLM] Loaded with the fallback (main %@, vision %@, audio %@)",
                          attempt.main, attempt.vision ?? "none", attempt.audio ?? "none")
                    backend = .cpu
                }
                return engine
            } catch let error as LiteRTLMNativeError {
                lastError = error
            }
        }
        // The last attempt is the most permissive: if even CPU text-only
        // failed, its reason is the real one.
        let reason = lastError!
        throw LiteRTLMNativeError(
            .load, status: reason.status, code: reason.code,
            "\(reason.message) — tried \(main), then the CPU fallbacks")
    }

    // Legacy inference — shapes mirror src/inferenceRouting.ts; JS createLLM routes via execute.
    public func sendMessage(message: String) throws -> Promise<String> {
        try execute(parts: [.textPart(message)], onToken: nil, options: nil)
    }

    public func sendMessageAsync(
        message: String,
        onToken: @escaping (_ token: String, _ done: Bool) -> Void
    ) throws -> Promise<Void> {
        try executeVoid(parts: [.textPart(message)], onToken: onToken)
    }

    public func sendMessageWithImage(message: String, imagePath: String) throws -> Promise<String> {
        try execute(parts: [.textPart(message), .imagePart(imagePath)], onToken: nil, options: nil)
    }

    public func sendMessageWithImageAsync(
        message: String, imagePath: String,
        onToken: @escaping (_ token: String, _ done: Bool) -> Void
    ) throws -> Promise<Void> {
        try executeVoid(parts: [.textPart(message), .imagePart(imagePath)], onToken: onToken)
    }

    public func sendMessageWithAudioAsync(
        message: String, audioPath: String,
        onToken: @escaping (_ token: String, _ done: Bool) -> Void
    ) throws -> Promise<Void> {
        try executeVoid(parts: [.textPart(message), .audioPart(audioPath)], onToken: onToken)
    }

    public func sendMessageWithAudio(message: String, audioPath: String) throws -> Promise<String> {
        try execute(parts: [.textPart(message), .audioPart(audioPath)], onToken: nil, options: nil)
    }

    public func sendMultimodalMessage(parts: [MultimodalPart]) throws -> Promise<String> {
        try execute(parts: parts, onToken: nil, options: nil)
    }

    public func downloadModel(
        url: String,
        fileName: String,
        onProgress: ((Double) -> Void)?
    ) throws -> Promise<String> {
        return try modelStore.downloadFile(
            url: url,
            fileName: fileName,
            headersJson: "{}",
            sha256: "",
            onProgress: { progress in
                onProgress?(progress)
            }
        )
    }
    
    /// Deletes a downloaded model; the loaded one is unloaded first.
    public func deleteModel(fileName: String) throws -> Promise<Void> {
        let loaded = withSnapshot { $0.modelPath }.map { ($0 as NSString).lastPathComponent }
        guard loaded?.lowercased() == fileName.lowercased() else {
            return Promise.parallel { try self.modelStore.deleteFile(fileName: fileName) }
        }
        endModel()
        return teardown { try self.modelStore.deleteFile(fileName: fileName) }
    }

    // MARK: - Internal Engine Helpers

    /// The deprecated `maxTokens` sets both limits, when neither newer field is set.
    private var legacyMaxTokens: Double? {
        config?.maxContextTokens == nil && config?.maxOutputTokens == nil ? config?.maxTokens : nil
    }

    /// Apply the load's settings to one engine attempt. Throws when the engine
    /// rejects one (C API 1.0 setters return a status). Runs on `queue`.
    private func configureEngineSettings(_ s: OpaquePointer, modelPath: String) throws {
        func set(_ what: String, _ call: () -> LiteRtLmStatusCode) throws {
            try LiteRTLMNativeError.check(.load, "Failed to set \(what)", call)
        }
        let maxContextTokens = Int32(js: config?.maxContextTokens ?? legacyMaxTokens ?? 4096)
        try set("maxContextTokens \(maxContextTokens)") {
            litert_lm_engine_settings_set_max_num_tokens(s, maxContextTokens)
        }
        if config?.exactStats == true {
            try set("benchmark mode (exactStats)") { litert_lm_engine_settings_enable_benchmark(s) }
        }

        // Memory tuning knobs (v0.14 C API)
        if let threads = config?.numThreads.map({ Int32(js: $0) }) {
            try set("numThreads \(threads)") { litert_lm_engine_settings_set_num_threads(s, threads) }
        }
        if let chunk = config?.prefillChunkSize.map({ Int32(js: $0) }) {
            try set("prefillChunkSize \(chunk)") { litert_lm_engine_settings_set_prefill_chunk_size(s, chunk) }
        }
        // LiteRT-LM 0.18 engine knobs; unset leaves the engine default.
        if let tokens = config?.maxVisionTokensPerImage.map({ Int32(js: $0) }) {
            try set("maxVisionTokensPerImage \(tokens)") {
                litert_lm_engine_settings_set_max_vision_tokens_per_image(s, tokens)
            }
        }
        if let residency = config?.gpu?.metalResidencySet {
            try set("gpu.metalResidencySet") { litert_lm_engine_settings_set_gpu_enable_metal_residency_set(s, residency) }
        }
        if let single = config?.singleThreadedExecution {
            try set("singleThreadedExecution") { litert_lm_engine_settings_set_single_threaded_execution(s, single) }
        }
        if let adt = config?.activationDataType {
            try set("activationDataType") { litert_lm_engine_settings_set_activation_data_type(s, adt.cValue) }
        }
        if let rank = config?.loraRank.map({ Int32(js: $0) }) {
            try set("loraRank \(rank)") { litert_lm_engine_settings_set_lora_rank(s, rank) }
            let ranks = [rank]
            try set("the supported LoRA ranks") {
                ranks.withUnsafeBufferPointer { litert_lm_engine_settings_set_supported_lora_ranks(s, $0.baseAddress, $0.count) }
            }
        }

        // The engine's default for every conversation. On or adaptive loads
        // the bundle's drafter now; a bundle without one loads without it.
        if let mode = SpeculativeDecodingMode.resolve(
            config?.speculativeDecodingMode, legacy: config?.enableSpeculativeDecoding) {
            if mode == .off || bundleHasDrafter {
                try mode.apply(.load) { litert_lm_engine_settings_set_speculative_decoding_config(s, $0) }
            } else {
                NSLog("[LiteRTLM] speculativeDecoding %@ skipped: this bundle has no drafter", mode.stringValue)
            }
        }

        // Cache dir set to parent directory of model path
        let cacheDir = HybridModelStore.engineCacheDirectory(of: modelPath)
        try set("the cache directory") {
            cacheDir.withCString { litert_lm_engine_settings_set_cache_dir(s, $0) }
        }
    }

    /// Puts a new conversation in place of the live one; does nothing without a model.
    private func replaceConversation(
        _ transcript: [Message] = [],
        systemPrompt: String? = nil,
        speculativeDecoding: SpeculativeDecodingMode? = nil
    ) {
        guard let engine = engine else { return }
        deleteConversation()
        conversation = Result {
            try makeConversation(engine, transcript: transcript, systemPromptOverride: systemPrompt,
                                 speculativeDecoding: speculativeDecoding)
        }
    }

    private func deleteConversation() {
        if case .success(let live) = conversation {
            litert_lm_conversation_delete(live)
        }
        conversation = nil
        constrained = false
    }

    /// The conversation to send a message with these `options` in. The engine
    /// keeps a message's responseSchema or responseRegex for every later
    /// message that has none (as of 0.21); a clone goes on from the same state
    /// without it.
    func conversation(for options: ExecuteOptions?, epoch: Int) throws -> OpaquePointer {
        guard let live = conversation else {
            // Without a model because the load it was sent during was overtaken, say
            guard withSnapshot({ $0.epoch }) == epoch else { throw Self.conversationEnded }
            throw LiteRTLMNativeError(.execute, status: "FAILED_PRECONDITION", code: "MODEL_NOT_LOADED",
                                      "No model loaded. Call loadModel() first.")
        }
        var current = try live.get()
        let constrains = options?.responseSchema != nil || options?.responseRegex != nil
        if constrained && !constrains {
            let clone = try LiteRTLMNativeError.created(.execute, "Failed to end the last message's constraint") {
                litert_lm_conversation_clone(current, $0)
            }
            deleteConversation()
            conversation = .success(clone)
            current = clone
        }
        constrained = constrains
        return current
    }

    /// A new conversation on `engine` with this load's settings. Throws the
    /// engine's reason when a setting or the creation fails.
    private func makeConversation(
        _ engine: OpaquePointer,
        transcript: [Message],
        systemPromptOverride: String?,
        speculativeDecoding: SpeculativeDecodingMode?
    ) throws -> OpaquePointer {
        func set(_ what: String, _ call: () -> LiteRtLmStatusCode) throws {
            try LiteRTLMNativeError.check(.load, "Failed to set \(what)", call)
        }

        let convConfig = try LiteRTLMNativeError.created(.load, "Failed to allocate a conversation config") {
            litert_lm_conversation_config_create($0)
        }
        defer { litert_lm_conversation_config_delete(convConfig) }

        let sessionConfig = try LiteRTLMNativeError.created(.load, "Failed to allocate a session config") {
            litert_lm_session_config_create($0)
        }
        defer { litert_lm_session_config_delete(sessionConfig) }

        let maxOutputTokens = Int32(js: config?.maxOutputTokens ?? legacyMaxTokens ?? 1024)
        try set("maxOutputTokens \(maxOutputTokens)") {
            litert_lm_session_config_set_max_output_tokens(sessionConfig, maxOutputTokens)
        }

        // v0.14: LiteRtLmSamplerParams is an opaque handle (create/set/delete)
        let sampler = try LiteRTLMNativeError.created(.load, "Failed to allocate the sampler parameters") {
            litert_lm_sampler_params_create(kLiteRtLmSamplerTypeTopP, $0)
        }
        defer { litert_lm_sampler_params_delete(sampler) }
        let topK = Int32(js: config?.topK ?? 40), topP = config?.topP ?? 0.95, temperature = config?.temperature ?? 0.7
        try set("topK \(topK)") { litert_lm_sampler_params_set_top_k(sampler, topK) }
        try set("topP \(topP)") { litert_lm_sampler_params_set_top_p(sampler, Float(topP)) }
        try set("temperature \(temperature)") { litert_lm_sampler_params_set_temperature(sampler, Float(temperature)) }
        try set("the sampler seed") { litert_lm_sampler_params_set_seed(sampler, 0) }
        try set("the sampler parameters") { litert_lm_session_config_set_sampler_params(sessionConfig, sampler) }

        if let path = config?.loraPath {
            try set("the LoRA path \(path)") { litert_lm_session_config_set_lora_path(sessionConfig, path) }
        }
        if let path = config?.audioLoraPath {
            try set("the audio LoRA path \(path)") { litert_lm_session_config_set_audio_lora_path(sessionConfig, path) }
        }

        // Per conversation: unset inherits the engine's mode; on or adaptive
        // loads the bundle's drafter lazily on first use, so a bundle without
        // one skips it.
        if let mode = speculativeDecoding {
            if mode == .off || bundleHasDrafter {
                try mode.apply(.load) { litert_lm_session_config_set_speculative_decoding_config(sessionConfig, $0) }
            } else {
                NSLog("[LiteRTLM] speculativeDecoding %@ skipped: this bundle has no drafter", mode.stringValue)
            }
        }

        try set("the session config") { litert_lm_conversation_config_set_session_config(convConfig, sessionConfig) }

        if let template = config?.chatTemplate {
            try set("chatTemplate") {
                template.withCString { litert_lm_conversation_config_set_prompt_template(convConfig, $0) }
            }
        }

        if config?.enableStructuredOutput == true {
            // v0.15: initialize the LLGuidance constraint provider so per-message
            // responseSchema/responseRegex constraints can be applied.
            try set("enableStructuredOutput") {
                litert_lm_conversation_config_set_enable_constrained_decoding(convConfig, true)
            }
            try set("the LLGuidance constraint provider") {
                litert_lm_conversation_config_set_constraint_provider(convConfig, kLiteRtLmConstraintProviderTypeLlGuidance)
            }
        }

        if let thinking = config?.thinking {
            let thinkingConfig = try LiteRTLMNativeError.created(.load, "Failed to allocate a thinking config") {
                litert_lm_thinking_config_create($0)
            }
            defer { litert_lm_thinking_config_delete(thinkingConfig) }
            try set("thinking.enabled") {
                litert_lm_thinking_config_set_enable_thinking(thinkingConfig, thinking.enabled ?? true)
            }
            if let budget = thinking.tokenBudget.map({ Int32(js: $0) }) {
                try set("thinking.tokenBudget \(budget)") {
                    litert_lm_thinking_config_set_thinking_token_budget(thinkingConfig, budget)
                }
            }
            try set("the thinking config") { litert_lm_conversation_config_set_thinking_config(convConfig, thinkingConfig) }
        }

        if let systemPrompt = systemPromptOverride ?? config?.systemPrompt {
            // The engine wraps this payload itself ({"role":"system","content":<payload>}),
            // so pass content only, as a content-part ARRAY: the Gemma chat template
            // iterates non-string content as a list of {type, text} parts. (Verified
            // by integration test: a bare {"type":"text","text":…} object — the form
            // upstream's engine_test stores — does NOT render; the array form does.
            // The old {"role":…,"content":…} payload double-wrapped and rendered empty.)
            let contentParts: [[String: Any]] = [["type": "text", "text": systemPrompt]]
            if let data = try? JSONSerialization.data(withJSONObject: contentParts),
               let systemMsgJson = String(data: data, encoding: .utf8) {
                try set("the system prompt") {
                    systemMsgJson.withCString { litert_lm_conversation_config_set_system_message(convConfig, $0) }
                }
            }
        }

        // Seed the conversation with a prior transcript (multi-conversation
        // switching), in the engine's own message format, tool exchanges
        // included. The engine takes it in with the next message.
        if let messagesJson = Self.engineMessagesJson(transcript) {
            try set("the replayed transcript") {
                messagesJson.withCString { litert_lm_conversation_config_set_messages(convConfig, $0) }
            }
        }

        if let tools = config?.tools, !tools.isEmpty {
            try set("the tools") {
                Self.toolsJson(tools).withCString { litert_lm_conversation_config_set_tools(convConfig, $0) }
            }
        }

        return try LiteRTLMNativeError.created(.load, "Failed to create the conversation") {
            litert_lm_conversation_create(engine, convConfig, $0)
        }
    }

    /// Runs on `queue` (or in deinit).
    private func freeEngine() {
        deleteConversation()
        hasVisionEncoder = false
        hasAudioEncoder = false
        // countTokens() holds engineLock while it uses the engine; once the
        // pointer is cleared under it, no caller can still be using it.
        engineLock.lock()
        let engine = self.engine
        self.engine = nil
        engineLock.unlock()
        if let engine = engine {
            litert_lm_engine_delete(engine)
        }
    }

    /// 0.7's default for `multimodal` when unset (on for Gemma 3n / Gemma 3
    /// file names), now only for bundles whose metadata can't be read.
    /// Deprecated — the JS layer warns; removed in 1.0.
    static func legacyMultimodalHint(_ modelPath: String) -> Bool {
        let name = (modelPath as NSString).lastPathComponent.lowercased()
        return name.contains("3n") || name.contains("gemma3")
    }

}

extension GenerationStats {
    /// Stats before any turn has run.
    static var zero: GenerationStats {
        GenerationStats(promptTokens: 0, completionTokens: 0, totalTokens: 0,
                        timeToFirstToken: 0, totalTime: 0, tokensPerSecond: 0)
    }
}

/// Engine teardowns that close() or unload() queued, on any instance, and
/// that haven't finished. A load waits for the ones queued before it was
/// called: models are gigabytes, and one loaded right after another was
/// closed shouldn't sit beside it in memory. A load never waits for a
/// teardown queued after it was called, so the waits can't form a cycle.
enum Teardowns {
    private static let condition = NSCondition()
    private static var issued = 0
    private static var pending = Set<Int>()

    static func begin() -> Int {
        condition.lock()
        defer { condition.unlock() }
        issued += 1
        pending.insert(issued)
        return issued
    }

    static func end(_ ticket: Int) {
        condition.lock()
        defer { condition.unlock() }
        pending.remove(ticket)
        condition.broadcast()
    }

    /// The latest teardown so far — what a load called now waits for.
    static func mark() -> Int {
        condition.lock()
        defer { condition.unlock() }
        return issued
    }

    /// Block until every teardown up to `ticket` has finished. Never call it
    /// on the JS thread.
    static func wait(through ticket: Int) {
        condition.lock()
        defer { condition.unlock() }
        while pending.contains(where: { $0 <= ticket }) {
            condition.wait()
        }
    }
}
