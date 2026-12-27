import XCTest
import UIKit
import NitroModules
import CLiteRTLM
@testable import LiteRTLM

class HybridLiteRTLMTests: XCTestCase {
    var bridge: HybridLiteRTLM!

    override func setUp() {
        super.setUp()
        bridge = HybridLiteRTLM()
    }

    override func tearDown() {
        try? bridge.close()
        bridge = nil
        super.tearDown()
    }

    func testPathTraversalRejection() async throws {
        let traversals = ["../../etc/passwd", "/absolute/path/file", "subdir\\..\\file", "..", "../", "..\\"]
        for traversal in traversals {
            do {
                let promise = try bridge.deleteModel(fileName: traversal)
                _ = try await promise.await()
                XCTFail("Should have failed for traversal: \(traversal)")
            } catch {
                let nsError = error as NSError
                XCTAssertEqual(nsError.domain, "LiteRTLM.ModelStore")
                XCTAssertEqual(nsError.code, 400)
                XCTAssertTrue(nsError.localizedDescription.contains("path traversal") || nsError.localizedDescription.contains("directory separators"))
            }
        }
    }

    func testNonHTTPSDownloadRejection() async throws {
        do {
            let promise = try bridge.downloadModel(url: "http://insecure-domain.com/model.bin", fileName: "model.bin", onProgress: nil)
            _ = try await promise.await()
            XCTFail("Should have blocked insecure HTTP downloads")
        } catch {
            let nsError = error as NSError
            XCTAssertEqual(nsError.domain, "LiteRTLM.ModelStore")
            XCTAssertEqual(nsError.code, 400)
            XCTAssertTrue(nsError.localizedDescription.contains("HTTPS is required"))
        }
    }

    func testMemoryTelemetry() {
        XCTAssertNoThrow(try bridge.getMemoryUsage())
        if let mem = try? bridge.getMemoryUsage() {
            XCTAssertGreaterThanOrEqual(mem.nativeHeapBytes, 0.0)
            XCTAssertGreaterThanOrEqual(mem.residentBytes, 0.0)
            XCTAssertGreaterThanOrEqual(mem.availableMemoryBytes, 0.0)
        }
    }

    func testSendMessageAsyncRejectsWithoutModel() async throws {
        do {
            let promise = try bridge.sendMessageAsync(message: "hello") { _, _ in }
            _ = try await promise.await()
            XCTFail("Should have failed without model")
        } catch {
            assertNativeError(error, phase: .execute, status: "FAILED_PRECONDITION", code: "MODEL_NOT_LOADED")
        }
    }

    func testSendMessageWithImageAsyncRejectsWithoutModel() async throws {
        // Use a real file so the media validation passes and the
        // no-model guard is what rejects.
        let imagePath = NSTemporaryDirectory() + "no_model_test_image.jpg"
        FileManager.default.createFile(atPath: imagePath, contents: Data([0xFF, 0xD8, 0xFF]))
        defer { try? FileManager.default.removeItem(atPath: imagePath) }
        do {
            let promise = try bridge.sendMessageWithImageAsync(message: "hello", imagePath: imagePath) { _, _ in }
            _ = try await promise.await()
            XCTFail("Should have failed without model")
        } catch {
            assertNativeError(error, phase: .execute, status: "FAILED_PRECONDITION", code: "MODEL_NOT_LOADED")
        }
    }

    func testSendMessageWithAudioAsyncRejectsWithoutModel() async throws {
        let audioPath = NSTemporaryDirectory() + "no_model_test_audio.wav"
        FileManager.default.createFile(atPath: audioPath, contents: Data([0x52, 0x49, 0x46, 0x46]))
        defer { try? FileManager.default.removeItem(atPath: audioPath) }
        do {
            let promise = try bridge.sendMessageWithAudioAsync(message: "hello", audioPath: audioPath) { _, _ in }
            _ = try await promise.await()
            XCTFail("Should have failed without model")
        } catch {
            assertNativeError(error, phase: .execute, status: "FAILED_PRECONDITION", code: "MODEL_NOT_LOADED")
        }
    }

    func testSendMessageWithImageAsyncRejectsFileNotFound() async throws {
        do {
            let promise = try bridge.sendMessageWithImageAsync(message: "hello", imagePath: "/nonexistent/image.jpg") { _, _ in }
            _ = try await promise.await()
            XCTFail("Should have failed without model")
        } catch {
            assertNativeError(error, phase: .execute, status: "NOT_FOUND", code: "INVALID_INPUT")
        }
    }

    func testSendMessageWithAudioAsyncRejectsFileNotFound() async throws {
        do {
            let promise = try bridge.sendMessageWithAudioAsync(message: "hello", audioPath: "/nonexistent/audio.wav") { _, _ in }
            _ = try await promise.await()
            XCTFail("Should have failed without model")
        } catch {
            assertNativeError(error, phase: .execute, status: "NOT_FOUND", code: "INVALID_INPUT")
        }
    }

    func testAMediaPartWithNeitherPathNorBufferIsRefused() async throws {
        for type in [PartType.image, .audio] {
            let part = MultimodalPart(type: type, text: nil, path: nil, imageBuffer: nil, audioBuffer: nil, name: nil, responseJson: nil)
            do {
                _ = try await bridge.execute(parts: [part], onToken: nil, options: nil).await()
                XCTFail("Should have been refused")
            } catch {
                assertNativeError(error, phase: .execute, status: "INVALID_ARGUMENT", code: "INVALID_INPUT")
            }
        }
    }

    func testInitialStats() {
        XCTAssertNoThrow(try bridge.getStats())
        if let stats = try? bridge.getStats() {
            XCTAssertEqual(stats.promptTokens, 0.0)
            XCTAssertEqual(stats.completionTokens, 0.0)
            XCTAssertEqual(stats.totalTokens, 0.0)
            XCTAssertEqual(stats.timeToFirstToken, 0.0)
            XCTAssertEqual(stats.totalTime, 0.0)
            XCTAssertEqual(stats.tokensPerSecond, 0.0)
        }
    }

    /// With the engine's numbers (`LLMConfig.exactStats`): its last turns, not the text length.
    func testStatsFromTheEngine() {
        let engine = HybridLiteRTLM.EngineTurn(
            promptTokens: 20, prefillTokensPerSecond: 200, completionTokens: 128, decodeTokensPerSecond: 64)
        let streamed = HybridLiteRTLM.generationStats(
            engine: engine, prompt: "hi", response: "a reply", totalTime: 4, streamedFirstToken: 0.09)
        XCTAssertEqual(streamed.promptTokens, 20)
        XCTAssertEqual(streamed.completionTokens, 128)
        XCTAssertEqual(streamed.totalTokens, 148)
        XCTAssertEqual(streamed.timeToFirstToken, 90, accuracy: 1e-9, "a streamed message times its own first token")
        XCTAssertEqual(streamed.totalTime, 4000)
        XCTAssertEqual(streamed.tokensPerSecond, 64)

        let blocking = HybridLiteRTLM.generationStats(
            engine: engine, prompt: "hi", response: "a reply", totalTime: 4, streamedFirstToken: nil)
        XCTAssertEqual(blocking.timeToFirstToken, 100, accuracy: 1e-9, "20 tokens at 200 tokens/s: the last prefill")

        // A stream whose text never reached the callback (all of the budget went
        // to thinking, say) passes its start as its first token: 0, as on Android.
        let silent = HybridLiteRTLM.generationStats(
            engine: engine, prompt: "hi", response: "", totalTime: 4, streamedFirstToken: 0)
        XCTAssertEqual(silent.timeToFirstToken, 0)
    }

    /// Without the engine's numbers: about 4 characters per token, as on Android.
    func testStatsWithoutTheEngine() {
        let streamed = HybridLiteRTLM.generationStats(
            engine: nil, prompt: "12345678", response: "1234", totalTime: 2, streamedFirstToken: 0.09)
        XCTAssertEqual(streamed.promptTokens, 2)
        XCTAssertEqual(streamed.completionTokens, 1)
        XCTAssertEqual(streamed.totalTokens, 3)
        XCTAssertEqual(streamed.timeToFirstToken, 90, accuracy: 1e-9)
        XCTAssertEqual(streamed.tokensPerSecond, 0.5)

        let blocking = HybridLiteRTLM.generationStats(
            engine: nil, prompt: "12345678", response: "1234", totalTime: 2, streamedFirstToken: nil)
        XCTAssertEqual(blocking.timeToFirstToken, 0)
        let instant = HybridLiteRTLM.generationStats(
            engine: nil, prompt: "", response: "", totalTime: 0, streamedFirstToken: nil)
        XCTAssertEqual(instant.tokensPerSecond, 0, "no time, no rate")

        // Lengths in UTF-16 code units, as Android's String.length: four emoji are 8.
        let emoji = HybridLiteRTLM.generationStats(
            engine: nil, prompt: "👍👍👍👍", response: "日本語", totalTime: 2, streamedFirstToken: nil)
        XCTAssertEqual(emoji.promptTokens, 2)
        XCTAssertEqual(emoji.completionTokens, 0.75)
    }

    func testDeleteModelCleanupLogic() async throws {
        bridge.loadedModelPath = "/path/to/my_loaded_model.litertlm"

        let promise1 = try bridge.deleteModel(fileName: "other_model.litertlm")
        _ = try await promise1.await()
        XCTAssertEqual(bridge.loadedModelPath, "/path/to/my_loaded_model.litertlm")

        let promise2 = try bridge.deleteModel(fileName: "my_loaded_model.litertlm")
        _ = try await promise2.await()
        XCTAssertNil(bridge.loadedModelPath)
    }

    func testExecutePathPrecedenceOverBuffer() async throws {
        let pathPart = MultimodalPart(
            type: .image,
            text: nil,
            path: "/nonexistent/precedence_test_image.jpg",
            imageBuffer: nil,
            audioBuffer: nil,
            name: nil,
            responseJson: nil
        )
        
        do {
            let promise = try bridge.execute(parts: [pathPart], onToken: nil, options: nil)
            _ = try await promise.await()
            XCTFail("Should have failed")
        } catch {
            let nsError = error as NSError
            XCTAssertTrue(nsError.localizedDescription.contains("file not found: /nonexistent/precedence_test_image.jpg"))
        }
    }

    func testExecuteTempFileCleanupOnError() async throws {
        let dummyData = Data([0, 1, 2, 3])
        let buffer = try ArrayBuffer.copy(data: dummyData)
        
        let bufferPart = MultimodalPart(
            type: .image,
            text: nil,
            path: nil,
            imageBuffer: buffer,
            audioBuffer: nil,
            name: nil,
            responseJson: nil
        )
        
        let invalidPathPart = MultimodalPart(
            type: .image,
            text: nil,
            path: "/nonexistent/invalid_file_cleanup_test.jpg",
            imageBuffer: nil,
            audioBuffer: nil,
            name: nil,
            responseJson: nil
        )
        
        do {
            let promise = try bridge.execute(parts: [bufferPart, invalidPathPart], onToken: nil, options: nil)
            _ = try await promise.await()
            XCTFail("Should have failed")
        } catch {
            let tempDirAfter = try FileManager.default.contentsOfDirectory(atPath: NSTemporaryDirectory())
            let leakedFiles = tempDirAfter.filter { $0.contains("litert_buf_") }
            XCTAssertEqual(leakedFiles.count, 0)
        }
    }

    // MARK: - Image scaling

    /// Writes a JPEG of the given size to a temp path.
    private func makeTestImage(width: Int, height: Int) throws -> String {
        UIGraphicsBeginImageContext(CGSize(width: width, height: height))
        UIColor.red.setFill()
        UIRectFill(CGRect(x: 0, y: 0, width: width, height: height))
        let image = UIGraphicsGetImageFromCurrentImageContext()!
        UIGraphicsEndImageContext()
        let path = NSTemporaryDirectory() + "scale_test_\(width)x\(height).jpg"
        try image.jpegData(compressionQuality: 0.9)!.write(to: URL(fileURLWithPath: path))
        return path
    }

    private func imageSize(atPath path: String) -> CGSize? {
        UIImage(contentsOfFile: path)?.size
    }

    func testScaleImageDownscalesLargeImages() throws {
        let path = try makeTestImage(width: 2048, height: 1024)
        defer { try? FileManager.default.removeItem(atPath: path) }

        let scaledPath = bridge.scaleImageIfNeeded(path)
        defer { if scaledPath != path { try? FileManager.default.removeItem(atPath: scaledPath) } }

        XCTAssertNotEqual(scaledPath, path, "A 2048px image should be rescaled")
        let size = try XCTUnwrap(imageSize(atPath: scaledPath))
        XCTAssertLessThanOrEqual(max(size.width, size.height), 1024)
        // Aspect ratio preserved (2:1)
        XCTAssertEqual(size.width / size.height, 2.0, accuracy: 0.05)
    }

    /// What `scaleImageIfNeeded` makes of a picture stored as `data`.
    private func scaled(_ data: Data) throws -> UIImage {
        let path = NSTemporaryDirectory() + "scale_test_\(UUID().uuidString)"
        try data.write(to: URL(fileURLWithPath: path))
        defer { try? FileManager.default.removeItem(atPath: path) }
        let scaledPath = bridge.scaleImageIfNeeded(path)
        XCTAssertNotEqual(scaledPath, path)
        defer { try? FileManager.default.removeItem(atPath: scaledPath) }
        let jpeg = try Data(contentsOf: URL(fileURLWithPath: scaledPath))
        XCTAssertEqual(Array(jpeg.prefix(2)), [0xFF, 0xD8], "a JPEG, which the engine reads")
        return try XCTUnwrap(UIImage(data: jpeg))
    }

    func testScaleImageKeepsAPhotoUpright() throws {
        // 2048x1024 pixels to be shown turned by 90°, as an iPhone stores a portrait photo
        let path = try makeTestImage(width: 2048, height: 1024)
        defer { try? FileManager.default.removeItem(atPath: path) }
        let pixels = try XCTUnwrap(UIImage(contentsOfFile: path)?.cgImage)
        let photo = UIImage(cgImage: pixels, scale: 1, orientation: .right)
        XCTAssertEqual(try scaled(photo.jpegData(compressionQuality: 0.9)!).size, CGSize(width: 512, height: 1024))
    }

    func testAFormatTheEngineCantReadBecomesAJPEG() throws {
        let path = try makeTestImage(width: 64, height: 48)
        defer { try? FileManager.default.removeItem(atPath: path) }
        let tiff = NSMutableData()
        let writer = try XCTUnwrap(CGImageDestinationCreateWithData(tiff, "public.tiff" as CFString, 1, nil))
        CGImageDestinationAddImage(writer, try XCTUnwrap(UIImage(contentsOfFile: path)?.cgImage), nil)
        XCTAssertTrue(CGImageDestinationFinalize(writer))
        XCTAssertEqual(try scaled(tiff as Data).size, CGSize(width: 64, height: 48))
        XCTAssertEqual(Array(engineImage(tiff as Data).prefix(2)), [0xFF, 0xD8], "for the embedder too")
    }

    func testTheEmbedderGetsAPictureTheEngineReadsByteForByte() throws {
        let path = try makeTestImage(width: 2048, height: 1024)
        defer { try? FileManager.default.removeItem(atPath: path) }
        let jpeg = try Data(contentsOf: URL(fileURLWithPath: path))
        XCTAssertEqual(engineImage(jpeg), jpeg)
        XCTAssertEqual(engineImage(Data("not a picture".utf8)), Data("not a picture".utf8))
    }

    func testScaleImagePutsATransparentPictureOnWhite() throws {
        let format = UIGraphicsImageRendererFormat.default()
        format.scale = 1
        format.opaque = false
        let clear = UIGraphicsImageRenderer(size: CGSize(width: 2048, height: 1024), format: format).pngData { _ in }
        let image = try XCTUnwrap(try scaled(clear).cgImage)
        var pixel = [UInt8](repeating: 0, count: 4)
        let context = CGContext(
            data: &pixel, width: 1, height: 1, bitsPerComponent: 8, bytesPerRow: 4,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        context?.draw(image, in: CGRect(x: 0, y: 0, width: 1, height: 1))
        XCTAssertGreaterThan(pixel[0], 250, "dark ink stays readable on white; on black it would vanish")
    }

    func testScaleImageLeavesSmallImagesUntouched() throws {
        let path = try makeTestImage(width: 512, height: 256)
        defer { try? FileManager.default.removeItem(atPath: path) }

        let scaledPath = bridge.scaleImageIfNeeded(path)
        XCTAssertEqual(scaledPath, path, "Images within 1024px must pass through unscaled")
    }

    // MARK: - Memory pressure wiring

    func testMemoryWarningCallbackSetAndClearAreIdempotent() throws {
        var fired = 0
        try bridge.setMemoryWarningCallback { _, _ in fired += 1 }
        try bridge.setMemoryWarningCallback { _, _ in fired += 1 } // replace, not stack
        try bridge.clearMemoryWarningCallback()
        try bridge.clearMemoryWarningCallback() // double-clear must not throw
        // Registration alone must not fire spuriously.
        XCTAssertEqual(fired, 0)
    }

    // MARK: - Lifecycle & concurrency

    func testInstanceIsReusableAfterUnload() async throws {
        _ = try bridge.unload() // unload with nothing loaded is a no-op

        // First load attempt fails (nonexistent file) …
        do {
            _ = try await bridge.loadModel(modelPath: "/nonexistent/a.litertlm", config: nil).await()
            XCTFail("Load of a nonexistent model should reject")
        } catch { /* expected */ }

        _ = try bridge.unload()

        // … and the same instance accepts another load attempt afterwards.
        do {
            _ = try await bridge.loadModel(modelPath: "/nonexistent/b.litertlm", config: nil).await()
            XCTFail("Load of a nonexistent model should reject")
        } catch {
            XCTAssertFalse(try bridge.isReady())
        }
    }

    func testConcurrentExecuteAndUnloadDoesNotCrash() async throws {
        // Hammer the serial engine queue from two directions. Every call is
        // expected to reject (no model); the invariant is no crash/deadlock.
        await withTaskGroup(of: Void.self) { group in
            group.addTask {
                for _ in 0..<20 {
                    if let promise = try? self.bridge.execute(
                        parts: [MultimodalPart(type: .text, text: "hi", path: nil, imageBuffer: nil, audioBuffer: nil, name: nil, responseJson: nil)],
                        onToken: nil,
                        options: nil
                    ) {
                        _ = try? await promise.await()
                    }
                }
            }
            group.addTask {
                for _ in 0..<20 {
                    _ = try? self.bridge.unload()
                    try? self.bridge.resetConversation(historyJson: nil, systemPrompt: nil)
                }
            }
        }
        XCTAssertFalse(try bridge.isReady())
    }

    func testResetAndCloseUpdateStateAtOnce() throws {
        let transcript = #"[{"role":"user","content":"hi"},{"role":"model","content":"hello"}]"#
        try bridge.resetConversation(historyJson: transcript, systemPrompt: nil)
        XCTAssertEqual(try bridge.getHistory().map(\.role), [.user, .model])
        try bridge.close()
        XCTAssertTrue(try bridge.getHistory().isEmpty)
        XCTAssertFalse(try bridge.isReady())
        XCTAssertEqual(try bridge.getContextTokenCount(), -1)
    }

    /// A load waits for engines closed before it was called — and only those,
    /// so a close() queued behind a load can't deadlock it.
    func testLoadsWaitOnlyForEarlierTeardowns() {
        let earlier = Teardowns.begin()
        let mark = Teardowns.mark()
        let later = Teardowns.begin()
        let returned = DispatchSemaphore(value: 0)
        DispatchQueue.global().async {
            Teardowns.wait(through: mark)
            returned.signal()
        }
        XCTAssertEqual(returned.wait(timeout: .now() + 0.3), .timedOut, "must wait for the earlier teardown")
        Teardowns.end(earlier)
        XCTAssertEqual(returned.wait(timeout: .now() + 5), .success, "must not wait for the later teardown")
        Teardowns.end(later)
    }

    // MARK: - Opt-in real inference smoke test
    //
    // Set LITERTLM_TEST_MODEL to the absolute path of a local .litertlm file
    // (e.g. Gemma 3 1B) to run a true end-to-end generation:
    //   LITERTLM_TEST_MODEL=$HOME/models/gemma3-1b.litertlm xcodebuild test …
    // Skipped by default so CI stays device- and download-free.

    func testRealInferenceSmoke() async throws {
        guard let modelPath = ProcessInfo.processInfo.environment["LITERTLM_TEST_MODEL"],
              FileManager.default.fileExists(atPath: modelPath) else {
            throw XCTSkip("LITERTLM_TEST_MODEL not set — skipping real inference smoke test")
        }

        _ = try await bridge.loadModel(modelPath: modelPath, config: nil).await()
        XCTAssertTrue(try bridge.isReady())

        var streamed = ""
        let promise = try bridge.execute(
            parts: [MultimodalPart(type: .text, text: "Reply with one short sentence.", path: nil, imageBuffer: nil, audioBuffer: nil, name: nil, responseJson: nil)],
            onToken: { token, _ in streamed += token },
            options: nil
        )
        let full = try await promise.await()

        XCTAssertFalse(full.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
        XCTAssertFalse(streamed.isEmpty, "Streaming callback should have received tokens")
        let stats = try bridge.getStats()
        XCTAssertGreaterThan(stats.totalTokens, 0)

        _ = try bridge.unload()
        XCTAssertFalse(try bridge.isReady())
    }

    // MARK: - Typed native errors (src/core/nativeError.ts decodes these)

    func testNativeErrorRendersTheTagProtocol() {
        let plain = LiteRTLMNativeError(.load, status: "INVALID_ARGUMENT", "bad dtype")
        XCTAssertEqual(plain.description, "[LiteRTLM:load:INVALID_ARGUMENT] bad dtype")
        let explicit = LiteRTLMNativeError(.execute, status: "FAILED_PRECONDITION",
                                           code: "MODEL_NOT_LOADED", "No model loaded.")
        XCTAssertEqual(explicit.description,
                       "[LiteRTLM:execute:FAILED_PRECONDITION:MODEL_NOT_LOADED] No model loaded.")
        // Nitro bridges a Swift error to JS through String(describing:)
        XCTAssertEqual(String(describing: explicit as Error), explicit.description)
    }

    func testNativeErrorClassifiesStatusPrefixedMessages() {
        let oom = LiteRTLMNativeError.fromStatusMessage(.execute, "RESOURCE_EXHAUSTED: KV cache full")
        XCTAssertEqual(oom.status, "RESOURCE_EXHAUSTED")
        XCTAssertEqual(oom.message, "KV cache full")
        let other = LiteRTLMNativeError.fromStatusMessage(.execute, "decoder hiccup")
        XCTAssertEqual(other.status, "UNKNOWN")
        XCTAssertEqual(other.message, "decoder hiccup")
    }

    func testNativeErrorFromEngineWithoutAMessageKeepsTheStatus() {
        LiteRTLMNativeError.clearEngineError()
        let e = LiteRTLMNativeError.fromEngine(.load, status: kLiteRtLmStatusInternal, context: "Nothing recorded")
        XCTAssertEqual(e.status, "INTERNAL", "C API 1.0: the status is the call's return value")
        XCTAssertEqual(e.message, "Nothing recorded")
        // A value newer than this build knows reads as UNKNOWN (c/error_reporter.h).
        let unknown = LiteRTLMNativeError.fromEngine(.load, status: LiteRtLmStatusCode(rawValue: 99), context: "x")
        XCTAssertEqual(unknown.status, "UNKNOWN")
    }

    /// C API 1.0 (c/error_reporter.h §6): a failing call's returned status and
    /// the engine's own message reach the error, under the caller's context.
    func testCheckThrowsTheReturnedStatusWithTheEnginesMessage() {
        do {
            _ = try LiteRTLMNativeError.read(.execute, "Counting tokens", 0) {
                litert_lm_conversation_get_token_count(nil, $0)
            }
            XCTFail("a NULL conversation should fail")
        } catch let e as LiteRTLMNativeError {
            print("[unit] C API 1.0 failure: \(e)")
            XCTAssertEqual(e.phase, .execute)
            XCTAssertEqual(e.status, "INVALID_ARGUMENT")
            XCTAssertTrue(e.message.hasPrefix("Counting tokens: "), "the engine's message is missing: \(e)")
            XCTAssertFalse(e.message.contains("INVALID_ARGUMENT:"), "the status name stays in the tag: \(e)")
        } catch {
            XCTFail("expected LiteRTLMNativeError, got \(error)")
        }
        // A pointer out-parameter that is NULL on failure: `created` throws, never returns NULL.
        XCTAssertThrowsError(try LiteRTLMNativeError.created(.load, "No settings") {
            litert_lm_engine_settings_create(nil, "cpu", nil, nil, $0)
        })
    }

    /// The API version check passes against the framework this build links.
    func testTheLinkedFrameworkSpeaksTheCompiledCAPI() throws {
        XCTAssertNoThrow(try EngineAPI.requireCompatible(.load))
        let linked = try XCTUnwrap(EngineAPI.linked, "litert_lm_get_api_version failed")
        print("[unit] C API: linked \(linked.major).\(linked.minor).\(linked.patch), compiled \(EngineAPI.compiled)")
        XCTAssertEqual(linked.major, LITERT_LM_C_API_VERSION_MAJOR)
        XCTAssertGreaterThanOrEqual(linked.minor, LITERT_LM_C_API_VERSION_MINOR)
    }

    /// LLMConfig.speculativeDecodingMode and resetConversation's mode win over
    /// the older boolean, where true is 'on'.
    func testSpeculativeDecodingModeWinsOverTheBoolean() throws {
        XCTAssertNil(SpeculativeDecodingMode.resolve(nil, legacy: nil))
        XCTAssertEqual(SpeculativeDecodingMode.resolve(nil, legacy: true), .on)
        XCTAssertEqual(SpeculativeDecodingMode.resolve(nil, legacy: false), .off)
        XCTAssertEqual(SpeculativeDecodingMode.resolve(.adaptive, legacy: false), .adaptive)
        XCTAssertEqual(SpeculativeDecodingMode.resolve(.off, legacy: true), .off)

        // Every mode builds a config the engine accepts, on a session and on engine settings.
        let session = try LiteRTLMNativeError.created(.load, "session config") { litert_lm_session_config_create($0) }
        defer { litert_lm_session_config_delete(session) }
        for mode in [SpeculativeDecodingMode.off, .on, .adaptive] {
            XCTAssertNoThrow(try mode.apply(.load) { litert_lm_session_config_set_speculative_decoding_config(session, $0) })
        }
        // Engine settings need a bundle path; a missing file may already fail here.
        guard let settings = try? LiteRTLMNativeError.created(.load, "engine settings", {
            litert_lm_engine_settings_create("/nonexistent/model.litertlm", "cpu", nil, nil, $0)
        }) else { return }
        defer { litert_lm_engine_settings_delete(settings) }
        for mode in [SpeculativeDecodingMode.off, .on, .adaptive] {
            XCTAssertNoThrow(try mode.apply(.load) { litert_lm_engine_settings_set_speculative_decoding_config(settings, $0) })
        }
    }

    func testLoadModelRejectsMissingFileAsModelNotFound() async throws {
        do {
            _ = try await bridge.loadModel(modelPath: "/nonexistent/model.litertlm", config: nil).await()
            XCTFail("loading a missing file should fail")
        } catch {
            assertNativeError(error, phase: .load, status: "NOT_FOUND", code: "MODEL_NOT_FOUND")
        }
        XCTAssertFalse(try bridge.isReady())
    }

    func testLoadModelReportsTheEnginesReasonForAnInvalidBundle() async throws {
        // A file that exists but is not a .litertlm bundle: every engine attempt
        // fails, and the rejection must carry the engine's canonical status
        // (read from its thread-local error state), not a generic message.
        let junk = NSTemporaryDirectory() + "not_a_model.litertlm"
        FileManager.default.createFile(atPath: junk, contents: Data(repeating: 0x42, count: 4096))
        defer { try? FileManager.default.removeItem(atPath: junk) }
        do {
            _ = try await bridge.loadModel(modelPath: junk, config: nil).await()
            XCTFail("loading a non-model file should fail")
        } catch let e as LiteRTLMNativeError {
            XCTAssertEqual(e.phase, .load)
            XCTAssertNotEqual(e.status, "UNKNOWN", "engine status was not captured: \(e)")
            XCTAssertTrue(e.message.contains("tried cpu"), "missing fallback context: \(e)")
            print("[unit] invalid-bundle rejection: \(e)")
        } catch {
            XCTFail("expected LiteRTLMNativeError, got \(error)")
        }
    }

    // MARK: - Bundle model info / device facts (LiteRT-LM 0.18)

    func testInspectorRejectsAMissingFileAsModelNotFound() async throws {
        do {
            _ = try await HybridModelInspector().inspect(modelPath: "/nonexistent/x.litertlm").await()
            XCTFail("inspecting a missing file should fail")
        } catch {
            assertNativeError(error, phase: .inspect, status: "NOT_FOUND", code: "MODEL_NOT_FOUND")
        }
    }

    func testInspectorReportsTheEnginesReasonForAJunkFile() async throws {
        let junk = NSTemporaryDirectory() + "junk_inspect.litertlm"
        FileManager.default.createFile(atPath: junk, contents: Data(repeating: 0x42, count: 4096))
        defer { try? FileManager.default.removeItem(atPath: junk) }
        do {
            _ = try await HybridModelInspector().inspect(modelPath: junk).await()
            XCTFail("inspecting a non-bundle should fail")
        } catch let e as LiteRTLMNativeError {
            XCTAssertEqual(e.phase, .inspect)
            XCTAssertNotEqual(e.status, "UNKNOWN", "engine status was not captured: \(e)")
        }
    }

    func testDeviceInfoDescribesTheSimulator() throws {
        let device = try HybridModelInspector().getDeviceInfo()
        XCTAssertEqual(device.platform, "ios")
        XCTAssertTrue(device.isEmulator)
        XCTAssertGreaterThan(device.totalMemoryBytes, 0)
        XCTAssertFalse(device.model.isEmpty)
        XCTAssertNil(device.socModel)
        print("[unit] device: \(device.model) iOS \(device.osVersion) gpu=\(device.gpuAvailable)")
    }

    func testLegacyMultimodalHintMatchesOnlyGemma3FileNames() {
        XCTAssertTrue(HybridLiteRTLM.legacyMultimodalHint("/c/gemma-3n-E2B-it-int4.litertlm"))
        XCTAssertTrue(HybridLiteRTLM.legacyMultimodalHint("/c/Gemma3-1B-IT.litertlm"))
        XCTAssertFalse(HybridLiteRTLM.legacyMultimodalHint("/c/gemma-4-E2B-it.litertlm"))
        XCTAssertFalse(HybridLiteRTLM.legacyMultimodalHint("/3n-dir/qwen.litertlm"))
    }

    // Tool JSON is compared as exact text. A Swift dictionary changes its order
    // with every launch, and chat templates write a tool's fields in the order
    // they get them: LFM3 named its call after the description when that came first.

    func testToolsJsonWritesNameDescriptionAndTheSchemaAsGiven() {
        let schema = #"{"type":"object","required":["location"],"properties":{"location":{"type":"string"},"unit":{"enum":["c","f"]}}}"#
        let json = HybridLiteRTLM.toolsJson([
            ToolDefinition(name: "get_current_weather", description: #"The "current" weather."#, parametersJson: schema),
            ToolDefinition(name: "ping", description: "", parametersJson: "not json"),
        ])
        XCTAssertEqual(json,
            #"[{"type":"function","function":{"name":"get_current_weather","description":"The \"current\" weather.","parameters":"# +
            schema + #"}},{"type":"function","function":{"name":"ping","description":"","parameters":{}}}]"#)
    }

    func testReplayedToolCallsAndResultsGoInAsRecorded() throws {
        XCTAssertEqual(
            try HybridLiteRTLM.toolMessageJson([(name: "get_current_weather", json: #"{"temperature_c":27.0,"condition":"hail"}"#)]),
            #"{"role":"tool","content":[{"type":"tool_response","name":"get_current_weather","response":{"temperature_c":27.0,"condition":"hail"}}]}"#)

        let messages = [
            Message(role: .system, content: "Be brief.", toolCalls: nil, toolName: nil),
            Message(role: .user, content: "Weather in \"Paris\"?\n", toolCalls: nil, toolName: nil),
            Message(role: .model, content: "", toolCalls: [
                ToolCall(name: "get_current_weather", argumentsJson: #"{"zeta":1.50,"alpha":"a","mid":[2,1]}"#),
                ToolCall(name: "broken", argumentsJson: "{oops"),
            ], toolName: nil),
            Message(role: .tool, content: #"{"temperature_c":27,"condition":"hail"}"#, toolCalls: nil,
                    toolName: "get_current_weather"),
            Message(role: .tool, content: "no JSON here", toolCalls: nil, toolName: nil),
            Message(role: .model, content: "Hail, 27°C.", toolCalls: nil, toolName: nil),
        ]
        let expected = [
            #"{"role":"system","content":"Be brief."}"#,
            #"{"role":"user","content":"Weather in \"Paris\"?\n"}"#,
            #"{"role":"assistant","content":"","tool_calls":[{"type":"function","function":{"name":"get_current_weather","# +
                #""arguments":{"zeta":1.50,"alpha":"a","mid":[2,1]}}},{"type":"function","function":{"name":"broken","arguments":{}}}]}"#,
            #"{"role":"tool","content":[{"type":"tool_response","name":"get_current_weather","# +
                #""response":{"temperature_c":27,"condition":"hail"}}]}"#,
            #"{"role":"tool","content":[{"type":"tool_response","name":"","response":"no JSON here"}]}"#,
            #"{"role":"assistant","content":"Hail, 27°C."}"#,
        ]
        XCTAssertEqual(HybridLiteRTLM.engineMessagesJson(messages), "[" + expected.joined(separator: ",") + "]")
    }

    func testCountTokensOnTheQueueGivesUpWhileTheQueueIsBusy() {
        // singleThreadedExecution: a generating message holds `queue` for its whole stream
        let busy = DispatchSemaphore(value: 0)
        bridge.queue.async { busy.wait() }
        let start = Date()
        XCTAssertEqual(bridge.countTokensOnQueue("hello", wait: .milliseconds(50)), -1)
        XCTAssertLessThan(Date().timeIntervalSince(start), 1.0)
        busy.signal()
        // An idle queue runs it (no engine loaded here, so the engine can't say: -1)
        XCTAssertEqual(bridge.countTokensOnQueue("hello", wait: .seconds(5)), -1)
    }

    func testNumbersFromJSAreHeldToWhatTheEngineTakes() throws {
        XCTAssertEqual(Int32(js: 12.9), 12)
        XCTAssertEqual(Int32(js: -1), -1)
        XCTAssertEqual(Int32(js: .infinity), .max)
        XCTAssertEqual(Int32(js: -1e300), .min)
        XCTAssertEqual(Int32(js: .nan), 0)
    }

    /// Run `chunks` through the streaming pipeline: what the callback gets, and the resolved reply.
    private func stream(_ chunks: [String]) async throws -> (streamed: [String], reply: String) {
        var streamed: [String] = []
        let promise = Promise<String>()
        let ctx = ExecuteStreamContext(
            // No epoch is negative: the turn is recorded nowhere, and the fake conversation is never used
            inputTurns: [], epoch: -1, conversation: OpaquePointer(bitPattern: 1)!, engineMark: nil,
            startTime: Date(), onToken: { token, done in if !done { streamed.append(token) } },
            promise: promise, parent: bridge, cleanup: {})
        bridge.streamStarted()
        for chunk in chunks { chunk.withCString { bridge.emitExecuteStreamChunk(ctx: ctx, chunk: $0) } }
        bridge.finalizeExecuteStream(ctx: ctx, streamPtr: Unmanaged.passRetained(ctx).toOpaque())
        let reply = try await promise.await()
        return (streamed, reply)
    }

    func testStreamKeepsMarksThatJoinTheCharacterBeforeThem() async throws {
        // Tokens split Hindi, Thai, emoji and accents between a character and its marks
        for text in ["नमस्ते दुनिया", "ภาษาไทยที่", "👩‍👩‍👧 👍🏽 ❤️", "e\u{301}te\u{301}", "a\r\nb"] {
            let result = try await stream(text.unicodeScalars.map { String($0) })
            XCTAssertEqual(Array(result.streamed.joined().unicodeScalars), Array(text.unicodeScalars), text)
            XCTAssertEqual(Array(result.reply.unicodeScalars), Array(text.unicodeScalars), text)
        }
    }

    func testStreamHoldsBackOnlyWhatMayBeAControlToken() async throws {
        let marker = try await stream(["\n Hi <", "end_of", "_turn>"])
        XCTAssertEqual(marker.streamed, ["Hi "])
        XCTAssertEqual(marker.reply, "Hi")
        let comparison = try await stream(["a <", " b <", "e"])
        XCTAssertEqual(comparison.streamed, ["a ", "< b ", "<e"])
        XCTAssertEqual(comparison.reply, "a < b <e")
    }

    func testThoughtTextStaysOutOfTheReplyAndStreamsInItsMarkers() {
        // A thinking chunk as LiteRT-LM 0.19.1 streams it (Gemma 4 E2B)
        let chunk = #"{"role":"assistant","channels":{"thought":"Two plus two"},"reasoning_content":"Two plus two"}"#
        XCTAssertEqual(bridge.extractThoughtFromResponse(chunk), "Two plus two")
        XCTAssertEqual(bridge.extractTextFromResponse(chunk), "")
        XCTAssertEqual(HybridLiteRTLM.thinkingMarker("Two plus two"),
                       "<litertlm:thinking>Two plus two</litertlm:thinking>")
        // A reply chunk has none
        XCTAssertEqual(bridge.extractThoughtFromResponse(#"{"role":"assistant","content":"It is 4."}"#), "")
    }

    func testToolCallsKeepTheModelsArgumentOrder() {
        let response = #"{"role":"assistant","content":[],"tool_calls":[{"type":"function","function":{"# +
            #""name":"get_current_weather","arguments":{"zeta":1,"alpha":"</tool_call>","mid":{"b":2,"a":1}}}},"# +
            #"{"name":"bare","arguments":{"y":true,"x":null}}]}"#
        let text = bridge.extractTextFromResponse(response)
        XCTAssertEqual(text,
            #"<tool_call>{"name":"get_current_weather","arguments":{"zeta":1,"alpha":"<\/tool_call>","mid":{"b":2,"a":1}}}</tool_call>"# +
            #"<tool_call>{"name":"bare","arguments":{"y":true,"x":null}}</tool_call>"#)

        let (rest, calls) = HybridLiteRTLM.splitToolCalls(text)
        XCTAssertEqual(rest, "")
        XCTAssertEqual(calls.map { $0.name }, ["get_current_weather", "bare"])
        XCTAssertEqual(calls.map { $0.argumentsJson },
                       [#"{"zeta":1,"alpha":"<\/tool_call>","mid":{"b":2,"a":1}}"#, #"{"y":true,"x":null}"#])
    }

    func testJSONTextReadsMembersAndElementsWithoutReordering() {
        let members = JSONText.members(of: #" { "b" : [1, {"x":"]}"}] , "a\"q" :"s\\\"}", "c":null,"d":-1.5e3 } "#)
        XCTAssertEqual(members?.map { $0.key }, ["b", "a\"q", "c", "d"])
        XCTAssertEqual(members?.map { $0.value }, [#"[1, {"x":"]}"}]"#, #""s\\\"}""#, "null", "-1.5e3"])
        XCTAssertEqual(JSONText.member("a\"q", of: #"{"a\"q":1,"a\"q":2}"#), "2")
        XCTAssertEqual(JSONText.elements(of: #"[ {"a":1} ,"x,y", 2 ]"#), [#"{"a":1}"#, #""x,y""#, "2"])
        XCTAssertEqual(JSONText.members(of: " {} ")?.count, 0)
        XCTAssertEqual(JSONText.elements(of: "[]"), [])
        XCTAssertNil(JSONText.members(of: "[1]"))
        XCTAssertNil(JSONText.elements(of: #"{"a":1}"#))
        XCTAssertEqual(JSONText.literal("a\"b\\c\n\t\u{1}é/"), #""a\"b\\c\n\t\u0001é/""#)
    }

    private func assertNativeError(
        _ error: Error, phase: NativePhase, status: String, code: String?,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        guard let e = error as? LiteRTLMNativeError else {
            XCTFail("expected LiteRTLMNativeError, got \(error)", file: file, line: line)
            return
        }
        XCTAssertEqual(e.phase, phase, file: file, line: line)
        XCTAssertEqual(e.status, status, file: file, line: line)
        XCTAssertEqual(e.code, code, file: file, line: line)
    }
}
