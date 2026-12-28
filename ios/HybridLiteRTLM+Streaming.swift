//
//  HybridLiteRTLM+Streaming.swift
//  react-native-litert-lm
//
//  What the engine answers: a message, or a stream of them.
//

import Foundation
import CLiteRTLM

/// A message from the engine: a whole reply, or one piece of a streamed one.
struct EngineMessage {
    /// The text, with tool calls in the `<tool_call>{json}</tool_call>` markers JS parses.
    let text: String
    /// The thought text: LiteRT-LM 0.19 parses a bundle's reasoning channel out of the reply, into
    /// `{"role":"assistant","channels":{"thought":…},"reasoning_content":…}`.
    let thought: String

    init(json: String) {
        let message = (try? JSONSerialization.jsonObject(with: Data(json.utf8))) as? [String: Any] ?? [:]
        var text = message["content"] as? String ?? ""
        for part in message["content"] as? [[String: Any]] ?? [] where part["type"] as? String == "text" {
            text += part["text"] as? String ?? ""
        }
        // {"role":"assistant","tool_calls":[{"type":"function","function":{"name":…,"arguments":{…}}}]}:
        // read from the message's own text, so the arguments keep the model's order.
        if message["tool_calls"] != nil, let calls = JSONText.member("tool_calls", of: json).flatMap(JSONText.elements(of:)) {
            text += calls.map(HybridLiteRTLM.toolCallMarker).joined()
        }
        self.text = text
        thought = message["reasoning_content"] as? String ?? ""
    }
}

/// Passes a streamed reply to `onToken` as it comes, and holds it for `wait()`.
///
/// The engine calls this on its own threads, at times with one of its locks
/// held, so nothing here may take a lock or call the engine.
final class ReplyStream {
    private let onToken: (_ token: String, _ done: Bool) -> Void
    private let ended = DispatchSemaphore(value: 0)
    private(set) var text = ""
    private(set) var firstTokenTime: Date?
    private(set) var endTime = Date()
    private var failure: LiteRTLMNativeError?

    init(onToken: @escaping (_ token: String, _ done: Bool) -> Void) {
        self.onToken = onToken
    }

    /// The engine's callback, with the stream as its data. A chunk and its strings last for the call only.
    static let callback: LiteRtLmStreamCallback = { data, chunk in
        guard let data = data, let chunk = chunk else { return }
        let stream = Unmanaged<ReplyStream>.fromOpaque(data).takeUnretainedValue()
        var message: UnsafePointer<CChar>?, error: UnsafePointer<CChar>?, isFinal = false
        // These fail only without a chunk.
        litert_lm_stream_chunk_get_text(chunk, &message)
        litert_lm_stream_chunk_get_error(chunk, &error)
        litert_lm_stream_chunk_is_final(chunk, &isFinal)
        if let message = message { stream.receive(EngineMessage(json: String(cString: message))) }
        if isFinal { stream.end(error.map { .fromStatusMessage(.execute, String(cString: $0)) }) }
    }

    func receive(_ message: EngineMessage) {
        // Thought text goes to JS only: it isn't part of the reply.
        if !message.thought.isEmpty { onToken(HybridLiteRTLM.thinkingMarker(message.thought), false) }
        // A reply starts at its first character that isn't whitespace.
        let piece = text.isEmpty
            ? String(message.text.drop { $0.unicodeScalars.allSatisfy(CharacterSet.whitespacesAndNewlines.contains) })
            : message.text
        guard !piece.isEmpty else { return }
        if firstTokenTime == nil { firstTokenTime = Date() }
        text += piece
        onToken(piece, false)
    }

    func end(_ failure: LiteRTLMNativeError? = nil) {
        self.failure = failure
        endTime = Date()
        ended.signal()
    }

    /// Returns once the stream has ended. Throws what it failed with.
    func wait() throws {
        ended.wait()
        if let failure = failure { throw failure }
    }
}

extension HybridLiteRTLM {
    /// Thought text in the marker pair JS turns into `thinking` events
    /// (NATIVE_THINKING_CHANNEL in src/core/streamEvents.ts; mirrors Android).
    static func thinkingMarker(_ text: String) -> String {
        "<litertlm:thinking>\(text)</litertlm:thinking>"
    }
}
