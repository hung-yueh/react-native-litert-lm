package com.margelo.nitro.dev.litert.litertlm

import com.google.ai.edge.litertlm.BenchmarkInfo
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.MessageCallback
import java.util.concurrent.CountDownLatch

/**
 * Thought text in the marker pair JS turns into `thinking` events
 * (NATIVE_THINKING_CHANNEL in src/core/streamEvents.ts; mirrors iOS).
 */
internal fun thinkingMarker(text: String) = "<litertlm:thinking>$text</litertlm:thinking>"

/**
 * The thought text of a streamed message: LiteRT-LM 0.19 parses a bundle's
 * reasoning channel (Gemma 4's "thought") out of the reply into
 * [com.google.ai.edge.litertlm.Message.channels]. A tool-call channel isn't
 * thought.
 */
internal fun thoughtText(message: LiteRTMessage): String =
    message.channels.filterKeys { it != "tool_call" }.values.joinToString("")

/** What a finished message brought back. */
internal class Reply(
    /** The text, with tool calls in the `<tool_call>{json}</tool_call>` markers JS parses. */
    val text: String,
    /** It carried channel content (thinking), so the engine takes the reply in again without it. */
    val thought: Boolean,
    /** When a streamed reply's first text came (0 if none did); null for a blocking message. */
    val firstTokenMs: Double?,
) {
    companion object {
        /** The reply of a blocking message, or one piece of a streamed one. */
        fun of(message: LiteRTMessage) = Reply(
            text = message.contents.contents.filterIsInstance<Content.Text>().joinToString("") { it.text } +
                serializeToolCallMarkers(message.toolCalls),
            thought = message.channels.values.any { it.isNotEmpty() },
            firstTokenMs = null,
        )
    }
}

/**
 * Passes a streamed reply to [onToken] as it comes, and holds it for [await].
 *
 * The engine calls this on its own threads, at times with one of its locks
 * held, so nothing here may take a lock or call the engine. [readStats] may
 * read its benchmark info, which takes no lock. It runs when the stream ends:
 * the engine starts to take a reply in again without its thought right after.
 */
internal class StreamingCallbackListener(
    private val readStats: () -> BenchmarkInfo? = { null },
    private val onToken: (String) -> Unit,
) : MessageCallback {
    private val startTime = System.nanoTime()
    private val ended = CountDownLatch(1)
    private val text = StringBuilder()
    private var thought = false
    private var firstTokenMs = 0.0
    private var failure: Throwable? = null

    /** What [readStats] gave, once [await] has returned. */
    var stats: BenchmarkInfo? = null
        private set

    override fun onMessage(message: LiteRTMessage) {
        val piece = Reply.of(message)
        thought = thought || piece.thought
        // Thought text goes to JS only: it isn't part of the reply.
        val thinking = thoughtText(message)
        if (thinking.isNotEmpty()) onToken(thinkingMarker(thinking))
        if (piece.text.isEmpty()) return
        if (text.isEmpty()) firstTokenMs = (System.nanoTime() - startTime) / 1e6
        text.append(piece.text)
        onToken(piece.text)
    }

    override fun onDone() {
        stats = readStats()
        ended.countDown()
    }

    override fun onError(throwable: Throwable) {
        failure = throwable
        ended.countDown()
    }

    /** The whole reply, once the stream has ended. Throws what it failed with. */
    fun await(): Reply {
        ended.await()
        failure?.let { throw it }
        return Reply(text.toString(), thought, firstTokenMs)
    }
}
