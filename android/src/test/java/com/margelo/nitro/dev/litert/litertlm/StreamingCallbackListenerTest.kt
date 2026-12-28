package com.margelo.nitro.dev.litert.litertlm

import com.google.ai.edge.litertlm.BenchmarkInfo
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.ExperimentalFlags
import com.google.ai.edge.litertlm.ToolCall
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertSame
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import java.util.concurrent.CancellationException

@RunWith(RobolectricTestRunner::class)
class StreamingCallbackListenerTest {

    private val tokens = mutableListOf<String>()
    private val listener = StreamingCallbackListener { tokens += it }

    @Test
    fun aFailedStreamThrowsWhatItFailedWith() {
        // How the SDK reports a stream that close(), unload() or a reset cancelled.
        val cancel = CancellationException("Task cancelled")
        listener.onError(cancel)
        assertSame(cancel, assertThrows(CancellationException::class.java) { listener.await() })
        assertTrue(tokens.isEmpty())
    }

    @Test
    fun thoughtTextStreamsInItsMarkersAndStaysOutOfTheReply() {
        listener.onMessage(LiteRTMessage.model(Contents.of(""), emptyList(), mapOf("thought" to "Two plus two")))
        listener.onMessage(LiteRTMessage.model("It is 4."))
        listener.onDone()
        assertEquals(listOf("<litertlm:thinking>Two plus two</litertlm:thinking>", "It is 4."), tokens)
        val reply = listener.await()
        assertEquals("It is 4.", reply.text)
        assertTrue(reply.thought)
    }

    @Test
    fun theEnginesNumbersAreReadAsTheStreamEnds() {
        var last = engine
        val listener = StreamingCallbackListener({ last }) {}
        listener.onMessage(LiteRTMessage.model("It is 4."))
        listener.onDone()
        last = engine.copy(lastPrefillTokenCount = 9) // the engine takes the reply in again
        listener.await()
        assertEquals(20, listener.stats?.lastPrefillTokenCount)
    }

    @Test
    fun aToolCallArrivesInItsMarkers() {
        listener.onMessage(
            LiteRTMessage.model(Contents.of(emptyList()), listOf(ToolCall("get_time", mapOf("city" to "Oslo")))),
        )
        listener.onDone()
        val marker = """<tool_call>{"name":"get_time","arguments":{"city":"Oslo"}}</tool_call>"""
        assertEquals(listOf(marker), tokens)
        assertEquals(marker, listener.await().text)
    }

    @Test
    fun theMessageThatEndsATurnSendsNoToken() {
        // LiteRT-LM 0.21 ends a stream with a message that has no content.
        listener.onMessage(LiteRTMessage.model())
        listener.onDone()
        assertTrue(tokens.isEmpty())
        assertEquals("no text came, so there is no first token to time", 0.0, listener.await().firstTokenMs!!, 0.0)
    }

    private val engine = BenchmarkInfo(
        initTimeInSecond = 1.0,
        // The conversation's first turn: a later message must not report it.
        timeToFirstTokenInSecond = 9.0,
        lastPrefillTokenCount = 20,
        lastDecodeTokenCount = 128,
        lastPrefillTokensPerSecond = 200.0,
        lastDecodeTokensPerSecond = 64.0,
    )

    @Test
    fun aMessageWithTheEngineNumbersReportsTheLastTurns() {
        val streamed = generationStats(engine, "hi", "a reply", 4_000.0, 90.0)
        assertEquals(148.0, streamed.totalTokens, 0.0)
        assertEquals(90.0, streamed.timeToFirstToken, 0.0)
        assertEquals(4_000.0, streamed.totalTime, 0.0)
        assertEquals(64.0, streamed.tokensPerSecond, 0.0)

        // 20 tokens at 200 tokens/s
        val blocking = generationStats(engine, "hi", "a reply", 4_000.0)
        assertEquals(100.0, blocking.timeToFirstToken, 1e-9)
    }

    @Test
    fun aReplyThatThoughtEstimatesThePromptSideButKeepsTheEngineDecode() {
        // LiteRT-LM 0.19+ re-prefills a reply with channel content at the end of
        // the same message, so the engine's last prefill turn is that refill.
        val stats = generationStats(engine, "12345678", "a reply", 4_000.0, refilled = true)
        assertEquals("estimated from 8 characters", 2.0, stats.promptTokens, 0.0)
        assertEquals("the engine's decode count", 128.0, stats.completionTokens, 0.0)
        assertEquals(64.0, stats.tokensPerSecond, 0.0)
        assertEquals("a blocking message has no prefill time to report then", 0.0, stats.timeToFirstToken, 0.0)
    }

    @Test
    fun speculativeDecodingModeComesFromTheModeThenTheBoolean() {
        assertEquals(SpeculativeDecodingMode.ADAPTIVE, speculativeDecodingModeOf(SpeculativeDecodingMode.ADAPTIVE, false))
        assertEquals(SpeculativeDecodingMode.ON, speculativeDecodingModeOf(null, true))
        assertEquals(SpeculativeDecodingMode.OFF, speculativeDecodingModeOf(null, false))
        assertNull("unset keeps the engine's default", speculativeDecodingModeOf(null, null))
        assertNull(null.toSdkConfig())
        assertEquals(
            com.google.ai.edge.litertlm.SpeculativeDecodingMode.ADAPTIVE,
            SpeculativeDecodingMode.ADAPTIVE.toSdkConfig()?.mode,
        )
    }

    @Test
    fun aMessageWithoutTheEngineNumbersIsAnEstimate() {
        val streamed = generationStats(null, "12345678", "1234", 2_000.0, 90.0)
        assertEquals(2.0, streamed.promptTokens, 0.0)
        assertEquals(1.0, streamed.completionTokens, 0.0)
        assertEquals(3.0, streamed.totalTokens, 0.0)
        assertEquals(90.0, streamed.timeToFirstToken, 0.0)
        assertEquals(0.5, streamed.tokensPerSecond, 0.0)

        val blocking = generationStats(null, "12345678", "1234", 2_000.0)
        assertEquals(0.0, blocking.timeToFirstToken, 0.0)
        assertEquals("no time, no rate", 0.0, generationStats(null, "", "", 0.0).tokensPerSecond, 0.0)
    }

    @OptIn(ExperimentalApi::class)
    @Test
    fun benchmarkModeIsSetOnlyWhileTheEngineIsCreated() {
        assertFalse(ExperimentalFlags.enableBenchmark)
        assertTrue(EngineFlags.forEngine(null, benchmark = true) { ExperimentalFlags.enableBenchmark })
        assertFalse(ExperimentalFlags.enableBenchmark)
        assertFalse(EngineFlags.forEngine(null, benchmark = false) { ExperimentalFlags.enableBenchmark })
        runCatching { EngineFlags.forEngine<Unit>(null, benchmark = true) { throw IllegalStateException() } }
        assertFalse("a failed creation restores it too", ExperimentalFlags.enableBenchmark)
    }
}
