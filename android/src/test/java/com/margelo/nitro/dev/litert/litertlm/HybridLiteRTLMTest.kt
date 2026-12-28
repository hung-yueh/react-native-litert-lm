package com.margelo.nitro.dev.litert.litertlm

import org.junit.Assert.*
import org.junit.Before
import org.junit.After
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import dev.litert.litertlm.LiteRTLMInitProvider
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.LoraConfig
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.ThinkingConfig
import com.margelo.nitro.core.Promise

/** Waits for work queued on an instance's engine thread. */
internal fun <T> Promise<T>.settled(): Promise<T> {
    while (!isCompleted) Thread.sleep(1)
    return this
}

@RunWith(RobolectricTestRunner::class)
class HybridLiteRTLMTest {
    private lateinit var bridge: HybridLiteRTLM

    @Before
    fun setUp() {
        // Initialize the static applicationContext inside LiteRTLMInitProvider via reflection
        try {
            val field = LiteRTLMInitProvider::class.java.getDeclaredField("applicationContext")
            field.isAccessible = true
            field.set(null, RuntimeEnvironment.getApplication())
        } catch (e: Exception) {
            e.printStackTrace()
        }
        
        bridge = HybridLiteRTLM()
    }

    @After
    fun tearDown() {
        bridge.close()
    }

    @Test
    fun testAndroidPathTraversalPrevention() {
        val traversals = arrayOf("../secret", "/etc/hosts", "nested\\..\\file", "..", "../", "..\\")
        for (traversal in traversals) {
            val promise = bridge.deleteModel(traversal)
            assertNotNull("Promise should not be null", promise)
            assertTrue("Promise should be completed", promise.isCompleted)
            assertNotNull("Promise should have rejected with an error for filename: $traversal", promise.error)
            val error = promise.error!!
            val errMsg = error.message ?: error.cause?.message ?: ""
            assertTrue("Expected message to contain traversal warning, got: $errMsg",
                errMsg.contains("path traversal or directory separators are not allowed"))
        }
    }

    @Test
    fun testAndroidHTTPSDownloadEnforcement() {
        val promise = bridge.downloadModel("http://insecure.site/model.bin", "model.bin", null)
        assertNotNull("Promise should not be null", promise)
        assertTrue("Promise should be completed", promise.isCompleted)
        assertNotNull("Promise should have rejected with an error", promise.error)
        val error = promise.error!!
        val errMsg = error.message ?: error.cause?.message ?: ""
        assertTrue("Expected message to contain HTTPS warning, got: $errMsg",
            errMsg.contains("HTTPS is required for security"))
    }

    @Test
    fun testAndroidMemoryTelemetry() {
        val mem = bridge.getMemoryUsage()
        assertNotNull(mem)
        assertTrue(mem.nativeHeapBytes >= 0.0)
        assertTrue(mem.residentBytes >= 0.0)
        assertTrue(mem.availableMemoryBytes >= 0.0)
    }

    @Test
    fun testSendMessageWithImageAsyncRejectsWithoutModel() {
        val promise = bridge.sendMessageWithImageAsync("hello", "/tmp/image.jpg") { _, _ -> }.settled()
        assertNotNull("Promise should have rejected without model", promise.error)
        val errMsg = promise.error!!.message ?: promise.error!!.cause?.message ?: ""
        assertTrue("Expected no-model error, got: $errMsg",
            errMsg.contains("No model loaded"))
    }

    @Test
    fun testSendMessageWithAudioAsyncRejectsWithoutModel() {
        val promise = bridge.sendMessageWithAudioAsync("hello", "/tmp/audio.wav") { _, _ -> }.settled()
        assertNotNull("Promise should have rejected without model", promise.error)
        val errMsg = promise.error!!.message ?: promise.error!!.cause?.message ?: ""
        assertTrue("Expected no-model error, got: $errMsg",
            errMsg.contains("No model loaded"))
    }

    @Test
    fun testAMediaPartWithNeitherPathNorBufferIsRefused() {
        for ((type, label) in listOf(PartType.IMAGE to "Image", PartType.AUDIO to "Audio")) {
            val part = MultimodalPart(type, text = null, path = null, imageBuffer = null, audioBuffer = null, name = null, responseJson = null)
            val promise = bridge.execute(arrayOf(MultimodalPartFactories.textPart("What is this?"), part), null, null).settled()
            assertEquals(
                "[LiteRTLM:execute:INVALID_ARGUMENT:INVALID_INPUT] $label part needs a path or a buffer",
                promise.error?.message,
            )
        }
    }

    @Test
    fun testAndroidInitialStats() {
        val stats = bridge.getStats()
        assertNotNull(stats)
        assertEquals(0.0, stats.promptTokens, 0.0)
        assertEquals(0.0, stats.completionTokens, 0.0)
        assertEquals(0.0, stats.totalTokens, 0.0)
        assertEquals(0.0, stats.timeToFirstToken, 0.0)
        assertEquals(0.0, stats.totalTime, 0.0)
        assertEquals(0.0, stats.tokensPerSecond, 0.0)
    }

    @Test
    fun testDeleteModelCleanupLogic() {
        val loadedPathField = HybridLiteRTLM::class.java.getDeclaredField("loadedModelPath")
        loadedPathField.isAccessible = true
        loadedPathField.set(bridge, "/path/to/my_loaded_model.litertlm")

        bridge.deleteModel("other_model.litertlm").settled()
        assertEquals("/path/to/my_loaded_model.litertlm", loadedPathField.get(bridge))

        bridge.deleteModel("my_loaded_model.litertlm").settled()
        assertNull(loadedPathField.get(bridge))
    }

    // ── Memory pressure: onTrimMemory → MemoryWarningLevel mapping ──────────

    private fun registeredCallbacks(): android.content.ComponentCallbacks2 {
        val field = HybridLiteRTLM::class.java.getDeclaredField("componentCallbacks")
        field.isAccessible = true
        return field.get(bridge) as android.content.ComponentCallbacks2
    }

    @Test
    fun testTrimMemoryLevelMapping() {
        val received = mutableListOf<MemoryWarningLevel>()
        bridge.setMemoryWarningCallback { level, usage ->
            assertTrue(usage.residentBytes >= 0.0)
            received.add(level)
        }
        val callbacks = registeredCallbacks()

        // TRIM_MEMORY_RUNNING_MODERATE (5) / RUNNING_LOW (10) → MODERATE
        callbacks.onTrimMemory(android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_MODERATE)
        callbacks.onTrimMemory(android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW)
        // RUNNING_CRITICAL (15) and COMPLETE (80) → CRITICAL
        callbacks.onTrimMemory(android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL)
        callbacks.onTrimMemory(android.content.ComponentCallbacks2.TRIM_MEMORY_COMPLETE)
        // Below every threshold → no event
        callbacks.onTrimMemory(0)

        assertEquals(
            listOf(
                MemoryWarningLevel.MODERATE,
                MemoryWarningLevel.MODERATE,
                MemoryWarningLevel.CRITICAL,
                MemoryWarningLevel.CRITICAL,
            ),
            received,
        )
    }

    @Test
    fun testLowMemoryMapsToCritical() {
        val received = mutableListOf<MemoryWarningLevel>()
        bridge.setMemoryWarningCallback { level, _ -> received.add(level) }
        @Suppress("DEPRECATION")
        registeredCallbacks().onLowMemory()
        assertEquals(listOf(MemoryWarningLevel.CRITICAL), received)
    }

    @Test
    fun testClearMemoryWarningCallbackStopsEvents() {
        val received = mutableListOf<MemoryWarningLevel>()
        bridge.setMemoryWarningCallback { level, _ -> received.add(level) }
        val callbacks = registeredCallbacks()
        bridge.clearMemoryWarningCallback()
        callbacks.onTrimMemory(android.content.ComponentCallbacks2.TRIM_MEMORY_COMPLETE)
        assertTrue(received.isEmpty())
    }

    // ── Config plumbing: every load starts from its own config ──────────────

    private val fullConfig = LLMConfig(
        systemPrompt = "You are terse.",
        backend = Backend.GPU,
        maxContextTokens = 8192.0,
        maxOutputTokens = 512.0,
        maxTokens = null,
        temperature = 0.3,
        topK = 12.0,
        topP = 0.8,
        multimodal = null,
        tools = arrayOf(ToolDefinition("get_weather", "Weather", "{}")),
        enableSpeculativeDecoding = true,
        speculativeDecodingMode = null,
        chatTemplate = "{{ messages }}",
        enableStructuredOutput = true,
        thinking = ThinkingOptions(enabled = true, tokenBudget = 128.0),
        numThreads = null,
        maxVisionTokensPerImage = null,
        gpu = null,
        singleThreadedExecution = null,
        prefillChunkSize = null,
        activationDataType = null,
        loraPath = "/lora/adapter.bin",
        audioLoraPath = null,
        loraRank = null,
        streamToolCalls = null,
        toolCallChannelName = null,
        forceLoad = null,
        exactStats = true,
    )

    @Test
    fun testALoadKeepsNothingOfTheConfigBeforeIt() {
        val configField = HybridLiteRTLM::class.java.getDeclaredField("config").apply { isAccessible = true }
        for (config in listOf(fullConfig, null)) {
            // The model file doesn't exist, so the load rejects, after taking its config.
            val promise = bridge.loadModel("/nonexistent/model.litertlm", config).settled()
            assertNotNull("Load of a nonexistent model should reject", promise.error)
            assertSame(config, configField.get(bridge))
        }
    }

    @Test
    fun testConversationConfigTakesTheLoadsSettings() {
        val sdk = HybridLiteRTLM.conversationConfig(fullConfig)
        assertEquals(listOf(Content.Text("You are terse.")), sdk.systemInstruction?.contents)
        assertEquals(SamplerConfig(topK = 12, topP = 0.8, temperature = 0.3), sdk.samplerConfig)
        assertEquals(512, sdk.maxOutputToken)
        assertEquals(1, sdk.tools.size)
        assertEquals("{{ messages }}", sdk.chatTemplate)
        assertEquals(ThinkingConfig(enableThinking = true, thinkingTokenBudget = 128), sdk.thinkingConfig)
        assertEquals(LoraConfig("/lora/adapter.bin", null), sdk.loraConfig)
        assertTrue(sdk.enableResponseFormat)

        val override = HybridLiteRTLM.conversationConfig(fullConfig, systemPromptOverride = "Be kind.")
        assertEquals(listOf(Content.Text("Be kind.")), override.systemInstruction?.contents)
    }

    @Test
    fun testConversationConfigFallsBackToTheDocumentedDefaults() {
        val sdk = HybridLiteRTLM.conversationConfig(null)
        assertNull(sdk.systemInstruction)
        assertEquals(SamplerConfig(topK = 40, topP = 0.95, temperature = 0.7), sdk.samplerConfig)
        assertEquals(1024, sdk.maxOutputToken)
        assertTrue(sdk.tools.isEmpty())
        assertNull(sdk.chatTemplate)
        assertNull(sdk.thinkingConfig)
        assertNull(sdk.loraConfig)
        assertFalse(sdk.enableResponseFormat)
    }

    @Test
    fun testLegacyMaxTokensCapsTheReplyOnlyWithoutTheNewFields() {
        val legacy = fullConfig.copy(maxTokens = 256.0, maxContextTokens = null, maxOutputTokens = null)
        assertEquals(256, HybridLiteRTLM.conversationConfig(legacy).maxOutputToken)
        val split = fullConfig.copy(maxTokens = 256.0, maxOutputTokens = null)
        assertEquals(1024, HybridLiteRTLM.conversationConfig(split).maxOutputToken)
    }

    // ── What JS sees changes with the call, before the engine follows ───────

    private val transcript = """[{"role":"user","content":"My name is Ana."},{"role":"model","content":"Hi Ana!"}]"""

    @Test
    fun testAResetWithoutAModelOnlyReplacesTheTranscript() {
        bridge.resetConversation(transcript, null, null, null)
        assertEquals(listOf("My name is Ana.", "Hi Ana!"), bridge.getHistory().map { it.content })
        assertEquals(-1.0, bridge.getContextTokenCount(), 0.0)
        bridge.resetConversation(null, null, null, null)
        assertTrue(bridge.getHistory().isEmpty())
    }

    @Test
    fun testTheTranscriptEndsWithItsModel() {
        val endings = mapOf<String, () -> Unit>(
            "loadModel()" to { bridge.loadModel("/nonexistent/model.litertlm", null) },
            "unload()" to { bridge.unload() },
            "close()" to { bridge.close() },
        )
        for ((name, end) in endings) {
            bridge.resetConversation(transcript, null, null, null)
            end()
            assertTrue("$name leaves nothing in getHistory()", bridge.getHistory().isEmpty())
        }
    }

    private fun sendWithSchema(schema: String): LiteRTLMNativeException {
        val options = ExecuteOptions(
            responseSchema = schema, responseRegex = null, repetitionPenalty = null, presencePenalty = null,
            frequencyPenalty = null, penaltyWindowSize = null, noRepeatNgramSize = null, noRepeatNgramWindowSize = null,
            suppressTokens = null, maxOutputTokens = null, thinking = null, visualTokenBudget = null,
        )
        val promise = bridge.execute(arrayOf(MultimodalPartFactories.textPart("hi")), null, options).settled()
        return promise.error as LiteRTLMNativeException
    }

    @Test
    fun testAMalformedSchemaIsAnInvalidInput() {
        assertEquals("INVALID_ARGUMENT", sendWithSchema("{not json").status)
    }

    @Test
    fun testASchemaWithoutAModelReportsTheMissingModel() {
        assertEquals("MODEL_NOT_LOADED", sendWithSchema("{}").code)
    }

    // ── A load that another call overtakes ──────────────────────────────────

    /** Runs [overtake] while a load of a file waits to start, with a message sent behind it: the errors of both. */
    private fun overtakenLoad(overtake: (model: java.io.File) -> Unit): List<String?> {
        val model = java.io.File.createTempFile("model", ".litertlm")
        val ticket = Teardowns.begin()
        val load = bridge.loadModel(model.path, null)
        val message = bridge.sendMessage("hi")
        overtake(model)
        Teardowns.end(ticket)
        return listOf(load, message).map { (it.settled().error as? LiteRTLMNativeException)?.code }
    }

    @Test
    fun testAnOvertakenLoadAndTheMessageBehindItReject() {
        val expected = listOf("MODEL_NOT_LOADED", "INFERENCE_CANCELLED")
        assertEquals("deleteModel()", expected, overtakenLoad { bridge.deleteModel(it.name) })
        assertEquals("unload()", expected, overtakenLoad { bridge.unload() })
        assertEquals("close()", expected, overtakenLoad { bridge.close() })
    }

    // ── Concurrency smoke: overlapping calls all settle ─────────────────────

    @Test
    fun testMessagesSentWhileAnotherThreadUnloadsAllReject() {
        val unloader = Thread {
            repeat(20) {
                bridge.unload()
                bridge.resetConversation(null, null, null, null)
            }
        }.apply { start() }
        repeat(20) {
            val error = bridge.sendMessageAsync("hi") { _, _ -> }.settled().error
            // Cancelled, if an unload() came between sending it and its turn
            assertTrue("got: $error", (error as LiteRTLMNativeException).code in listOf("MODEL_NOT_LOADED", "INFERENCE_CANCELLED"))
        }
        unloader.join()
    }

    @Test
    fun testCloseReportsTheClosedStateAtOnce() {
        bridge.close()
        assertFalse(bridge.isReady())
        val promise = bridge.execute(arrayOf(MultimodalPartFactories.textPart("hi")), null, null).settled()
        assertTrue("execute after close() must reject as not loaded, got: ${promise.error}",
            promise.error?.message?.contains("MODEL_NOT_LOADED") == true)
    }

    /**
     * A load waits for engines closed before it was called — and only those,
     * so a close() started behind a load can't deadlock it.
     */
    @Test
    fun testLoadsWaitOnlyForEarlierTeardowns() {
        val earlier = Teardowns.begin()
        val mark = Teardowns.mark()
        val later = Teardowns.begin()
        val returned = java.util.concurrent.CountDownLatch(1)
        Thread {
            Teardowns.await(mark)
            returned.countDown()
        }.start()
        assertFalse("must wait for the earlier teardown",
            returned.await(300, java.util.concurrent.TimeUnit.MILLISECONDS))
        Teardowns.end(earlier)
        assertTrue("must not wait for the later teardown",
            returned.await(5, java.util.concurrent.TimeUnit.SECONDS))
        Teardowns.end(later)
    }
}
