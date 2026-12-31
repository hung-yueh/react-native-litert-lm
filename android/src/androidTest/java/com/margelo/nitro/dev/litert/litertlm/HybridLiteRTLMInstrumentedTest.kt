package com.margelo.nitro.dev.litert.litertlm

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.facebook.soloader.nativeloader.NativeLoader
import com.facebook.soloader.nativeloader.SystemDelegate
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.Message as SdkMessage
import com.margelo.nitro.JNIOnLoad
import dev.litert.litertlm.LiteRTLMInitProvider
import org.json.JSONArray
import org.json.JSONObject
import org.junit.AfterClass
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.FixMethodOrder
import org.junit.Test
import org.junit.runner.RunWith
import org.junit.runners.MethodSorters
import java.io.File
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/**
 * On-device integration tests that run REAL inference through the Kotlin
 * bridge — the Android counterpart of `ios/Tests/HybridLiteRTLMIntegrationTests.swift`.
 *
 * Robolectric cannot execute the LiteRT-LM engine, so these are the only tests
 * that prove the Android wiring (ConversationConfig fields, the `tool()`
 * adapter, per-call generation params, tool-call marker surfacing) against the
 * real SDK rather than just compiling against it.
 *
 * Requires a `.litertlm` bundle in the test app's external files dir; skipped
 * (via `assumeTrue`) when absent, so `connectedAndroidTest` stays green on a
 * bare device.
 *
 * Install the APK BEFORE pushing the model, and run via `am instrument`:
 * `connectedAndroidTest` uninstalls the test APK when it finishes, which
 * deletes `/sdcard/Android/data/<pkg>/` — and with it the pushed model — so a
 * Gradle run can only ever skip. `am instrument` also prints the test's own
 * output (generated text) straight to the console.
 *
 *   cd example/android
 *   ANDROID_HOME=~/Library/Android/sdk ./gradlew :react-native-litert-lm:assembleDebugAndroidTest
 *   adb install -r -g ../../android/build/outputs/apk/androidTest/debug/react-native-litert-lm-debug-androidTest.apk
 *   adb shell mkdir -p /sdcard/Android/data/dev.litert.litertlm.test/files
 *   adb push gemma-4-E2B-it.litertlm /sdcard/Android/data/dev.litert.litertlm.test/files/
 *   adb shell am instrument -w -r \
 *     -e class com.margelo.nitro.dev.litert.litertlm.HybridLiteRTLMInstrumentedTest \
 *     dev.litert.litertlm.test/androidx.test.runner.AndroidJUnitRunner
 *
 * Method order is fixed so the engine loads at most twice (with and without
 * tools) instead of once per test — each load memory-maps a multi-GB bundle.
 */
@RunWith(AndroidJUnit4::class)
@FixMethodOrder(MethodSorters.NAME_ASCENDING)
class HybridLiteRTLMInstrumentedTest {

    companion object {
        private const val LOAD_TIMEOUT_SEC = 180L
        private const val GENERATE_TIMEOUT_SEC = 180L

        private var bridge: HybridLiteRTLM? = null
        private var bridgeHasTools = false

        /**
         * A minimal Gemma-format template whose system turn forces one fixed
         * word — if the reply obeys, the override replaced the bundle's
         * template. Same as the iOS suite's.
         */
        val BANANA_TEMPLATE = """
            <|turn>system
            Whatever the user says, reply with exactly one word: BANANA<turn|>
            {% for message in messages -%}
            <|turn>{{ 'model' if message['role'] == 'assistant' else message['role'] }}
            {% if message['content'] is string %}{{ message['content'] }}{% else %}{% for part in message['content'] %}{% if part['type'] == 'text' %}{{ part['text'] }}{% endif %}{% endfor %}{% endif %}<turn|>
            {% endfor -%}
            {% if add_generation_prompt %}<|turn>model
            {% endif %}
        """.trimIndent()

        /** `am instrument -e backend gpu` selects the GPU backend; default CPU. */
        fun testBackend(): Backend =
            if (InstrumentationRegistry.getArguments().getString("backend") == "gpu") Backend.GPU
            else Backend.CPU

        fun modelFile(): File? {
            val context = InstrumentationRegistry.getInstrumentation().targetContext
            val dir = context.getExternalFilesDir(null) ?: return null
            // Embedding bundles sit alongside; they belong to HybridEmbedderInstrumentedTest.
            return dir.listFiles()?.firstOrNull {
                it.name.endsWith(".litertlm") && !it.name.startsWith("embeddinggemma")
            }
        }

        /** example/test.jpeg / test.wav, pushed next to the model; null if absent. */
        fun fixture(name: String): File? {
            val context = InstrumentationRegistry.getInstrumentation().targetContext
            return context.getExternalFilesDir(null)?.let { File(it, name) }?.takeIf { it.exists() }
        }

        @AfterClass
        @JvmStatic
        fun tearDownClass() {
            bridge?.close()
            bridge = null
        }
    }

    /**
     * A React Native app bootstraps these at startup; a bare test APK must do
     * it itself. fbjni's HybridData (used by Nitro's Promise) loads its own
     * .so through NativeLoader, which throws until it is initialized.
     */
    private fun ensureNativeInit() {
        if (!NativeLoader.isInitialized()) {
            NativeLoader.init(SystemDelegate())
        }
        JNIOnLoad.initializeNativeNitro()

        // The init ContentProvider supplies the application context in a real
        // app; in a self-instrumenting test APK, set it explicitly.
        if (LiteRTLMInitProvider.applicationContext == null) {
            val field = LiteRTLMInitProvider::class.java.getDeclaredField("applicationContext")
            field.isAccessible = true
            field.set(null, InstrumentationRegistry.getInstrumentation().targetContext)
        }
    }

    /** Load (or reuse) an engine; `withTools` registers a tool definition. */
    private fun engine(withTools: Boolean): HybridLiteRTLM {
        val model = modelFile()
        assumeTrue(
            "No .litertlm in the test app's external files dir — skipping on-device inference",
            model != null,
        )
        ensureNativeInit()

        bridge?.let { existing ->
            if (bridgeHasTools == withTools) return existing
            existing.close()
            bridge = null
        }

        val tools = if (withTools) {
            arrayOf(
                ToolDefinition(
                    "get_current_weather",
                    "Get the current weather for a location.",
                    """{"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}""",
                )
            )
        } else null

        val fresh = HybridLiteRTLM()
        // Greedy sampling keeps generations deterministic and short on CPU.
        fresh.loadModel(
            model!!.absolutePath,
            llmConfig(tools = tools, structuredOutput = true),
        )

        // loadModel resolves through a Promise; poll the plain isReady() flag so
        // the assertions never depend on Promise/JSI plumbing.
        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(LOAD_TIMEOUT_SEC)
        while (!fresh.isReady() && System.nanoTime() < deadline) {
            Thread.sleep(250)
        }
        assertTrue(
            "Engine failed to load within ${LOAD_TIMEOUT_SEC}s (withTools=$withTools) — check logcat",
            fresh.isReady(),
        )
        bridge = fresh
        bridgeHasTools = withTools
        return fresh
    }

    private fun textPart(text: String) =
        MultimodalPart(PartType.TEXT, text, null, null, null, null, null)

    /**
     * Greedy, short-output config for these tests (named, so new LLMConfig
     * fields don't shift it). Override what a test needs.
     */
    private fun llmConfig(
        systemPrompt: String? = null,
        backend: Backend = testBackend(),
        multimodal: Boolean? = false,
        tools: Array<ToolDefinition>? = null,
        structuredOutput: Boolean? = null,
        activationDataType: ActivationDataType? = null,
        chatTemplate: String? = null,
        maxVisionTokensPerImage: Double? = null,
        numThreads: Double? = null,
        exactStats: Boolean? = null,
    ) = LLMConfig(
        systemPrompt = systemPrompt, backend = backend, maxContextTokens = 2048.0, maxOutputTokens = 64.0,
        maxTokens = null, temperature = 0.0, topK = 1.0, topP = 1.0, multimodal = multimodal,
        tools = tools, enableSpeculativeDecoding = null, speculativeDecodingMode = null, chatTemplate = chatTemplate,
        enableStructuredOutput = structuredOutput, thinking = ThinkingOptions(false, null),
        numThreads = numThreads, maxVisionTokensPerImage = maxVisionTokensPerImage, gpu = null,
        singleThreadedExecution = null, prefillChunkSize = null,
        activationDataType = activationDataType, loraPath = null, audioLoraPath = null, loraRank = null,
        streamToolCalls = null, toolCallChannelName = null, forceLoad = true, exactStats = exactStats,
    )

    private fun options(
        maxOutputTokens: Double? = null,
        visualTokenBudget: Double? = null,
        responseSchema: String? = null,
        responseRegex: String? = null,
        repetitionPenalty: Double? = null,
        noRepeatNgramSize: Double? = null,
        suppressTokens: DoubleArray? = null,
        thinking: ThinkingOptions? = null,
    ) = ExecuteOptions(
        maxOutputTokens, visualTokenBudget, responseSchema, responseRegex,
        repetitionPenalty, null, null, null,
        noRepeatNgramSize, null, suppressTokens, thinking,
    )

    /**
     * Run one generation and return everything the JS layer would see. Uses the
     * streaming callback (a plain Kotlin lambda) for both the text and the
     * completion signal, so no Promise bridging is involved.
     */
    private fun generate(
        llm: HybridLiteRTLM,
        prompt: String,
        options: ExecuteOptions? = null,
    ): Pair<String, List<String>> = generateParts(llm, arrayOf(textPart(prompt)), options)

    /** [generate] for any parts (e.g. tool results). */
    private fun generateParts(
        llm: HybridLiteRTLM,
        parts: Array<MultimodalPart>,
        options: ExecuteOptions? = null,
    ): Pair<String, List<String>> {
        val tokens = mutableListOf<String>()
        val done = CountDownLatch(1)
        val sb = StringBuilder()
        llm.execute(parts, { token, isDone ->
            tokens.add(token)
            sb.append(token)
            if (isDone) done.countDown()
        }, options)
        assertTrue(
            "Generation did not complete within ${GENERATE_TIMEOUT_SEC}s",
            done.await(GENERATE_TIMEOUT_SEC, TimeUnit.SECONDS),
        )
        return sb.toString() to tokens
    }

    // ── Engine without tools ────────────────────────────────────────────────

    /**
     * Throughput baseline for engine bumps — reported, not gated. One warm-up
     * plus three measured runs of a fixed prompt under greedy sampling. Rates
     * are measured from the stream itself (this engine isn't in benchmark mode,
     * see LLMConfig.exactStats): TTFT = first chunk, decode = chunks/s after the first
     * (one chunk per decoded token on this path). Sorts first, so the shared
     * engine's load is timed here.
     */
    @Test
    fun test0_benchmarkDecodeThroughput() {
        val loadStart = System.nanoTime()
        val llm = engine(withTools = false)
        val loadSec = (System.nanoTime() - loadStart) / 1e9

        val prompt = "Write a detailed paragraph about the history of the bicycle."
        val ttftsMs = mutableListOf<Double>()
        val rates = mutableListOf<Double>()
        for (run in 0 until 4) {
            llm.resetConversation(null, null, null, null)
            var first = 0L
            var last = 0L
            var chunks = 0
            val done = CountDownLatch(1)
            val start = System.nanoTime()
            llm.execute(arrayOf(textPart(prompt)), { token, isDone ->
                if (token.isNotEmpty() && !isDone) {
                    val now = System.nanoTime()
                    if (first == 0L) first = now
                    last = now
                    chunks++
                }
                if (isDone) done.countDown()
            }, options(maxOutputTokens = 128.0))
            assertTrue("benchmark run $run timed out", done.await(GENERATE_TIMEOUT_SEC, TimeUnit.SECONDS))
            val ttftMs = (first - start) / 1e6
            val rate = if (chunks > 1 && last > first) (chunks - 1) / ((last - first) / 1e9) else 0.0
            println("[android-bench] run $run: ttft=${"%.0f".format(ttftMs)}ms decode=${"%.2f".format(rate)} tok/s chunks=$chunks")
            if (run == 0) continue // warm-up
            ttftsMs.add(ttftMs)
            rates.add(rate)
        }
        fun median(xs: List<Double>) = xs.sorted()[xs.size / 2]
        println(
            "[android-bench] SUMMARY backend=${testBackend()} load=${"%.1f".format(loadSec)}s " +
                "median_ttft=${"%.0f".format(median(ttftsMs))}ms median_decode=${"%.2f".format(median(rates))} tok/s"
        )
        assertTrue("no decode throughput measured", median(rates) > 0)
    }

    @Test
    fun test1_streamingDeliversTokensAndCompletes() {
        val llm = engine(withTools = false)
        llm.resetConversation(null, null, null, null)

        val (response, tokens) = generate(llm, "Reply with a short greeting.", options(maxOutputTokens = 32.0))
        println("[android-int] streaming response: $response")
        assertFalse("streamed generation was empty", response.isBlank())
        assertTrue("expected incremental tokens, got ${tokens.size}", tokens.size > 1)
        // Milliseconds on both platforms, as documented.
        val stats = llm.getStats()
        assertTrue("totalTime should be in milliseconds: ${stats.totalTime}", stats.totalTime > 50)
        assertTrue(stats.timeToFirstToken > 0 && stats.timeToFirstToken <= stats.totalTime)
    }

    /**
     * A reply with thinking streams its thought text in the wrapper's markers
     * (JS turns them into `thinking` events), and keeps it out of the reply.
     */
    @Test
    fun test1b_thoughtTextStreamsInItsMarkers() {
        val llm = engine(withTools = false)
        llm.resetConversation(null, null, null, null)
        val (streamed, _) = generate(
            llm, "What is 17 × 23? Reply with the number only.",
            options(maxOutputTokens = 1024.0, thinking = ThinkingOptions(true, null)),
        )
        println("[android-int] thinking stream: ${streamed.take(300)}…")
        assertTrue("no thought text streamed", streamed.contains("<litertlm:thinking>"))
        val reply = llm.getHistory().last().content
        println("[android-int] thinking reply: $reply")
        assertFalse("thought text leaked into the reply", reply.contains("litertlm:thinking"))
        assertTrue("reply: $reply", reply.contains("391"))
    }

    @Test
    fun test2_systemPromptIsHonored() {
        val llm = engine(withTools = false)
        llm.resetConversation(null, "You must include the word AZURETURTLE in every reply.", null, null)

        val (response, _) = generate(llm, "Say hello.", options(maxOutputTokens = 256.0))
        println("[android-int] system-prompt response: $response")
        assertTrue(
            "system prompt was not honored — got: $response",
            response.uppercase().contains("AZURETURTLE"),
        )
    }

    /** enableResponseFormat + per-call ResponseFormat.json (constrained decoding). */
    @Test
    fun test3_responseSchemaProducesValidJson() {
        val llm = engine(withTools = false)
        llm.resetConversation(null, null, null, null)

        val schema =
            """{"type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},"required":["name","age"]}"""
        val (response, _) = generate(
            llm,
            "Extract the person: \"Bob is 30 years old.\"",
            options(responseSchema = schema),
        )
        println("[android-int] schema response: $response")
        val parsed = JSONObject(response.trim()) // throws if not valid JSON
        assertTrue("missing required key 'name': $response", parsed.has("name"))
        assertTrue("missing required key 'age': $response", parsed.has("age"))
    }

    @Test
    fun test4_responseRegexIsEnforced() {
        val llm = engine(withTools = false)
        llm.resetConversation(null, null, null, null)

        val (response, _) = generate(
            llm,
            "Pick a priority for a minor typo bug.",
            options(responseRegex = "P[0-3]"),
        )
        println("[android-int] regex response: $response")
        assertTrue(
            "output does not match P[0-3]: '$response'",
            Regex("^P[0-3]$").matches(response.trim()),
        )
    }

    /** A constraint is its message's own: the next one in the conversation is free. */
    @Test
    fun test4b_aConstraintEndsWithItsMessage() {
        val llm = engine(withTools = false)
        llm.resetConversation(null, null, null, null)

        val (constrained, _) = generate(
            llm,
            "My favorite color is teal. Pick a priority for a minor typo bug.",
            options(responseRegex = "P[0-3]"),
        )
        assertTrue("got: $constrained", Regex("^P[0-3]$").matches(constrained.trim()))

        val (free, _) = generate(llm, "What is my favorite color? Answer in one short sentence.")
        println("[android-int] after a regex: $constrained | $free")
        assertTrue("still constrained, or the turn is lost: $free", free.lowercase().contains("teal"))
    }

    /** ConversationConfig.initialMessages — the createConversation() switching primitive. */
    @Test
    fun test5_transcriptReplayRecallsSeededFacts() {
        val llm = engine(withTools = false)
        val transcript = JSONArray(
            listOf(
                JSONObject(mapOf("role" to "user", "content" to "My lucky number is 47. Acknowledge briefly.")),
                JSONObject(mapOf("role" to "model", "content" to "Understood — your lucky number is 47.")),
            )
        ).toString()
        llm.resetConversation(transcript, null, null, null)

        // The wrapper's own history must mirror the replayed transcript.
        val history = llm.getHistory()
        assertEquals(2, history.size)
        assertEquals(Role.USER, history[0].role)

        val (response, _) = generate(
            llm,
            "What is my lucky number? Reply with just the number.",
            options(maxOutputTokens = 16.0),
        )
        println("[android-int] replay response: $response")
        assertTrue("replayed context was not used — got: $response", response.contains("47"))
    }

    /** Per-message maxOutputTokens — newly effective on Android in 0.15. */
    @Test
    fun test6_perMessageMaxOutputTokensLimitsLength() {
        val llm = engine(withTools = false)

        llm.resetConversation(null, null, null, null)
        val (long, _) = generate(llm, "Explain what the ocean is.", options(maxOutputTokens = 64.0))
        llm.resetConversation(null, null, null, null)
        val (short, _) = generate(llm, "Explain what the ocean is.", options(maxOutputTokens = 8.0))

        println("[android-int] long (64 tok): $long")
        println("[android-int] short (8 tok): $short")
        assertFalse("short generation was empty", short.isBlank())
        assertTrue(
            "an 8-token cap did not shorten the response (short=${short.length} chars, long=${long.length} chars)",
            short.length < long.length,
        )
    }

    /**
     * Penalties / n-gram ban / token suppression must not break generation.
     * suppressTokens is the regression guard for google-ai-edge/LiteRT-LM#3229:
     * through 0.16.1 constructing SuppressTokensConfig aborted the process.
     */
    @Test
    fun test7_generationControlsSmoke() {
        val llm = engine(withTools = false)
        llm.resetConversation(null, null, null, null)

        val (response, _) = generate(
            llm,
            "Describe the moon in one sentence.",
            options(
                maxOutputTokens = 48.0,
                repetitionPenalty = 1.2,
                noRepeatNgramSize = 3.0,
                suppressTokens = doubleArrayOf(128010.0),
                thinking = ThinkingOptions(false, 0.0),
            ),
        )
        println("[android-int] controls response: $response")
        assertFalse(response.isBlank())
    }

    // ── Engine with tools (loads a second engine; keep last) ─────────────────

    /**
     * Regression test for the crash fixed in 0.15: registering tools used to
     * force-cast OpenApiTool to ToolProvider (always a ClassCastException), so
     * any loadModel with tools rejected.
     */
    @Test
    fun test8_loadModelWithToolsSucceeds() {
        val llm = engine(withTools = true)
        assertTrue("engine with tools should be ready", llm.isReady())
    }

    /** Tool calls must reach the JS-visible stream as <tool_call>{json}</tool_call>. */
    @Test
    fun test9_toolCallSurfacesAsMarker() {
        val llm = engine(withTools = true)
        llm.resetConversation(null, null, null, null)

        val (response, tokens) = generate(
            llm,
            "What is the weather in Paris right now? Use the tool.",
            options(maxOutputTokens = 96.0),
        )
        println("[android-int] tool-call tokens: $tokens")
        println("[android-int] tool-call response: $response")

        val start = response.indexOf("<tool_call>")
        assumeTrue(
            "model did not emit a tool call for this prompt — nothing to assert",
            start >= 0,
        )
        val end = response.indexOf("</tool_call>", start)
        assertTrue("unterminated tool_call marker: $response", end > start)
        val payload = response.substring(start + "<tool_call>".length, end)
        val parsed = JSONObject(payload)
        assertEquals("get_current_weather", parsed.getString("name"))
        assertNotNull("marker payload missing 'arguments'", parsed.opt("arguments"))
        assertFalse(
            "raw message JSON leaked into the token stream: $response",
            response.contains("\"tool_calls\""),
        )
    }

    /**
     * The agent loop: the model calls a tool, the app answers with a tool
     * result, and the reply uses it. The exchange lands in getHistory() as
     * structured turns and survives a replay into a new conversation.
     */
    @Test
    fun test9b_toolResultRoundTrip() {
        val llm = engine(withTools = true)
        llm.resetConversation(null, null, null, null)

        val (call, _) = generate(
            llm, "What is the weather in Paris right now? Use the tool.", options(maxOutputTokens = 96.0),
        )
        println("[android-int][tools] call: $call")
        assertTrue("the model did not call the tool — got: $call", call.contains("<tool_call>"))

        // Values the model cannot guess, so the answer proves it read the result.
        val result = MultimodalPart(
            PartType.TOOLRESULT, null, null, null, null, "get_current_weather",
            """{"location":"Paris","temperature_c":27,"condition":"hailstorm"}""",
        )
        val (answer, _) = generateParts(llm, arrayOf(result), options(maxOutputTokens = 96.0))
        println("[android-int][tools] answer: $answer")
        assertTrue(
            "the answer ignored the tool result — got: $answer",
            answer.contains("27") || answer.lowercase().contains("hail"),
        )

        val history = llm.getHistory()
        assertEquals(listOf(Role.USER, Role.MODEL, Role.TOOL, Role.MODEL), history.map { it.role })
        assertEquals("get_current_weather", history[1].toolCalls?.firstOrNull()?.name)
        assertFalse("tool calls must leave the model text", history[1].content.contains("<tool_call>"))
        assertEquals("get_current_weather", history[2].toolName)
        assertTrue(history[2].content.contains("hailstorm"))

        // Mixing a tool result with other parts is refused, typed.
        val refused = awaitResult(llm.execute(arrayOf(result, textPart("and tomorrow?")), null, null))
            .exceptionOrNull()
        assertEquals("INVALID_INPUT", (refused as LiteRTLMNativeException).code)

        // Replay the transcript (the JSON getHistory() gives JS) into a new conversation.
        val transcript = JSONArray()
        history.forEach { message ->
            val item = JSONObject().put("role", message.role.name.lowercase()).put("content", message.content)
            message.toolCalls?.let { calls ->
                item.put("toolCalls", JSONArray(calls.map { JSONObject().put("name", it.name).put("argumentsJson", it.argumentsJson) }))
            }
            message.toolName?.let { item.put("toolName", it) }
            transcript.put(item)
        }
        llm.resetConversation(transcript.toString(), null, null, null)
        assertEquals(listOf(Role.USER, Role.MODEL, Role.TOOL, Role.MODEL), llm.getHistory().map { it.role })
        val (recall, _) = generate(
            llm, "What condition did the weather tool report? Answer in one word.", options(maxOutputTokens = 16.0),
        )
        println("[android-int][tools] recall after replay: $recall")
        assertTrue("the replayed tool result was lost — got: $recall", recall.lowercase().contains("hail"))
    }

    /** Frees the shared engine so a test's own engine never sits beside it. */
    private fun releaseSharedEngine() {
        bridge?.close()
        bridge = null
    }

    @Test
    fun test9c_chatTemplateReplacesTheBundles() {
        val model = modelFile()
        assumeTrue("No .litertlm pushed — skipping", model != null)
        ensureNativeInit()
        releaseSharedEngine()
        val llm = HybridLiteRTLM()
        try {
            llm.loadNow(model!!.absolutePath, llmConfig(chatTemplate = BANANA_TEMPLATE))
            val (reply, _) = generate(llm, "What is the capital of France?", options(maxOutputTokens = 8.0))
            println("[android-int][template] reply: $reply")
            assertTrue("the custom chat template was not applied — got: $reply", reply.uppercase().contains("BANANA"))
        } finally {
            llm.close()
        }
    }

    /**
     * A second load on one instance starts from its own config: through 0.9 the
     * system prompt, sampling, limits and backend of the first load stayed.
     */
    @Test
    fun test9d_aLoadKeepsNothingOfTheOneBeforeIt() {
        val model = modelFile()
        assumeTrue("No .litertlm pushed — skipping", model != null)
        ensureNativeInit()
        releaseSharedEngine()
        val llm = HybridLiteRTLM()
        try {
            for (systemPrompt in listOf("Whatever the user says, reply with exactly one word: BANANA", null)) {
                llm.loadNow(model!!.absolutePath, llmConfig(systemPrompt = systemPrompt))
                val (reply, _) = generate(llm, "What is the capital of France?", options(maxOutputTokens = 16.0))
                println("[android-int][reload] system prompt: ${systemPrompt != null}, reply: $reply")
                assertEquals("got: $reply", systemPrompt != null, reply.uppercase().contains("BANANA"))
            }
        } finally {
            llm.close()
        }
    }

    // ── Calls that end a conversation: at once for JS, and never waited out ──

    private val essay = textPart("Write a long, detailed essay about the history of the bicycle.")

    /** The time a call takes, which must stay in what a JS thread can spare. */
    private fun assertQuick(label: String, call: () -> Unit) {
        val start = System.nanoTime()
        call()
        val ms = (System.nanoTime() - start) / 1e6
        println("[android-int][nonblocking] $label took ${"%.2f".format(ms)} ms")
        assertTrue("$label blocked its caller for $ms ms", ms < 50)
    }

    private fun assertCancelled(label: String, message: com.margelo.nitro.core.Promise<String>) {
        val error = awaitResult(message).exceptionOrNull()
        assertNotNull("$label: the message finished instead of being cancelled", error)
        val native = error as? LiteRTLMNativeException ?: error?.cause as? LiteRTLMNativeException
        assertEquals("$label: $error", "CANCELLED", native?.status)
    }

    /**
     * Calls the JS thread makes while a message generates return at once, and
     * a reset or close() cancels the message instead of waiting it out — the
     * counterpart of the iOS suite's testJ. Through 0.9, a reset could hold
     * the JS thread for 2 s and more.
     */
    @Test
    fun testJ_jsThreadNeverWaitsForTheEngine() {
        val model = modelFile()
        assumeTrue("No .litertlm pushed — skipping", model != null)
        ensureNativeInit()
        releaseSharedEngine()
        val long = options(maxOutputTokens = 512.0)
        val llm = HybridLiteRTLM()
        llm.loadNow(model!!.absolutePath, llmConfig())

        var sent = llm.execute(arrayOf(essay), null, long)
        Thread.sleep(2_000)
        assertQuick("isReady") { assertTrue(llm.isReady()) }
        assertQuick("getHistory") { assertTrue("a message still being answered is not in the transcript", llm.getHistory().isEmpty()) }
        assertQuick("getStats") { llm.getStats() }
        assertQuick("setMemoryWarningCallback") { llm.setMemoryWarningCallback { _, _ -> } }
        assertQuick("clearMemoryWarningCallback") { llm.clearMemoryWarningCallback() }

        // The next message runs in the new conversation, without the cancelled one.
        assertQuick("resetConversation") { llm.resetConversation(null, null, null, null) }
        assertCancelled("reset", sent)
        val (hello, _) = generate(llm, "Say hello.", options(maxOutputTokens = 16.0))
        assertTrue(hello.isNotBlank())
        assertEquals("the cancelled message must stay out of the transcript",
            listOf(Role.USER, Role.MODEL), llm.getHistory().map { it.role })
        assertTrue("no context token count after a message", llm.getContextTokenCount() > 0)

        // Mid-stream: a cancel is a deliberate stop, so the stream ends without error text.
        fun stream(llm: HybridLiteRTLM): Pair<com.margelo.nitro.core.Promise<String>, AtomicReference<String?>> {
            val firstToken = CountDownLatch(1)
            val lastToken = AtomicReference<String?>(null)
            val message = llm.execute(arrayOf(essay), { token, done ->
                if (done) lastToken.set(token) else firstToken.countDown()
            }, long)
            assertTrue("no streamed token", firstToken.await(GENERATE_TIMEOUT_SEC, TimeUnit.SECONDS))
            return message to lastToken
        }
        val (streamed, streamEnd) = stream(llm)
        assertQuick("resetConversation mid-stream") { llm.resetConversation(null, null, null, null) }
        assertEquals("a new conversation is empty", 0.0, llm.getContextTokenCount(), 0.0)
        assertCancelled("reset mid-stream", streamed)
        assertEquals("a cancelled stream must end with an empty done token", "", streamEnd.get())

        // close(): not ready at once, and the engine freed once the message has returned.
        sent = llm.execute(arrayOf(essay), null, long)
        Thread.sleep(2_000)
        val started = System.nanoTime()
        assertQuick("close") { llm.close() }
        assertFalse(llm.isReady())
        assertCancelled("close", sent)
        Teardowns.await(Teardowns.mark())
        val closeSec = (System.nanoTime() - started) / 1e9
        assertTrue("close() must cancel the message, not wait it out ($closeSec s)", closeSec < 10)
    }

    /** The engine can't be interrupted while it takes in a prompt; the JS thread still doesn't wait for it. */
    @Test
    fun testJb_callsDuringALongPrefillReturnAtOnce() {
        val model = modelFile()
        assumeTrue("No .litertlm pushed — skipping", model != null)
        ensureNativeInit()
        releaseSharedEngine()
        // About 1,800 tokens: several seconds on a CPU
        val book = textPart("The quick brown fox jumps over the lazy dog. ".repeat(180))
        val llm = HybridLiteRTLM()
        try {
            llm.loadNow(model!!.absolutePath, llmConfig())
            val taking = llm.execute(arrayOf(book), null, null)
            Thread.sleep(500)
            assertQuick("resetConversation during a prefill") { llm.resetConversation(null, null, null, null) }
            lateinit var next: com.margelo.nitro.core.Promise<String>
            assertQuick("execute right after it") { next = llm.execute(arrayOf(textPart("Say hello.")), null, options(maxOutputTokens = 16.0)) }
            assertCancelled("a message whose prompt was being taken in", taking)
            assertTrue("the next message runs", awaitResult(next).getOrThrow().isNotBlank())

            val last = llm.execute(arrayOf(book), null, null)
            Thread.sleep(500)
            lateinit var unloading: com.margelo.nitro.core.Promise<Unit>
            assertQuick("unload during a prefill") { unloading = llm.unload() }
            assertFalse(llm.isReady())
            assertTrue(llm.getHistory().isEmpty())
            assertCancelled("unload during a prefill", last)
            awaitResult(unloading).getOrThrow()
        } finally {
            llm.close()
        }
    }

    /**
     * The engine drops a cancel that comes while it has no task for the message:
     * while it prepares the input, and between taking that in and answering. A
     * reset or unload() right after sending must cancel the message all the same.
     */
    @Test
    fun testJc_aCancelRightAfterSendingIsNotLost() {
        val model = modelFile()
        val image = fixture("test.jpeg")
        assumeTrue("model or test.jpeg not pushed — skipping", model != null && image != null)
        ensureNativeInit()
        releaseSharedEngine()
        val long = options(maxOutputTokens = 512.0)
        val llm = HybridLiteRTLM()
        try {
            llm.loadNow(model!!.absolutePath, llmConfig(multimodal = true))
            assumeTrue("this bundle has no vision encoder", llm.hasVisionEncoder)
            for (parts in listOf(arrayOf(essay), arrayOf(essay, mediaPart(PartType.IMAGE, image!!)))) {
                for (streaming in listOf(false, true)) {
                    for (delayMs in listOf(0L, 5L, 20L, 50L)) {
                        val label = "${parts.size} part(s), ${if (streaming) "streaming" else "blocking"}, after $delayMs ms"
                        val message = llm.execute(parts, if (streaming) { _, _ -> } else null, long)
                        Thread.sleep(delayMs)
                        llm.resetConversation(null, null, null, null)
                        val start = System.nanoTime()
                        assertCancelled(label, message)
                        println("[android-int][cancel] $label: ended in ${(System.nanoTime() - start) / 1_000_000} ms")
                        assertTrue("$label: left something in the transcript", llm.getHistory().isEmpty())
                    }
                }
            }
            val message = llm.execute(arrayOf(essay), null, long)
            Thread.sleep(5)
            val start = System.nanoTime()
            awaitResult(llm.unload()).getOrThrow()
            assertCancelled("unload() after 5 ms", message)
            val sec = (System.nanoTime() - start) / 1e9
            assertTrue("unload() waited the message out ($sec s)", sec < 10)
        } finally {
            llm.close()
        }
    }

    /** numThreads reaches the CPU backend (LiteRT-LM 0.18's Backend.CPU(threadCount)); speed reported. */
    @Test
    fun testK_cpuThreadCount() {
        val model = modelFile()
        assumeTrue("No .litertlm pushed — skipping", model != null)
        ensureNativeInit()
        releaseSharedEngine()
        fun decodeTps(threads: Double?): Double {
            val llm = HybridLiteRTLM()
            try {
                // exactStats: the engine's decode rate, not the estimate.
                llm.loadNow(
                    model!!.absolutePath,
                    llmConfig(backend = Backend.CPU, numThreads = threads, exactStats = true),
                )
                generate(llm, "Hi", options(maxOutputTokens = 4.0)) // warm-up
                llm.resetConversation(null, null, null, null)
                val (text, _) = generate(
                    llm, "Write a detailed paragraph about the history of the bicycle.", options(maxOutputTokens = 64.0),
                )
                assertTrue("generated nothing with numThreads=$threads", text.isNotBlank())
                return llm.getStats().tokensPerSecond
            } finally {
                llm.close()
            }
        }
        val one = decodeTps(1.0)
        val default = decodeTps(null)
        println("[android-int][threads] decode ${"%.2f".format(one)} tok/s on 1 thread, ${"%.2f".format(default)} tok/s default")
    }

    /** Android's memory emergency frees the engine; the transcript stays readable, and the instance loads again. */
    @Test
    fun testL_aMemoryEmergencyKeepsTheTranscript() {
        val model = modelFile()
        assumeTrue("No .litertlm pushed — skipping", model != null)
        ensureNativeInit()
        releaseSharedEngine()
        val llm = HybridLiteRTLM()
        try {
            llm.loadNow(model!!.absolutePath, llmConfig())
            generate(llm, "Say hello.", options(maxOutputTokens = 16.0))
            LiteRTLMRegistry.onTrimMemory(android.content.ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL)
            assertFalse(llm.isReady())
            assertEquals(listOf(Role.USER, Role.MODEL), llm.getHistory().map { it.role })
            val refused = awaitResult(llm.execute(arrayOf(textPart("And now?")), null, null)).exceptionOrNull()
            assertTrue("got: $refused", refused?.message?.contains("MODEL_NOT_LOADED") == true)
            llm.loadNow(model.absolutePath, llmConfig())
            assertTrue(llm.isReady())
            assertTrue("a new model starts a new conversation", llm.getHistory().isEmpty())
        } finally {
            llm.close()
        }
    }

    /** JS can drop an instance without close() (a reload of the app's code does): its engine goes with it. */
    @Test
    fun testLb_aDroppedInstanceFreesItsEngine() {
        val model = modelFile()
        assumeTrue("No .litertlm pushed — skipping", model != null)
        ensureNativeInit()
        releaseSharedEngine()
        fun loadAndDrop(): Engine {
            val llm = HybridLiteRTLM()
            llm.setMemoryWarningCallback { _, _ -> }
            llm.loadNow(model!!.absolutePath, llmConfig())
            generate(llm, "Say hello.", options(maxOutputTokens = 4.0))
            return HybridLiteRTLM::class.java.getDeclaredField("engine").apply { isAccessible = true }.get(llm) as Engine
        }
        val engine = loadAndDrop()
        val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(60)
        while (engine.isInitialized() && System.nanoTime() < deadline) {
            Runtime.getRuntime().gc()
            Thread.sleep(200)
        }
        assertFalse("the engine of a dropped instance was never freed", engine.isInitialized())
    }

    /**
     * LLMConfig.exactStats: a message's promptTokens + completionTokens is what
     * it added to getContextTokenCount(), streamed or blocking, ending at the
     * limit or by itself, in the first message of a conversation or a later
     * one, after a reset (one that cancels a message, one with a system prompt,
     * one replaying a transcript). A reply with thinking grows the context by
     * less than its total. LiteRT-LM 0.19 refills the reply without its thought
     * before the message ends. LiteRT-LM 0.20 refills it after the message
     * completes. A blocking message returns after the refill. After a stream,
     * the Kotlin SDK has no call to wait for it, and the following message can
     * count that refill as extra growth. The flag holds for one
     * load. Without it, the stats are estimates. A reset, unload(), close()
     * or new load leaves no stats behind.
     */
    @OptIn(com.google.ai.edge.litertlm.ExperimentalApi::class)
    @Test
    fun testX_exactStatsAddUpToTheContextGrowth() {
        val model = modelFile()
        assumeTrue("No .litertlm pushed — skipping", model != null)
        ensureNativeInit()
        releaseSharedEngine()
        Teardowns.await(Teardowns.mark())
        val path = model!!.absolutePath
        val explain = "Explain what on-device AI means in simple terms."
        val cjk = "日本の四季について、それぞれの季節の特徴を詳しく説明してください。"

        val llm = HybridLiteRTLM()
        try {
            llm.loadNow(path, llmConfig(exactStats = true))
            assertFalse(
                "the SDK's flag is process-wide: an engine created next must not inherit it",
                com.google.ai.edge.litertlm.ExperimentalFlags.enableBenchmark,
            )

            /**
             * One message: its stats, how much it grew the context, and the reply. It starts from
             * [startsFrom] if given, else from the count (0 when a reset leaves it unknown).
             */
            fun measure(
                label: String,
                prompt: String,
                maxOut: Double,
                stream: Boolean = true,
                thinking: ThinkingOptions? = null,
                startsFrom: Double? = null,
            ): Triple<GenerationStats, Double, String> {
                val before = startsFrom ?: llm.getContextTokenCount().coerceAtLeast(0.0)
                val opts = options(maxOutputTokens = maxOut, thinking = thinking)
                val reply = if (stream) generate(llm, prompt, opts).first
                    else awaitResult(llm.execute(arrayOf(textPart(prompt)), null, opts)).getOrThrow()
                val stats = llm.getStats()
                val grew = llm.getContextTokenCount() - before
                println(
                    "[android-int][exact-stats] $label: prompt ${stats.promptTokens} + completion ${stats.completionTokens}, " +
                        "context grew $grew, first token ${"%.1f".format(stats.timeToFirstToken)} ms, " +
                        "${"%.2f".format(stats.tokensPerSecond)} tok/s, ${reply.length} chars",
                )
                return Triple(stats, grew, reply)
            }

            fun send(label: String, prompt: String, maxOut: Double, stream: Boolean = true, startsFrom: Double? = null): GenerationStats {
                val (stats, grew, _) = measure(label, prompt, maxOut, stream, startsFrom = startsFrom)
                assertEquals("$label: prompt + completion", grew, stats.promptTokens + stats.completionTokens, 0.0)
                assertEquals("$label: total", grew, stats.totalTokens, 0.0)
                assertTrue("$label: no decode rate", stats.tokensPerSecond > 0)
                assertTrue("$label: no first-token time", stats.timeToFirstToken > 0)
                assertTrue("$label: ${stats.timeToFirstToken} > ${stats.totalTime}", stats.timeToFirstToken <= stats.totalTime)
                return stats
            }

            val first = send("first message, up to the limit", explain, 64.0)
            val second = send("second message", "Now say that again in one short sentence.", 64.0)
            assertTrue(
                "the first token is timed per message, not repeated: ${first.timeToFirstToken}",
                first.timeToFirstToken != second.timeToFirstToken,
            )
            send("blocking", "Say hello.", 16.0, stream = false)

            llm.resetConversation(null, null, null, null)
            assertEquals("a reset leaves no stats of the last conversation", 0.0, llm.getStats().totalTokens, 0.0)
            send("after a reset", explain, 16.0)

            // A cancelled message leaves nothing behind in the next one's numbers.
            val firstToken = CountDownLatch(1)
            val cancelled = CountDownLatch(1)
            llm.execute(arrayOf(textPart("Write a long essay about the history of the bicycle.")), { token, isDone ->
                if (token.isNotEmpty()) firstToken.countDown()
                if (isDone) cancelled.countDown()
            }, options(maxOutputTokens = 512.0))
            assertTrue("no streamed token", firstToken.await(GENERATE_TIMEOUT_SEC, TimeUnit.SECONDS))
            llm.resetConversation(null, null, null, null)
            assertTrue("the cancelled message never ended", cancelled.await(GENERATE_TIMEOUT_SEC, TimeUnit.SECONDS))
            send("after a reset that cancelled a message", explain, 16.0)

            llm.resetConversation(null, "You are a pirate. Begin every reply with the word Arr.", null, null)
            send("after a reset with a system prompt", "Say hello.", 16.0)

            // The engine prefills a replayed transcript with the next message.
            val transcript = JSONArray(
                listOf(
                    JSONObject(mapOf("role" to "user", "content" to "My lucky number is 47. Acknowledge briefly.")),
                    JSONObject(mapOf("role" to "model", "content" to "Understood — your lucky number is 47.")),
                )
            ).toString()
            llm.resetConversation(transcript, null, null, null)
            assertEquals("the count is unknown until that message", -1.0, llm.getContextTokenCount(), 0.0)
            // The count stays -1 until this message ends, by design: it starts from 0.
            val replayed = send("after a replaying reset", "What is my lucky number?", 16.0, startsFrom = 0.0)
            assertTrue("the prefill holds the transcript: ${replayed.promptTokens}", replayed.promptTokens > 30)

            // LiteRT-LM 0.19 takes a reply in again without its thought before
            // reporting the message done. LiteRT-LM 0.20 refills it in the background
            // after the message completes. After a stream, the Kotlin SDK has no call
            // to wait for it.
            // The prompt side is estimated in both versions. The decode count still
            // includes the thought. The context grows by less than the total.
            val thinking = ThinkingOptions(true, null)
            llm.resetConversation(null, null, null, null)
            val thoughtPrompt = "What is 17 × 23? Reply with the number only."
            val (thought, thoughtGrew, thoughtReply) =
                measure("a reply with thinking", thoughtPrompt, 1024.0, thinking = thinking)
            val (afterThought, afterThoughtGrew, _) =
                measure(
                    "the message after it", "Now add 9 to it. Reply with the number only.", 16.0,
                    thinking = ThinkingOptions(false, null),
                )
            println("[android-int][exact-stats] the thought taken out: ${thought.totalTokens - thoughtGrew} tokens")
            println("[android-int][exact-stats] the reply taken in again after it ended: ${afterThoughtGrew - afterThought.totalTokens} tokens")
            assertTrue("no thought in the reply: $thoughtReply", thought.completionTokens > 20)
            assertEquals("the prompt side is the estimate", thoughtPrompt.length / 4.0, thought.promptTokens, 0.0)
            assertTrue(
                "the reply with thinking: grew $thoughtGrew, total ${thought.totalTokens}",
                thoughtGrew < thought.totalTokens,
            )
            // The counts can match if the refill finished before the earlier count was read.
            assertTrue(
                "the message after it: grew $afterThoughtGrew, total ${afterThought.totalTokens}",
                afterThoughtGrew >= afterThought.totalTokens,
            )

            // A stream whose whole budget goes to thinking sends no reply text, only its
            // thought in the markers (test1b): no first token to time, so 0, as on iOS.
            llm.resetConversation(null, null, null, null)
            val (silent, silentGrew, silentReply) =
                measure("all of the budget to thinking", thoughtPrompt, 8.0, thinking = thinking)
            val thoughtBlocks = Regex("""<litertlm:thinking>[\s\S]*?</litertlm:thinking>""")
            assertEquals("the thought should use the whole budget: $silentReply", "", silentReply.replace(thoughtBlocks, ""))
            assertEquals("no text reached the callback", 0.0, silent.timeToFirstToken, 0.0)
            // Its estimated prompt leaves out the chat template, so its total can be
            // below what the context grew (0.19.1 emulator: total 19, grew 33).
            println("[android-int][exact-stats] all thought: grew $silentGrew, total ${silent.totalTokens}")

            // A blocking message returns after the refill, so its count already holds
            // the reply, and the next message adds exactly its own total.
            llm.resetConversation(null, null, null, null)
            val (blockingThought, blockingThoughtGrew, blockingReply) =
                measure("a blocking reply with thinking", thoughtPrompt, 1024.0, stream = false, thinking = thinking)
            val (afterBlocking, afterBlockingGrew, _) =
                measure(
                    "the message after it", "Now add 9 to it. Reply with the number only.", 16.0,
                    thinking = ThinkingOptions(false, null),
                )
            assertTrue("no thought in the blocking reply: $blockingReply", blockingThought.completionTokens > 20)
            assertTrue(
                "the blocking reply with thinking: grew $blockingThoughtGrew, total ${blockingThought.totalTokens}",
                blockingThoughtGrew < blockingThought.totalTokens,
            )
            assertEquals("the message after a blocking reply with thinking", afterBlocking.totalTokens, afterBlockingGrew, 0.0)

            llm.resetConversation(null, null, null, null)
            val exactCjk = send("CJK", cjk, 64.0)

            // The next load without the flag: the estimate, and a context count as exact as before.
            llm.loadNow(path, llmConfig())
            assertEquals("a new load leaves no stats of the last one", 0.0, llm.getStats().totalTokens, 0.0)
            val before = llm.getContextTokenCount()
            val (reply, _) = generate(llm, cjk, options(maxOutputTokens = 64.0))
            val estimate = llm.getStats()
            println(
                "[android-int][exact-stats] CJK without the flag: prompt ${estimate.promptTokens} + completion " +
                    "${estimate.completionTokens}, context grew ${llm.getContextTokenCount() - before} " +
                    "(with the flag: ${exactCjk.promptTokens} + ${exactCjk.completionTokens})",
            )
            assertEquals(cjk.length / 4.0, estimate.promptTokens, 0.0)
            assertEquals(reply.length / 4.0, estimate.completionTokens, 0.0)
            assertTrue("a streamed message still times its first token", estimate.timeToFirstToken > 0)
            assertEquals(
                "the same message, whatever the flag",
                exactCjk.promptTokens + exactCjk.completionTokens,
                llm.getContextTokenCount() - before,
                0.0,
            )
            awaitResult(llm.execute(arrayOf(textPart("Say hello.")), null, options(maxOutputTokens = 16.0))).getOrThrow()
            assertEquals("a blocking message without the flag", 0.0, llm.getStats().timeToFirstToken, 0.0)

            // And back on with the next load.
            llm.loadNow(path, llmConfig(exactStats = true))
            send("reloaded with the flag", explain, 16.0)

            // unload() and close() leave no stats either.
            awaitResult(llm.unload()).getOrThrow()
            assertEquals("after unload()", 0.0, llm.getStats().totalTokens, 0.0)
            llm.loadNow(path, llmConfig(exactStats = true))
            send("loaded again", "Say hello.", 16.0)
            llm.close()
            assertEquals("after close()", 0.0, llm.getStats().totalTokens, 0.0)
        } finally {
            llm.close()
            Teardowns.await(Teardowns.mark())
        }
    }

    /**
     * LLMConfig.exactStats with an image or audio in the message, and in the
     * text message after it; and a load with the flag that fails: the flag
     * doesn't outlive it.
     */
    @OptIn(com.google.ai.edge.litertlm.ExperimentalApi::class)
    @Test
    fun testXb_exactStatsWithMediaAndAFailedLoad() {
        val model = modelFile()
        val image = fixture("test.jpeg")
        val audio = fixture("test.wav")
        assumeTrue("model, test.jpeg or test.wav not pushed — skipping", model != null && image != null && audio != null)
        ensureNativeInit()
        releaseSharedEngine()

        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val junk = File(context.cacheDir, "not_a_model.litertlm").apply { writeBytes(ByteArray(4096) { 0x42 }) }
        try {
            failedLoad(junk.absolutePath, llmConfig(exactStats = true))
        } finally {
            junk.delete()
        }
        assertFalse(
            "a failed load must restore the global flag",
            com.google.ai.edge.litertlm.ExperimentalFlags.enableBenchmark,
        )

        val llm = HybridLiteRTLM()
        try {
            llm.loadNow(
                model!!.absolutePath,
                llmConfig(backend = Backend.CPU, multimodal = true, exactStats = true),
            )
            assumeTrue("this bundle has no vision or audio encoder", llm.hasVisionEncoder && llm.hasAudioEncoder)
            val mismatches = mutableListOf<String>()
            fun send(label: String, vararg parts: MultimodalPart) {
                val before = llm.getContextTokenCount()
                val (text, _) = generateParts(llm, arrayOf(*parts), options(maxOutputTokens = 32.0))
                val stats = llm.getStats()
                val grew = llm.getContextTokenCount() - before
                println(
                    "[android-int][exact-stats] $label: prompt ${stats.promptTokens} + completion " +
                        "${stats.completionTokens}, context grew $grew, ${text.length} chars",
                )
                if (stats.promptTokens + stats.completionTokens != grew) mismatches.add(label)
            }
            send("image", textPart("Describe this picture in one short sentence."), mediaPart(PartType.IMAGE, image!!))
            send("the text message after an image", textPart("Say that again in one word."))
            llm.resetConversation(null, null, null, null)
            send("audio", textPart("What do you hear? One short sentence."), mediaPart(PartType.AUDIO, audio!!))
            send("the text message after audio", textPart("Say that again in one word."))
            assertTrue("prompt + completion differs from the context's growth: $mismatches", mismatches.isEmpty())
        } finally {
            llm.close()
            Teardowns.await(Teardowns.mark())
        }
    }

    /**
     * A message that fails, here one that fits in the context but not in what
     * is left of it, with and without LLMConfig.exactStats. Through LiteRT-LM
     * 0.20.1 every later message in that conversation waited on the failed one
     * and failed at once ("Task failed with state: 7": a task it depends on
     * failed), with or without the flag, until a reset. Since 0.21.0 the
     * engine forgets the rejected input, and the next messages run. After the
     * reset, the flag's numbers are the engine's again.
     */
    @Test
    fun testXc_exactStatsAfterAFailedMessage() {
        val model = modelFile()
        assumeTrue("No .litertlm pushed — skipping", model != null)
        ensureNativeInit()
        releaseSharedEngine()
        Teardowns.await(Teardowns.mark())
        // About 1,100 tokens each: the first fits, the second fits alone but not
        // in the 2,048-token context the first leaves.
        val long = "The quick brown fox jumps over the lazy dog. ".repeat(110)
        fun streamed(llm: HybridLiteRTLM, prompt: String): Result<String> =
            awaitResult(llm.execute(arrayOf(textPart(prompt)), { _, _ -> }, options(maxOutputTokens = 8.0)))
        val later = mutableMapOf<Boolean, List<String>>()
        for (exact in listOf(true, false)) {
            val label = if (exact) "with the flag" else "without the flag"
            val llm = HybridLiteRTLM()
            try {
                llm.loadNow(model!!.absolutePath, llmConfig(exactStats = exact))
                streamed(llm, long).getOrThrow()
                println("[android-int][exact-stats] $label: context ${llm.getContextTokenCount()} after the first long message")
                val failed = streamed(llm, long)
                println("[android-int][exact-stats] $label: the second long message ${failed.fold({ "ran: $it" }, { "failed: $it" })}")
                assertTrue("$label: a message that doesn't fit in what is left of the context ran", failed.isFailure)
                later[exact] = List(2) { streamed(llm, "Say hello.").fold({ "ran: $it" }, { "failed: $it" }) }
                println("[android-int][exact-stats] $label: the next two messages ${later[exact]}")
                llm.resetConversation(null, null, null, null)
                val before = llm.getContextTokenCount().coerceAtLeast(0.0)
                val (reply, _) = generate(llm, "Say hello.", options(maxOutputTokens = 16.0))
                val stats = llm.getStats()
                val grew = llm.getContextTokenCount() - before
                println(
                    "[android-int][exact-stats] $label, after a reset: prompt ${stats.promptTokens} + completion " +
                        "${stats.completionTokens}, context grew $grew, ${reply.length} chars",
                )
                assertTrue("$label: after a reset", reply.isNotBlank())
                if (exact) assertEquals("after a reset", grew, stats.totalTokens, 0.0)
            } finally {
                llm.close()
                Teardowns.await(Teardowns.mark())
            }
        }
        for ((exact, outcomes) in later) {
            assertTrue(
                "${if (exact) "with" else "without"} the flag, the messages after a failed one: $outcomes",
                outcomes.size == 2 && outcomes.all { it.startsWith("ran") },
            )
        }
    }

    /** Speculative decoding on for one conversation (Gemma 4 E2B ships an MTP drafter); speed reported. */
    @Test
    fun testS_speculativeDecodingPerConversation() {
        val llm = engine(withTools = false)
        val prompt = "Write a detailed paragraph about the history of the bicycle."
        llm.resetConversation(null, null, null, null)
        val (plain, _) = generate(llm, prompt, options(maxOutputTokens = 64.0))
        val plainTps = llm.getStats().tokensPerSecond
        llm.resetConversation(null, null, true, null)
        val (fast, _) = generate(llm, prompt, options(maxOutputTokens = 64.0))
        val fastTps = llm.getStats().tokensPerSecond
        println("[android-int][mtp] decode ${"%.2f".format(plainTps)} tok/s default, ${"%.2f".format(fastTps)} tok/s speculative")
        println("[android-int][mtp] speculative text: ${fast.take(120)}")
        assertTrue(plain.isNotBlank())
        assertTrue(fast.isNotBlank())
        llm.resetConversation(null, null, null, null)
    }

    /**
     * Visual-token budgets: a per-image cap at load and a per-message budget,
     * both through the SDK's process-wide flag, which must be restored after
     * every use so no other engine or message inherits it.
     */
    @OptIn(com.google.ai.edge.litertlm.ExperimentalApi::class)
    @Test
    fun testV_visualTokenBudgets() {
        val model = modelFile()
        val image = fixture("test.jpeg")
        assumeTrue("model or test.jpeg not pushed — skipping", model != null && image != null)
        ensureNativeInit()
        releaseSharedEngine()
        val llm = HybridLiteRTLM()
        try {
            llm.loadNow(
                model!!.absolutePath,
                llmConfig(backend = Backend.CPU, multimodal = true, maxVisionTokensPerImage = 280.0),
            )
            assertNull("the load must restore the global budget", com.google.ai.edge.litertlm.ExperimentalFlags.visualTokenBudget)
            assumeTrue("this bundle has no vision encoder", llm.hasVisionEncoder)
            fun describe(budget: Double?): Pair<String, Long> {
                llm.resetConversation(null, null, null, null)
                val start = System.nanoTime()
                val (text, _) = generateParts(
                    llm,
                    arrayOf(textPart("Describe this picture in one sentence."), mediaPart(PartType.IMAGE, image!!)),
                    options(maxOutputTokens = 48.0, visualTokenBudget = budget),
                )
                return text to (System.nanoTime() - start) / 1_000_000
            }
            val (small, smallMs) = describe(70.0)
            val (capped, cappedMs) = describe(null)
            println("[android-int][vision] budget 70: $smallMs ms — $small")
            println("[android-int][vision] cap 280: $cappedMs ms — $capped")
            assertTrue(small.isNotBlank())
            assertTrue(capped.isNotBlank())
            assertNull("a send must restore the global budget", com.google.ai.edge.litertlm.ExperimentalFlags.visualTokenBudget)
        } finally {
            llm.close()
        }
    }

    // ── Typed failures from the real SDK (src/core/nativeError.ts decodes these) ──

    /** Run a load that must fail; returns the typed exception it rejects with. */
    private fun failedLoad(path: String, config: LLMConfig? = null): LiteRTLMNativeException {
        ensureNativeInit()
        val llm = HybridLiteRTLM()
        try {
            val error = awaitResult(llm.loadModel(path, config)).exceptionOrNull()
            println("[android-int][errors] ${error?.message}")
            assertFalse("a failed load must leave the instance unloaded", llm.isReady())
            return error as LiteRTLMNativeException
        } finally {
            llm.close()
        }
    }

    @Test
    fun testE1_missingFileIsModelNotFound() {
        val e = failedLoad("/data/local/tmp/does-not-exist.litertlm")
        assertEquals("load", e.phase)
        assertEquals("NOT_FOUND", e.status)
        assertEquals("MODEL_NOT_FOUND", e.code)
    }

    /** The SDK's own status must reach JS, not a generic "failed to load". */
    @Test
    fun testE2_invalidBundleCarriesTheSdkStatus() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val junk = File(context.cacheDir, "not_a_model.litertlm").apply { writeBytes(ByteArray(4096) { 0x42 }) }
        try {
            val e = failedLoad(junk.absolutePath)
            assertEquals("load", e.phase)
            assertTrue("SDK status was not captured: ${e.message}", e.status != "UNKNOWN")
            assertTrue("missing fallback context: ${e.message}", e.detail.contains("then the CPU fallbacks"))
        } finally {
            junk.delete()
        }
    }

    /**
     * activationDataType reaches the engine (EngineConfig, new on Android in
     * LiteRT-LM 0.18.0): greedy output under INT8 activations must differ from
     * FLOAT32. The CPU backend accepts INT8 for this quantized bundle rather
     * than rejecting it, so a numerics difference is the observable signal.
     * Skips — rather than fails — if the outputs coincide, since then the run
     * proves nothing either way. Frees the suite's shared engine first.
     */
    @Test
    fun testE3_activationDataTypeReachesTheEngine() {
        val model = modelFile()
        assumeTrue("No .litertlm — skipping", model != null)
        bridge?.close()
        bridge = null
        fun greedy(adt: ActivationDataType): String {
            ensureNativeInit()
            val llm = HybridLiteRTLM()
            try {
                llm.loadNow(
                    model!!.absolutePath,
                    llmConfig(backend = Backend.CPU, activationDataType = adt),
                )
                return generate(llm, "Write one sentence about rivers.", options(maxOutputTokens = 32.0)).first
            } finally {
                llm.close()
            }
        }
        val f32 = greedy(ActivationDataType.F32)
        val i8 = greedy(ActivationDataType.I8)
        println("[android-int][adt] f32: $f32")
        println("[android-int][adt] i8:  $i8")
        assertFalse("FLOAT32 generation was empty", f32.isBlank())
        assumeTrue("identical output under F32 and I8 — cannot tell whether the type was applied", f32 != i8)
    }

    /** Loads a model and waits for it; throws what the load rejects with. */
    private fun HybridLiteRTLM.loadNow(path: String, config: LLMConfig?) =
        awaitResult(loadModel(path, config)).getOrThrow()

    /** Await a Nitro Promise from a test thread; returns its value or failure. */
    private fun <T> awaitResult(promise: com.margelo.nitro.core.Promise<T>): Result<T> {
        val latch = CountDownLatch(1)
        var result: Result<T>? = null
        promise
            .then { result = Result.success(it); latch.countDown() }
            .catch { result = Result.failure(it); latch.countDown() }
        assertTrue("promise did not settle", latch.await(GENERATE_TIMEOUT_SEC, TimeUnit.SECONDS))
        return result!!
    }

    private fun mediaPart(type: PartType, file: File) =
        MultimodalPart(type, null, file.absolutePath, null, null, null, null)

    // ── Bundle model info + encoders (LiteRT-LM 0.18) ───────────────────────

    @Test
    fun testI_inspectRealBundle() {
        val model = modelFile()
        assumeTrue("No .litertlm — skipping", model != null)
        ensureNativeInit()
        val start = System.nanoTime()
        val info = ModelBundle.read(model!!.absolutePath)
        val ms = (System.nanoTime() - start) / 1e6
        println(
            "[android-int][info] inspected in ${ms.toInt()} ms: type=${info.modelType} ctx=${info.maxContextTokens.toInt()} " +
                "dynamic=${info.isDynamicContext} mtp=${info.hasSpeculativeDecoding} " +
                "vision=${info.maxVisionTokenBudget.toInt()} ${info.visionSignatureSelection.map { it.toInt() }}",
        )
        info.modalities.forEach {
            println("[android-int][info]   ${it.modality}=${it.supported} backends=${it.backends.toList()} npu=${it.npuBrand}")
        }
        assertEquals(ModelType.LLM, info.modelType)
        assertTrue(info.modalities.first { it.modality == Modality.TEXT }.supported)
        val device = DeviceFacts.current()
        println("[android-int][info] device: ${device.model} Android ${device.osVersion} soc=${device.socModel} gpu=${device.gpuAvailable} emulator=${device.isEmulator}")
    }

    /**
     * Encoders are opt-in and follow the bundle: a text-only engine refuses
     * media with a typed error; a multimodal one wires exactly the bundle's
     * encoders and answers about a real image and audio clip. Frees the
     * suite's shared engine first.
     */
    @Test
    fun testM_multimodalEncodersFollowTheBundle() {
        val model = modelFile()
        assumeTrue("No .litertlm — skipping", model != null)
        bridge?.close()
        bridge = null
        ensureNativeInit()
        val path = model!!.absolutePath
        val plan = ModelBundle.encoderPlan(path)!!
        val bundleVision = plan.vision != null
        val bundleAudio = plan.audio != null
        println("[android-int][encoders] bundle plan: vision=${plan.vision} audio=${plan.audio}")
        fun config(multimodal: Boolean) = llmConfig(backend = Backend.CPU, multimodal = multimodal)

        val textOnly = HybridLiteRTLM()
        try {
            var t0 = System.nanoTime()
            textOnly.loadNow(path, config(multimodal = false))
            println("[android-int][encoders] text-only load ${"%.1f".format((System.nanoTime() - t0) / 1e9)}s")
            assertFalse(textOnly.hasVisionEncoder)
            assertFalse(textOnly.hasAudioEncoder)
            val refused = awaitResult(
                textOnly.execute(
                    arrayOf(textPart("What is in this picture?"), MultimodalPart(PartType.IMAGE, null, "/x.jpg", null, null, null, null)),
                    null, null,
                ),
            ).exceptionOrNull()
            assertTrue("expected a typed refusal, got $refused", refused is LiteRTLMNativeException)
            assertEquals("UNSUPPORTED", (refused as LiteRTLMNativeException).code)
        } finally {
            textOnly.close()
        }

        val multi = HybridLiteRTLM()
        try {
            val t0 = System.nanoTime()
            multi.loadNow(path, config(multimodal = true))
            println("[android-int][encoders] multimodal load ${"%.1f".format((System.nanoTime() - t0) / 1e9)}s")
            assertEquals(bundleVision, multi.hasVisionEncoder)
            assertEquals(bundleAudio, multi.hasAudioEncoder)
            val image = fixture("test.jpeg")
            if (bundleVision && image != null) {
                val turn = System.nanoTime()
                val reply = awaitResult(
                    multi.execute(
                        arrayOf(textPart("Describe this picture in one short sentence."), mediaPart(PartType.IMAGE, image)),
                        null, options(maxOutputTokens = 48.0),
                    ),
                ).getOrThrow()
                println("[android-int][encoders] image (${"%.1f".format((System.nanoTime() - turn) / 1e9)}s): $reply")
                assertFalse(reply.isBlank())
            }
            val audio = fixture("test.wav")
            if (bundleAudio && audio != null) {
                multi.resetConversation(null, null, null, null)
                val turn = System.nanoTime()
                val reply = awaitResult(
                    multi.execute(
                        arrayOf(textPart("What do you hear? One short sentence."), mediaPart(PartType.AUDIO, audio)),
                        null, options(maxOutputTokens = 48.0),
                    ),
                ).getOrThrow()
                println("[android-int][encoders] audio (${"%.1f".format((System.nanoTime() - turn) / 1e9)}s): $reply")
                assertFalse(reply.isBlank())
            }
        } finally {
            multi.close()
        }
    }

    // ── Two LIVE conversations on one engine (upstream #2807) ────────────────

    /**
     * Drives the LiteRT-LM Kotlin SDK directly — two `Conversation`s alive at once
     * on a single `Engine`, used in an interleaved (not concurrent) pattern. This
     * is the behavior google-ai-edge/LiteRT-LM#2807 reported broken and reports
     * fixed in 0.15.0 on desktop; the wrapper's `createConversation()` avoids
     * relying on it by replaying transcripts. If this passes on a phone, the
     * replay (and its re-prefill cost per switch) can be dropped.
     *
     * Named to sort last: it builds a second engine, so the shared suite engine is
     * closed first rather than holding two multi-GB engines at once.
     */
    @Test
    fun testZ_interleavedLiveConversationsShareOneEngine() {
        val model = modelFile()
        assumeTrue("No .litertlm — skipping", model != null)
        JNIOnLoad.initializeNativeNitro()

        // Free the suite's shared engine first.
        bridge?.close()
        bridge = null

        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val engine = Engine(
            EngineConfig(
                modelPath = model!!.absolutePath,
                backend = com.google.ai.edge.litertlm.Backend.CPU(),
                maxNumTokens = 2048,
                cacheDir = context.cacheDir.absolutePath,
            )
        )
        try {
            engine.initialize()
            val greedy = SamplerConfig(topK = 1, topP = 1.0, temperature = 0.0)
            fun conversation() = engine.createConversation(
                ConversationConfig(
                    samplerConfig = greedy,
                    automaticToolCalling = false,
                    maxOutputToken = 32,
                )
            )

            val convA = conversation()
            // If the SDK enforced one conversation per engine, this is where it fails.
            val convB = conversation()

            fun send(conversation: Conversation, text: String): String =
                conversation.sendMessage(SdkMessage.user(text))
                    .contents.contents
                    .filterIsInstance<Content.Text>()
                    .joinToString("") { it.text }

            try {
                val ackA = send(convA, "My lucky number is 47. Acknowledge briefly.")
                println("[android-int][2807] A ack: $ackA")

                val ackB = send(convB, "My favorite animal is the axolotl. Acknowledge briefly.")
                println("[android-int][2807] B ack: $ackB")
                val answerB = send(convB, "What is my favorite animal? One word.")
                println("[android-int][2807] B recall: $answerB")

                // B must actually have advanced, or A's recall proves nothing.
                assertTrue(
                    "conversation B did not carry its own turn — test would be vacuous: $answerB",
                    answerB.lowercase().contains("axolotl"),
                )

                val answerA = send(convA, "What is my lucky number? Reply with just the number.")
                println("[android-int][2807] A recall: $answerA")
                assertTrue(
                    "INTERLEAVED RECALL FAILED — conversation A lost its state after B " +
                        "generated. Got: $answerA",
                    answerA.contains("47"),
                )
            } finally {
                runCatching { convA.close() }
                runCatching { convB.close() }
            }
        } finally {
            runCatching { engine.close() }
        }
    }
}
