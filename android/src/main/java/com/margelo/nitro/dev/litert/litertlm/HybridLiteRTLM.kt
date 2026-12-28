///
/// HybridLiteRTLM.kt
/// Kotlin implementation of LiteRTLM HybridObject using LiteRT-LM Android SDK.
///

package com.margelo.nitro.dev.litert.litertlm

import android.app.ActivityManager
import android.content.ComponentCallbacks2
import android.content.Context
import android.content.res.Configuration
import android.os.Debug
import android.util.Log
import androidx.annotation.Keep
import com.facebook.proguard.annotations.DoNotStrip
import com.google.ai.edge.litertlm.BenchmarkInfo
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.Conversation
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.ExperimentalApi
import com.google.ai.edge.litertlm.LoraConfig
import com.google.ai.edge.litertlm.OpenApiTool
import com.google.ai.edge.litertlm.ResponseFormat
import com.google.ai.edge.litertlm.SamplerConfig
import com.google.ai.edge.litertlm.SuppressTokensConfig
import com.google.ai.edge.litertlm.ToolProvider
import com.google.ai.edge.litertlm.tool
import com.margelo.nitro.core.Promise
import dev.litert.litertlm.LiteRTLMInitProvider
import org.json.JSONException
import org.json.JSONObject
import java.io.File
import java.lang.ref.WeakReference
import java.util.UUID
import kotlin.concurrent.thread

// Not to be confused with our generated Message type
typealias LiteRTMessage = com.google.ai.edge.litertlm.Message

/**
 * Kotlin implementation of LiteRTLM using the LiteRT-LM Android SDK.
 * This class bridges between React Native (via Nitro) and the Google LiteRT-LM Engine.
 *
 * Everything that uses the engine runs on [worker], in call order. A call that
 * ends a conversation (a reset, a load, unload(), close()) switches what JS
 * sees at once, cancels a message still generating and queues the rest, so no
 * call waits for the engine. The iOS class works the same way.
 */
@DoNotStrip
@Keep
class HybridLiteRTLM : HybridLiteRTLMSpec() {

    companion object {
        private const val TAG = "HybridLiteRTLM"
        private val MEDIA = setOf(PartType.IMAGE, PartType.AUDIO)

        /** getStats() with no message completed in the live conversation. */
        private val NO_STATS = GenerationStats(
            promptTokens = 0.0,
            completionTokens = 0.0,
            totalTokens = 0.0,
            timeToFirstToken = 0.0,
            totalTime = 0.0,
            tokensPerSecond = 0.0,
        )

        /**
         * Map a [ComponentCallbacks2] trim level to a JS-facing warning, or
         * null for events that carry no memory-pressure signal. Trim levels
         * are event codes, not a severity scale — TRIM_MEMORY_UI_HIDDEN (20)
         * fires on every screen lock / home press (issue #24).
         */
        internal fun classifyTrimLevel(level: Int): MemoryWarningLevel? = when (level) {
            ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL,
            ComponentCallbacks2.TRIM_MEMORY_COMPLETE -> MemoryWarningLevel.CRITICAL
            ComponentCallbacks2.TRIM_MEMORY_RUNNING_MODERATE,
            ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW,
            ComponentCallbacks2.TRIM_MEMORY_BACKGROUND,
            ComponentCallbacks2.TRIM_MEMORY_MODERATE -> MemoryWarningLevel.MODERATE
            else -> null
        }

        /** Process memory, shared with the embedder (one app, one memory budget). */
        internal fun processMemoryUsage(): MemoryUsage {
            // Native heap: allocated bytes from Debug APIs (most accurate for native allocations)
            val nativeHeapBytes = Debug.getNativeHeapAllocatedSize().toDouble()

            // Process RSS: read from /proc/self/status (VmRSS) in kB
            var residentBytes = 0.0
            try {
                java.io.File("/proc/self/status").forEachLine { line ->
                    if (line.startsWith("VmRSS:")) {
                        val kb = line.substringAfter("VmRSS:").trim().split("\\s+".toRegex())[0].toDoubleOrNull()
                        if (kb != null) {
                            residentBytes = kb * 1024.0
                        }
                        return@forEachLine
                    }
                }
            } catch (e: Exception) {
                Log.w(TAG, "Failed to read /proc/self/status: ${e.message}")
            }

            // Available memory and low-memory flag from ActivityManager
            var availableMemoryBytes = 0.0
            var isLowMemory = false
            try {
                val context = LiteRTLMInitProvider.applicationContext
                if (context != null) {
                    val activityManager = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
                    val memInfo = ActivityManager.MemoryInfo()
                    activityManager.getMemoryInfo(memInfo)
                    availableMemoryBytes = memInfo.availMem.toDouble()
                    isLowMemory = memInfo.lowMemory
                }
            } catch (e: Exception) {
                Log.w(TAG, "Failed to get ActivityManager memory info: ${e.message}")
            }

            return MemoryUsage(
                nativeHeapBytes = nativeHeapBytes,
                residentBytes = residentBytes,
                availableMemoryBytes = availableMemoryBytes,
                isLowMemory = isLowMemory
            )
        }

        /**
         * 0.7's default for `multimodal` when unset (on for Gemma 3n / Gemma 3
         * file names), now only for bundles whose metadata can't be read.
         * Deprecated — the JS layer warns; removed in 1.0.
         */
        internal fun legacyMultimodalHint(modelPath: String): Boolean {
            val name = modelPath.substringAfterLast("/").lowercase()
            return name.contains("3n") || name.contains("gemma3")
        }

        /** The SDK's settings for a conversation of a load with [config]. */
        internal fun conversationConfig(
            config: LLMConfig?,
            transcript: List<Message> = emptyList(),
            systemPromptOverride: String? = null,
            speculativeDecoding: SpeculativeDecodingMode? = null,
        ) = ConversationConfig(
            // Explicit sampler parameters: the GPU backend may fail silently without them.
            samplerConfig = SamplerConfig(
                topK = config?.topK?.toInt() ?: 40,
                topP = config?.topP ?: 0.95,
                temperature = config?.temperature ?: 0.7,
            ),
            systemInstruction = (systemPromptOverride ?: config?.systemPrompt)
                ?.let { Contents.of(Content.Text(it)) },
            // Seed with a prior transcript (multi-conversation switching); the
            // engine re-prefills these on the next message.
            // Tool exchanges replay as model tool calls and 'tool' responses.
            initialMessages = transcript.map { it.toSdkMessage() },
            tools = config?.tools.orEmpty().map { it.toSdkTool() },
            // The SDK defaults to auto-running tool calls against OpenApiTool.execute()
            // (a stub, see toSdkTool()). Tool execution belongs to the JS side —
            // surface the calls instead (see execute()).
            automaticToolCalling = false,
            loraConfig = if (config?.loraPath != null || config?.audioLoraPath != null) {
                LoraConfig(config.loraPath, config.audioLoraPath)
            } else {
                null
            },
            maxOutputToken = (config?.maxOutputTokens ?: config?.legacyMaxTokens)?.toInt() ?: 1024,
            // Initializes the LLGuidance constraint provider for per-call
            // responseFormat (structured output)
            enableResponseFormat = config?.enableStructuredOutput ?: false,
            thinkingConfig = config?.thinking?.toSdkThinkingConfig(),
            // Unset inherits the engine's mode; ON/ADAPTIVE load the drafter lazily.
            speculativeDecodingConfig = speculativeDecoding.toSdkConfig(),
            chatTemplate = config?.chatTemplate,
        )

        /** The deprecated `maxTokens` sets both limits, when neither newer field is set. */
        private val LLMConfig.legacyMaxTokens: Double?
            get() = maxTokens.takeIf { maxContextTokens == null && maxOutputTokens == null }

        /**
         * The SDK's tool() adapter requires a {name, description, parameters}
         * description JSON — parameters alone makes it throw.
         */
        private fun ToolDefinition.toSdkTool(): ToolProvider = tool(object : OpenApiTool {
            override fun getToolDescriptionJsonString(): String {
                val params = try {
                    JSONObject(parametersJson)
                } catch (e: JSONException) {
                    Log.e(TAG, "Tool '$name' has unparseable parametersJson — sending empty schema", e)
                    JSONObject()
                }
                return JSONObject()
                    .put("name", name)
                    .put("description", description)
                    .put("parameters", params)
                    .toString()
            }

            // Never invoked: automaticToolCalling is disabled.
            override fun execute(paramsJsonString: String): String = "{}"
        })

        @Deprecated("The library initializes itself; this will be removed in 1.0.")
        fun initialize() {
            try {
                // Call generated internal OnLoad to load the library
                LiteRTLMOnLoad.initializeNative()
            } catch (e: Throwable) {
                Log.e(TAG, "Failed to initialize LiteRTLM native library", e)
            }
        }
    }

    init {
        LiteRTLMRegistry.register(this)
    }

    private val worker = EngineWorker("litert-engine")

    // ── What JS sees: guarded by [state] ────────────────────────────────────

    /**
     * Held for moments only, so the JS thread can take it: cancelProcess(),
     * which doesn't wait, is the only engine call made under it.
     */
    private val state = Any()

    @Volatile
    private var isClosed = false

    /** A model is loaded and nothing has been called since that ends it. */
    private var ready = false

    /** Moves whenever the conversation ends; a message sent before that doesn't run, or is cancelled. */
    private var epoch = 0

    /** Moves whenever the model ends; a load that another call has overtaken isn't put in service. */
    private var lifecycle = 0

    /** The completed turns. Replaced, never changed, so a reader needs no copy. */
    private var history: List<Message> = emptyList()

    /** The last completed message's, zeros without one. */
    private var stats = NO_STATS

    /** Tokens in the conversation as of its last completed message, -1 when unknown. */
    private var contextTokens = -1.0

    /** The model of the latest loadModel(). */
    private var loadedModelPath: String? = null

    /** The conversation a message is running in, from just before it is sent until it has returned. */
    private var generating: Conversation? = null

    // ── The engine: used on [worker] only ───────────────────────────────────

    private var engine: Engine? = null

    /** The live conversation, or why the last reset couldn't create one. Null without a model. */
    private var conversation: Result<Conversation>? = null

    /** A message with a response format has run in [conversation]; see [conversationFor]. */
    private var constrained = false

    /**
     * The latest load's config. A setting it leaves out takes its default where
     * it is used, so no load inherits one from the load before it.
     */
    private var config: LLMConfig? = null

    /**
     * Encoders the live engine was created with; execute() rejects media parts
     * for a missing one with a typed error instead of an engine failure.
     */
    @Volatile
    internal var hasVisionEncoder = false
        private set
    @Volatile
    internal var hasAudioEncoder = false
        private set

    /** Size of the loaded model file in bytes (0 when unloaded). */
    @Volatile
    private var loadedModelSizeBytes = 0L

    override val memorySize: Long
        get() = loadedModelSizeBytes

    private val modelStore = HybridModelStore()

    // ── Calls that end the model or the conversation ────────────────────────

    /**
     * A conversation of [transcript], as JS sees it. The engine's follows on
     * [worker]; a message still generating is cancelled. Call with [state] held.
     */
    private fun startConversation(transcript: List<Message>, tokens: Double) {
        epoch++
        history = transcript
        stats = NO_STATS
        contextTokens = tokens
        cancelGeneration()
    }

    /** No model, as JS sees it. Call with [state] held, and queue what replaces or frees the engine. */
    private fun endModel(transcript: List<Message> = emptyList()) {
        lifecycle++
        ready = false
        loadedModelPath = null
        startConversation(transcript, tokens = -1.0)
    }

    /**
     * Cancels the message that is running, if any. The engine drops a cancel
     * that comes while it has no task for the message (it is still preparing
     * the input, or between taking that in and answering), so this repeats it
     * until the message has returned. Call with [state] held.
     */
    private fun cancelGeneration() {
        val target = generating ?: return
        thread(name = "litert-cancel", isDaemon = true) {
            while (synchronized(state) { (generating === target).also { if (it) target.cancelProcess() } }) {
                Thread.sleep(50)
            }
        }
    }

    override fun loadModel(modelPath: String, config: LLMConfig?): Promise<Unit> = synchronized(state) {
        endModel()
        loadedModelPath = modelPath
        val number = lifecycle
        val teardownsBefore = Teardowns.mark()
        worker.run { load(modelPath, config, number, teardownsBefore) }
    }

    /** Reports not-ready and cancels a message still generating at once; resolves once the engine is freed. */
    override fun unload(): Promise<Unit> = synchronized(state) {
        endModel()
        teardown()
    }

    /** Like [unload], for good. */
    override fun close() {
        clearMemoryWarningCallback()
        synchronized(state) {
            isClosed = true
            endModel()
            teardown()
        }
    }

    /**
     * Called by [LiteRTLMRegistry] on a genuine OS memory emergency. Frees the
     * engine but — unlike [close] — leaves the instance open, its transcript
     * readable and the memory-warning subscription registered, so the app can
     * recover with loadModel(). The app still observes the event: the registry's
     * component callback was registered at process start (before any JS could
     * call setMemoryWarningCallback), so the per-instance callback fires after
     * this release and reports the same trim event as CRITICAL.
     */
    internal fun releaseUnderMemoryPressure() {
        synchronized(state) {
            if (!ready) return
            Log.w(TAG, "Releasing engine under memory pressure (instance stays reloadable)")
            endModel(history)
            teardown()
        }
    }

    /**
     * Frees the engine once the work queued before this is done, then runs
     * [after]. A load called from now on, on any instance, waits for the
     * engine to be gone. Call with [state] held: a load of this instance that
     * came between the ticket and the queue would wait for itself.
     */
    private fun teardown(after: () -> Unit = {}): Promise<Unit> {
        val ticket = Teardowns.begin()
        return worker.run {
            freeEngine(ticket)
            after()
        }
    }

    private fun freeEngine(ticket: Long) = try {
        freeEngine()
    } finally {
        Teardowns.end(ticket)
    }

    /**
     * Frees the engine of an instance that JS dropped without close(), on a
     * thread of its own: Android 8 to 12 shuts a dropped thread pool down.
     */
    protected fun finalize() {
        clearMemoryWarningCallback()
        if (engine == null) return
        val ticket = Teardowns.begin()
        thread(name = "litert-finalize") { freeEngine(ticket) }
    }

    override fun resetConversation(
        historyJson: String?,
        systemPrompt: String?,
        speculativeDecoding: Boolean?,
        speculativeDecodingMode: SpeculativeDecodingMode?,
    ) {
        val transcript = parseTranscript(historyJson)
        val speculative = speculativeDecodingModeOf(speculativeDecodingMode, speculativeDecoding)
        val reset = synchronized(state) {
            // The engine takes a transcript in with the next message; what it holds is unknown until then.
            startConversation(transcript, if (ready && transcript.isEmpty()) 0.0 else -1.0)
            epoch
        }
        worker.run {
            if (synchronized(state) { epoch } == reset) replaceConversation(transcript, systemPrompt, speculative)
        }
    }

    // ── Engine work, on [worker] ────────────────────────────────────────────

    /**
     * The body of [loadModel]. A load that a later loadModel(), unload(),
     * deleteModel() or close() has overtaken puts no engine in service, and rejects.
     */
    private fun load(modelPath: String, config: LLMConfig?, number: Int, teardownsBefore: Long) {
        if (isClosed) {
            throw LiteRTLMNativeException(
                "load", "FAILED_PRECONDITION", "MODEL_NOT_LOADED",
                "This LiteRTLM instance is closed; create a new one with createLLM().",
            )
        }
        Log.i(TAG, "loadModel: $modelPath")
        freeEngine()
        // Another instance's engine may still be on its way out; don't hold both.
        Teardowns.await(teardownsBefore)
        this.config = config
        fun overtaken() = LiteRTLMNativeException(
            "load", "CANCELLED", "MODEL_NOT_LOADED",
            "$modelPath was not loaded: the model was unloaded or replaced meanwhile.",
        )
        // A missing file would otherwise burn through every engine
        // attempt below and surface as a generic creation failure.
        if (!File(modelPath).exists()) {
            throw LiteRTLMNativeException(
                "load", "NOT_FOUND", "MODEL_NOT_FOUND", "Model file not found: $modelPath",
            )
        }
        try {
            engine = createEngine(modelPath, config) { synchronized(state) { lifecycle != number } } ?: throw overtaken()
            replaceConversation()
            conversation!!.getOrThrow()
        } catch (e: Exception) {
            Log.e(TAG, "Failed to load model: ${e.message}", e)
            freeEngine()
            throw LiteRTLMNativeException.from("load", "Failed to load the model", e)
        }
        loadedModelSizeBytes = File(modelPath).length()
        synchronized(state) {
            // Overtaken while the engine was created: the call that did it frees the engine next.
            if (lifecycle != number) throw overtaken()
            ready = true
            // A reset called during the load may bring a transcript; its size is unknown.
            if (history.isEmpty()) contextTokens = 0.0
        }
    }

    /**
     * An engine for [modelPath] as configured, else a progressively more
     * conservative one on the CPU. Null once the load has been [overtaken].
     */
    private fun createEngine(modelPath: String, config: LLMConfig?, overtaken: () -> Boolean): Engine? {
        if (overtaken()) return null // before the bundle is read
        val backend = config?.backend ?: Backend.CPU
        // Only a warning: the fallbacks below handle it.
        if (backend == Backend.GPU && !GpuProbe.openCLAvailable()) {
            Log.w(TAG, "OpenCL library not found — GPU backend will likely fail, fallback chain will attempt CPU")
        }

        // Encoders come from the bundle's own metadata: with `multimodal` unset,
        // every encoder the bundle has loads, on the first backend the engine
        // lists for it that this device can run. `multimodal: false` keeps the
        // engine text-only. Only when the metadata is unreadable does 0.7's
        // choice apply (by file name; GPU vision, CPU audio); that fallback is
        // deprecated and goes in 1.0.
        val plan = ModelBundle.encoderPlan(modelPath)
        val wantEncoders = config?.multimodal ?: (plan != null || legacyMultimodalHint(modelPath))
        val vision = if (!wantEncoders) null else if (plan == null) Backend.GPU else plan.vision
        val audio = if (!wantEncoders) null else if (plan == null) Backend.CPU else plan.audio
        if (config?.multimodal == true && plan != null && vision == null && audio == null) {
            Log.w(TAG, "multimodal: true, but this bundle has no vision or audio encoder — loading text-only")
        }

        // Each distinct attempt once, and never with an encoder the caller
        // didn't ask for or the bundle lacks.
        val attempts = listOf(
            Attempt(backend, vision, audio),
            Attempt(Backend.CPU, vision, audio), // keep the encoders' backends
            Attempt(Backend.CPU, vision?.let { Backend.CPU }, audio?.let { Backend.CPU }), // all CPU
            Attempt(Backend.CPU, null, null), // text only
        ).distinct()
        var lastError: Exception? = null
        for (attempt in attempts) {
            if (overtaken()) return null
            // prefillChunkSize / loraRank / gpu.metalResidencySet /
            // singleThreadedExecution are iOS-only: the Kotlin SDK does not
            // expose them (see LLMConfig docs).
            val engineConfig = EngineConfig(
                modelPath = modelPath,
                backend = attempt.main.toSdk(config?.numThreads?.toInt()),
                visionBackend = attempt.vision?.toSdk(),
                audioBackend = attempt.audio?.toSdk(),
                maxNumTokens = (config?.maxContextTokens ?: config?.legacyMaxTokens)?.toInt() ?: 4096,
                cacheDir = LiteRTLMInitProvider.applicationContext?.cacheDir?.absolutePath,
                activationDataType = config?.activationDataType?.toSdk(),
                speculativeDecodingConfig = speculativeDecodingModeOf(
                    config?.speculativeDecodingMode, config?.enableSpeculativeDecoding,
                ).toSdkConfig(),
            )
            try {
                val created = EngineFlags.forEngine(
                    maxVisionTokensPerImage = config?.maxVisionTokensPerImage?.toInt(),
                    benchmark = config?.exactStats ?: false,
                ) { Engine(engineConfig).also { it.initialize() } }
                Log.i(TAG, "Engine created: $attempt")
                hasVisionEncoder = attempt.vision != null
                hasAudioEncoder = attempt.audio != null
                return created
            } catch (e: Exception) {
                Log.w(TAG, "Engine creation failed: $attempt: ${e.message}")
                lastError = e
            }
        }
        // The last attempt is the most permissive: if even CPU text-only
        // failed, its reason is the real one.
        throw LiteRTLMNativeException.from(
            "load",
            "Failed to create the engine — tried ${backend.name.lowercase()}, then the CPU fallbacks",
            lastError!!,
        )
    }

    /** Puts a new conversation in place of the live one; does nothing without a model. */
    private fun replaceConversation(
        transcript: List<Message> = emptyList(),
        systemPrompt: String? = null,
        speculativeDecoding: SpeculativeDecodingMode? = null,
    ) {
        val engine = engine ?: return
        conversation?.onSuccess(::discard)
        conversation = runCatching {
            engine.createConversation(conversationConfig(config, transcript, systemPrompt, speculativeDecoding))
        }
        constrained = false
    }

    /**
     * Closes a conversation. close() waits for the engine's tasks, and one can
     * outlive its message (since 0.20 the engine takes a reply in again without
     * its thought after the message has ended): cancel it first.
     */
    private fun discard(conversation: Conversation) {
        try {
            conversation.cancelProcess()
            conversation.close()
        } catch (e: Exception) {
            Log.w(TAG, "Failed to close a conversation: ${e.message}")
        }
    }

    private fun freeEngine() {
        conversation?.onSuccess(::discard)
        conversation = null
        try {
            engine?.close()
        } catch (e: Exception) {
            Log.e(TAG, "Failed to close the engine", e)
        }
        engine = null
        hasVisionEncoder = false
        hasAudioEncoder = false
        loadedModelSizeBytes = 0L
    }

    /**
     * The conversation to send a message with this [format] in. The engine
     * keeps a message's response format for every later message that has none
     * (as of 0.21); a clone goes on from the same state without it.
     */
    private fun conversationFor(format: ResponseFormat?, sentIn: Int): Conversation {
        val live = conversation ?: run {
            // Without a model because the load it was sent during was overtaken, say
            synchronized(state) { requireCurrent(sentIn) }
            throw LiteRTLMNativeException(
                "execute", "FAILED_PRECONDITION", "MODEL_NOT_LOADED", "No model loaded. Call loadModel() first.",
            )
        }
        var current = live.getOrElse {
            throw LiteRTLMNativeException.from("load", "Failed to create the conversation", it)
        }
        if (constrained && format == null) {
            val clone = current.clone()
            conversation = Result.success(clone)
            discard(current)
            current = clone
        }
        constrained = format != null
        return current
    }

    // ── Messages ────────────────────────────────────────────────────────────

    /** A [MultimodalPart] with its bytes copied: a JS buffer is ours only during the call. */
    private class InputPart(part: MultimodalPart) {
        val type = part.type
        val text = part.text
        val path = part.path
        val bytes = when (part.type) {
            PartType.IMAGE -> part.imageBuffer
            PartType.AUDIO -> part.audioBuffer
            else -> null
        }?.toByteArray()
        val name = part.name
        val responseJson = part.responseJson
    }

    /** What a message's parts make: the engine's message, and the turns it adds to the transcript. */
    private class Input(val message: LiteRTMessage, val turns: List<Message>)

    override fun execute(
        parts: Array<MultimodalPart>,
        onToken: ((token: String, done: Boolean) -> Unit)?,
        options: ExecuteOptions?,
    ): Promise<String> {
        val input = parts.map { InputPart(it) }
        // The conversation this message belongs to
        val sentIn = synchronized(state) { epoch }
        return worker.run { generate(input, onToken, options, sentIn) }
    }

    private fun generate(
        parts: List<InputPart>,
        onToken: ((String, Boolean) -> Unit)?,
        options: ExecuteOptions?,
        sentIn: Int,
    ): String {
        val tempFiles = mutableListOf<File>()
        try {
            val format = options?.toResponseFormat()
            requireValid(parts, format)
            val conversation = conversationFor(format, sentIn)
            requireEncoders(parts)
            val input = inputOf(parts, tempFiles)
            val listener = onToken?.let {
                StreamingCallbackListener({ engineStats(conversation) }) { token -> it(token, false) }
            }
            val startTime = System.nanoTime()
            val reply = try {
                // The SDK's visual-token budget is process-wide: a message with
                // images (or a budget) sends under the flag lock, so no other
                // instance's budget applies to it.
                val budget = options?.visualTokenBudget?.toInt()
                val send = { send(conversation, input.message, options, format, sentIn, listener) }
                val message = if (budget != null || parts.any { it.type == PartType.IMAGE }) {
                    EngineFlags.forSend(budget, send)
                } else {
                    send()
                }
                message?.let(Reply::of) ?: listener!!.await()
            } catch (e: Exception) {
                val failure = LiteRTLMNativeException.from("execute", "Inference failed", e)
                // A cancel is a deliberate stop, not a failure to show in the text
                onToken?.invoke(if (failure.status == "CANCELLED") "" else "Error: ${e.message}", true)
                throw failure
            }
            val elapsedMs = (System.nanoTime() - startTime) / 1e6

            // Tool calls move out of the text into structured toolCalls.
            val (text, calls) = splitToolCallMarkers(reply.text)
            val turn = Message(Role.MODEL, text, calls.takeIf { it.isNotEmpty() }?.toTypedArray(), null)
            val messageStats = generationStats(
                if (listener != null) listener.stats else engineStats(conversation), input.turns.joinToString(" ") { it.content }, reply.text, elapsedMs,
                reply.firstTokenMs, refilled = reply.thought,
            )
            val tokens = tokenCount(conversation)
            synchronized(state) {
                // Not once a reset, load, unload() or close() has ended the conversation
                if (epoch == sentIn) {
                    history = history + input.turns + turn
                    stats = messageStats
                    contextTokens = tokens
                }
            }
            onToken?.invoke("", true)
            return reply.text
        } catch (e: Exception) {
            throw LiteRTLMNativeException.from("execute", "Inference failed", e)
        } finally {
            synchronized(state) { generating = null }
            tempFiles.forEach { it.delete() }
        }
    }

    /**
     * Sends a message. Without a [listener] this returns the whole reply; with
     * one it returns null as soon as the engine has the message, and the
     * listener gets the reply. From here on [cancelGeneration] cancels it.
     */
    private fun send(
        conversation: Conversation,
        message: LiteRTMessage,
        options: ExecuteOptions?,
        format: ResponseFormat?,
        sentIn: Int,
        listener: StreamingCallbackListener?,
    ): LiteRTMessage? {
        val repetitionPenalty = options?.toRepetitionPenaltyConfig()
        val noRepeatNgram = options?.toNoRepeatNgramConfig()
        val suppressTokens = options?.suppressTokens?.let { ids -> SuppressTokensConfig(ids.map { it.toInt() }) }
        val maxOutputTokens = options?.maxOutputTokens?.toInt()
        val thinking = options?.thinking?.toSdkThinkingConfig()
        synchronized(state) {
            requireCurrent(sentIn)
            generating = conversation
        }
        if (listener == null) {
            return conversation.sendMessage(
                message = message,
                repetitionPenaltyConfig = repetitionPenalty,
                noRepeatNgramConfig = noRepeatNgram,
                suppressTokensConfig = suppressTokens,
                maxOutputToken = maxOutputTokens,
                thinkingConfig = thinking,
                responseFormat = format,
            )
        }
        conversation.sendMessageStream(
            message = message,
            callback = listener,
            repetitionPenaltyConfig = repetitionPenalty,
            noRepeatNgramConfig = noRepeatNgram,
            suppressTokensConfig = suppressTokens,
            maxOutputToken = maxOutputTokens,
            thinkingConfig = thinking,
            responseFormat = format,
        )
        return null
    }

    /** Refuses a message whose conversation has ended. Call with [state] held. */
    private fun requireCurrent(sentIn: Int) {
        if (epoch == sentIn) return
        throw LiteRTLMNativeException(
            "execute", "CANCELLED", "INFERENCE_CANCELLED",
            "The conversation was reset or the model unloaded before this message ran.",
        )
    }

    /** Refuses parts and options that can't make a message, before anything runs. */
    private fun requireValid(parts: List<InputPart>, format: ResponseFormat?) {
        // Without a model, that is what to report
        if (format != null && conversation != null && config?.enableStructuredOutput != true) {
            throw LiteRTLMNativeException(
                "execute", "FAILED_PRECONDITION", "INVALID_CONFIG",
                "responseSchema/responseRegex require enableStructuredOutput: true in the loadModel() config.",
            )
        }
        fun invalid(detail: String) = LiteRTLMNativeException("execute", "INVALID_ARGUMENT", "INVALID_INPUT", detail)
        // A tool-result message is a 'tool' turn: results only, each naming its tool.
        val toolResults = parts.filter { it.type == PartType.TOOLRESULT }
        if (toolResults.isNotEmpty() && toolResults.size != parts.size) {
            throw invalid("A message of tool results takes only toolResult parts; send any text in the next message.")
        }
        if (toolResults.any { it.name.isNullOrEmpty() }) {
            throw invalid("A toolResult part needs the name of the tool it answers.")
        }
        parts.firstOrNull { it.type in MEDIA && it.path == null && it.bytes == null }?.let { part ->
            throw invalid("${if (part.type == PartType.IMAGE) "Image" else "Audio"} part needs a path or a buffer")
        }
    }

    private fun requireEncoders(parts: List<InputPart>) {
        val missing = when {
            !hasVisionEncoder && parts.any { it.type == PartType.IMAGE } -> "vision"
            !hasAudioEncoder && parts.any { it.type == PartType.AUDIO } -> "audio"
            else -> return
        }
        throw LiteRTLMNativeException(
            "execute", "FAILED_PRECONDITION", "UNSUPPORTED",
            "This model was loaded without its $missing encoder. Pass multimodal: true to " +
                "loadModel() (inspectModel() shows whether the bundle has one).",
        )
    }

    /** Files made for the engine to read are added to [tempFiles], for the caller to delete. */
    private fun inputOf(parts: List<InputPart>, tempFiles: MutableList<File>): Input {
        // One tool turn per result in getHistory()
        val results = parts.filter { it.type == PartType.TOOLRESULT }.map { it.name!! to (it.responseJson ?: "null") }
        if (results.isNotEmpty()) {
            return Input(toolResultMessage(results), results.map { (name, json) -> Message(Role.TOOL, json, null, name) })
        }

        fun mediaFile(part: InputPart, label: String, extension: String): String {
            // Mirrors iOS validateMediaPath: a typed error instead of a decode failure later
            part.path?.let { path ->
                if (File(path).exists()) return path
                throw LiteRTLMNativeException("execute", "NOT_FOUND", "INVALID_INPUT", "$label file not found: $path")
            }
            val file = File(LiteRTLMInitProvider.applicationContext!!.cacheDir, "litert_buf_${UUID.randomUUID()}.$extension")
            tempFiles += file
            file.writeBytes(part.bytes!!)
            return file.path
        }

        val contents = mutableListOf<Content>()
        val text = mutableListOf<String>()
        for (part in parts) {
            when (part.type) {
                PartType.TEXT -> part.text?.let {
                    contents += Content.Text(it)
                    text += it
                }
                PartType.IMAGE -> {
                    val path = mediaFile(part, "Image", "jpg")
                    val enginePath = engineImage(path) ?: throw LiteRTLMNativeException(
                        "execute", "INVALID_ARGUMENT", "INVALID_INPUT", "Failed to decode image: $path",
                    )
                    if (enginePath != path) tempFiles += File(enginePath)
                    contents += Content.ImageFile(enginePath)
                    text += "[Image]"
                }
                PartType.AUDIO -> {
                    contents += Content.AudioFile(mediaFile(part, "Audio", "wav"))
                    text += "[Audio]"
                }
                PartType.TOOLRESULT -> Unit // a message of its own, above
            }
        }
        val turn = Message(Role.USER, text.joinToString(" ").trim(), null, null)
        return Input(LiteRTMessage.user(Contents.of(contents)), listOf(turn))
    }

    /**
     * The engine's numbers for the message that just finished in [conversation].
     * A streamed message reads them as it ends, on the engine's thread.
     * Null without LLMConfig.exactStats (an engine not in benchmark mode throws instead of
     * answering) or if the engine can't say: the message's stats are then estimated.
     */
    @OptIn(ExperimentalApi::class)
    private fun engineStats(conversation: Conversation): BenchmarkInfo? {
        if (config?.exactStats != true) return null
        return try {
            conversation.getBenchmarkInfo()
        } catch (e: Exception) {
            Log.w(TAG, "No engine stats for this message, estimating them: ${e.message}")
            null
        }
    }

    /** Tokens in [conversation], or -1 when the engine can't say. Waits for an engine task still running. */
    private fun tokenCount(conversation: Conversation): Double = try {
        conversation.getTokenCount().toDouble()
    } catch (e: Exception) {
        Log.w(TAG, "Failed to read the context token count: ${e.message}")
        -1.0
    }

    // ── Legacy inference: shapes mirror src/inferenceRouting.ts; JS createLLM routes via execute ──

    override fun sendMessage(message: String): Promise<String> =
        execute(arrayOf(MultimodalPartFactories.textPart(message)), null, null)

    override fun sendMessageAsync(message: String, onToken: (String, Boolean) -> Unit): Promise<Unit> =
        executeVoid(arrayOf(MultimodalPartFactories.textPart(message)), onToken)

    override fun sendMessageWithImage(message: String, imagePath: String): Promise<String> =
        execute(
            arrayOf(MultimodalPartFactories.textPart(message), MultimodalPartFactories.imagePart(imagePath)), null, null,
        )

    override fun sendMessageWithImageAsync(message: String, imagePath: String, onToken: (String, Boolean) -> Unit): Promise<Unit> =
        executeVoid(
            arrayOf(MultimodalPartFactories.textPart(message), MultimodalPartFactories.imagePart(imagePath)), onToken,
        )

    override fun sendMessageWithAudio(message: String, audioPath: String): Promise<String> =
        execute(
            arrayOf(MultimodalPartFactories.textPart(message), MultimodalPartFactories.audioPart(audioPath)), null, null,
        )

    override fun sendMessageWithAudioAsync(message: String, audioPath: String, onToken: (String, Boolean) -> Unit): Promise<Unit> =
        executeVoid(
            arrayOf(MultimodalPartFactories.textPart(message), MultimodalPartFactories.audioPart(audioPath)), onToken,
        )

    override fun sendMultimodalMessage(parts: Array<MultimodalPart>): Promise<String> = execute(parts, null, null)

    /** Streaming adapter for legacy `Promise<Unit>` APIs — all inference runs through [execute]. */
    private fun executeVoid(parts: Array<MultimodalPart>, onToken: (String, Boolean) -> Unit): Promise<Unit> {
        val done = Promise<Unit>()
        execute(parts, onToken, null).then { done.resolve(Unit) }.catch { done.reject(it) }
        return done
    }

    // ── What the instance reports ───────────────────────────────────────────

    override fun isReady(): Boolean = synchronized(state) { ready }

    override fun getHistory(): Array<Message> = synchronized(state) { history }.toTypedArray()

    override fun getStats(): GenerationStats = synchronized(state) { stats }

    override fun getContextTokenCount(): Double = synchronized(state) { contextTokens }

    override fun countTokens(text: String): Double = -1.0

    override fun getMemoryUsage(): MemoryUsage = processMemoryUsage()

    // ── Model files ─────────────────────────────────────────────────────────

    override fun downloadModel(url: String, fileName: String, onProgress: ((Double) -> Unit)?): Promise<String> =
        modelStore.downloadFile(url, fileName, "{}", "", onProgress ?: {})

    /** Deletes a downloaded model; the loaded one is unloaded first. */
    override fun deleteModel(fileName: String): Promise<Unit> = synchronized(state) {
        if (loadedModelPath?.substringAfterLast("/").equals(fileName, ignoreCase = true)) {
            endModel()
            teardown { modelStore.deleteFile(fileName) }
        } else {
            Promise.parallel { modelStore.deleteFile(fileName) }
        }
    }

    // ── Memory warnings ─────────────────────────────────────────────────────

    private val callbackLock = Any()
    @Volatile
    private var memoryWarningCallback: ((MemoryWarningLevel, MemoryUsage) -> Unit)? = null
    /** Registered on the application context, under [callbackLock]. */
    private var componentCallbacks: ComponentCallbacks2? = null

    override fun setMemoryWarningCallback(onWarning: (MemoryWarningLevel, MemoryUsage) -> Unit) {
        synchronized(callbackLock) {
            memoryWarningCallback = onWarning
            if (componentCallbacks != null) return
            val context = LiteRTLMInitProvider.applicationContext
            if (context == null) {
                Log.w(TAG, "setMemoryWarningCallback: no application context available")
                return
            }
            componentCallbacks = MemoryCallbacks(this).also(context::registerComponentCallbacks)
        }
    }

    override fun clearMemoryWarningCallback() {
        synchronized(callbackLock) {
            memoryWarningCallback = null
            componentCallbacks?.let { LiteRTLMInitProvider.applicationContext?.unregisterComponentCallbacks(it) }
            componentCallbacks = null
        }
    }

    /** The application context keeps this, so it must not keep the instance: JS may drop that without close(). */
    private class MemoryCallbacks(instance: HybridLiteRTLM) : ComponentCallbacks2 {
        private val instance = WeakReference(instance)

        override fun onTrimMemory(level: Int) {
            classifyTrimLevel(level)?.let(::warn)
        }

        override fun onConfigurationChanged(newConfig: Configuration) {}

        @Deprecated("Deprecated in ComponentCallbacks")
        override fun onLowMemory() = warn(MemoryWarningLevel.CRITICAL)

        private fun warn(level: MemoryWarningLevel) {
            val callback = instance.get()?.memoryWarningCallback ?: return
            try {
                callback(level, processMemoryUsage())
            } catch (e: Exception) {
                Log.w(TAG, "Memory warning callback failed: ${e.message}")
            }
        }
    }
}

/**
 * What getStats() reports for a finished message: the engine's last prefill and
 * decode turns when it has them (exactStats), else about 4 characters per token.
 * [streamedFirstTokenMs] is null for a blocking message, which has no first
 * token to time: that reports the last prefill's time, or 0 without the engine's numbers.
 *
 * [refilled]: the reply carried channel content (thinking). LiteRT-LM 0.19
 * prefills the reply again without its thought at the end of the same message.
 * LiteRT-LM 0.20 runs that refill after the message completes: a blocking
 * sendMessage returns after it, a stream's last callback can come before it.
 * The Kotlin SDK exposes only the last prefill turn and has no call to wait for
 * the refill after a stream.
 * The prompt side stays an estimate in both versions. The decode side still
 * comes from the engine.
 */
internal fun generationStats(
    engine: BenchmarkInfo?,
    prompt: String,
    response: String,
    elapsedMs: Double,
    streamedFirstTokenMs: Double? = null,
    refilled: Boolean = false,
): GenerationStats {
    val prefill = engine?.takeIf { !refilled }
    val promptTokens = prefill?.lastPrefillTokenCount?.toDouble() ?: (prompt.length / 4.0)
    val completionTokens = engine?.lastDecodeTokenCount?.toDouble() ?: (response.length / 4.0)
    val lastPrefillMs = prefill?.takeIf { it.lastPrefillTokensPerSecond > 0 }
        ?.let { it.lastPrefillTokenCount / it.lastPrefillTokensPerSecond * 1000.0 }
        ?: 0.0
    return GenerationStats(
        promptTokens = promptTokens,
        completionTokens = completionTokens,
        totalTokens = promptTokens + completionTokens,
        timeToFirstToken = streamedFirstTokenMs ?: lastPrefillMs,
        totalTime = elapsedMs,
        tokensPerSecond = engine?.lastDecodeTokensPerSecond
            ?: if (elapsedMs > 0) completionTokens / (elapsedMs / 1000.0) else 0.0,
    )
}

/**
 * Serialize SDK-parsed tool calls as `<tool_call>{"name":…,"arguments":{…}}</tool_call>`
 * markers — the shape `executeWithEvents()` documents and parses on the JS side.
 */
internal fun serializeToolCallMarkers(
    toolCalls: List<com.google.ai.edge.litertlm.ToolCall>?,
): String =
    toolCalls.orEmpty().joinToString("") { call ->
        val json = toolCallGson.toJson(mapOf("name" to call.name, "arguments" to call.arguments))
        "<tool_call>$json</tool_call>"
    }

/** One engine-creation attempt in loadModel()'s fallback chain. */
private data class Attempt(val main: Backend, val vision: Backend?, val audio: Backend?)
