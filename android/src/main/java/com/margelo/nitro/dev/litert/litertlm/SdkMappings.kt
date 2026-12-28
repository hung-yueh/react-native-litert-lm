package com.margelo.nitro.dev.litert.litertlm

import com.google.ai.edge.litertlm.ActivationDataType as SdkActivationDataType
import com.google.ai.edge.litertlm.NoRepeatNgramConfig
import com.google.ai.edge.litertlm.RepetitionPenaltyConfig
import com.google.ai.edge.litertlm.ResponseFormat
import com.google.ai.edge.litertlm.SpeculativeDecodingConfig
import com.google.ai.edge.litertlm.SpeculativeDecodingMode as SdkSpeculativeDecodingMode
import com.google.ai.edge.litertlm.ThinkingConfig
import dev.litert.litertlm.LiteRTLMInitProvider

/**
 * The speculative-decoding mode a request asks for: the mode when set, else
 * the boolean (`true` is ON, `false` OFF), else null (the engine's default).
 */
internal fun speculativeDecodingModeOf(mode: SpeculativeDecodingMode?, enabled: Boolean?): SpeculativeDecodingMode? =
    mode ?: when (enabled) {
        true -> SpeculativeDecodingMode.ON
        false -> SpeculativeDecodingMode.OFF
        null -> null
    }

/** The SDK config for [mode]; null leaves the engine's (or engine-level) default. */
internal fun SpeculativeDecodingMode?.toSdkConfig(): SpeculativeDecodingConfig? = when (this) {
    null -> null
    SpeculativeDecodingMode.OFF -> SpeculativeDecodingConfig(SdkSpeculativeDecodingMode.OFF)
    SpeculativeDecodingMode.ON -> SpeculativeDecodingConfig(SdkSpeculativeDecodingMode.ON)
    SpeculativeDecodingMode.ADAPTIVE -> SpeculativeDecodingConfig(SdkSpeculativeDecodingMode.ADAPTIVE)
}

/**
 * Map the Nitro Backend to a fresh LiteRT-LM SDK backend (CPU with [cpuThreads]
 * when given). The NPU's vendor libraries are looked up among the app's own.
 */
internal fun Backend.toSdk(cpuThreads: Int? = null): com.google.ai.edge.litertlm.Backend = when (this) {
    Backend.GPU -> com.google.ai.edge.litertlm.Backend.GPU()
    Backend.NPU -> com.google.ai.edge.litertlm.Backend.NPU(
        LiteRTLMInitProvider.applicationContext?.applicationInfo?.nativeLibraryDir ?: "",
    )
    Backend.CPU -> com.google.ai.edge.litertlm.Backend.CPU(threadCount = cpuThreads)
}

/** Map the Nitro ActivationDataType to the LiteRT-LM SDK enum (same ordinal values). */
internal fun ActivationDataType.toSdk(): SdkActivationDataType = when (this) {
    ActivationDataType.F32 -> SdkActivationDataType.FLOAT32
    ActivationDataType.F16 -> SdkActivationDataType.FLOAT16
    ActivationDataType.I16 -> SdkActivationDataType.INT16
    ActivationDataType.I8 -> SdkActivationDataType.INT8
}

/** The engine's defaults: enabled, with an unlimited budget. */
internal fun ThinkingOptions.toSdkThinkingConfig(): ThinkingConfig =
    ThinkingConfig(
        enableThinking = enabled ?: true,
        thinkingTokenBudget = tokenBudget?.toInt() ?: -1,
    )

/** The format a message's reply must have. A schema wins over a regex, as on iOS. */
internal fun ExecuteOptions.toResponseFormat(): ResponseFormat? =
    responseSchema?.let { ResponseFormat.json(it) } ?: responseRegex?.let { ResponseFormat.regex(it) }

internal fun ExecuteOptions.toRepetitionPenaltyConfig(): RepetitionPenaltyConfig? =
    if (repetitionPenalty == null && presencePenalty == null && frequencyPenalty == null && penaltyWindowSize == null) {
        null
    } else {
        RepetitionPenaltyConfig(
            repetitionPenalty = repetitionPenalty?.toFloat(),
            presencePenalty = presencePenalty?.toFloat(),
            frequencyPenalty = frequencyPenalty?.toFloat(),
            windowSize = penaltyWindowSize?.toInt(),
        )
    }

internal fun ExecuteOptions.toNoRepeatNgramConfig(): NoRepeatNgramConfig? =
    if (noRepeatNgramSize == null && noRepeatNgramWindowSize == null) {
        null
    } else {
        NoRepeatNgramConfig(
            noRepeatNgramSize = noRepeatNgramSize?.toInt(),
            windowSize = noRepeatNgramWindowSize?.toInt(),
        )
    }
