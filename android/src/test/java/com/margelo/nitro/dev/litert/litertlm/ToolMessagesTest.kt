package com.margelo.nitro.dev.litert.litertlm

import com.google.gson.JsonParser
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import com.google.ai.edge.litertlm.ToolCall as SdkToolCall

@RunWith(RobolectricTestRunner::class)
class ToolMessagesTest {

    /** The SDK parses a call's arguments with Gson, so its numbers are Gson's LazilyParsedNumber. */
    private fun number(text: String): Number = JsonParser.parseString(text).asNumber

    private val call = SdkToolCall(
        "order",
        mapOf(
            "count" to number("3"),
            "price" to number("2.5"),
            "list" to listOf(number("1"), number("2")),
            "nested" to mapOf("n" to number("7")),
            "flag" to true,
            "none" to null,
            "text" to "a</tool_call>b",
        ),
    )

    private val arguments = JsonParser.parseString(
        """{"count":3,"price":2.5,"list":[1,2],"nested":{"n":7},"flag":true,"none":null,"text":"a</tool_call>b"}""",
    )

    @Test
    fun historyKeepsEveryArgument() {
        val nitro = listOf(call).toNitroToolCalls()!!.single()
        assertEquals("order", nitro.name)
        assertEquals(arguments, JsonParser.parseString(nitro.argumentsJson))
    }

    @Test
    fun markerKeepsEveryArgument() {
        val (text, calls) = splitToolCallMarkers(serializeToolCallMarkers(listOf(call)))
        assertEquals("", text)
        assertEquals("order", calls.single().name)
        assertEquals(arguments, JsonParser.parseString(calls.single().argumentsJson))
    }
}
