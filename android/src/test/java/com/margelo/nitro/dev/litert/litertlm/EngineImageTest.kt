package com.margelo.nitro.dev.litert.litertlm

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.ExifInterface
import dev.litert.litertlm.LiteRTLMInitProvider
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.RuntimeEnvironment
import org.robolectric.annotation.GraphicsMode
import java.io.File

/** What a picture becomes on its way to the engine, whose decoder reads JPEG, PNG, GIF and BMP. */
@RunWith(RobolectricTestRunner::class)
@GraphicsMode(GraphicsMode.Mode.NATIVE)
class EngineImageTest {
    @get:Rule
    val folder = TemporaryFolder()

    @Before
    fun setUp() {
        LiteRTLMInitProvider::class.java.getDeclaredField("applicationContext")
            .apply { isAccessible = true }
            .set(null, RuntimeEnvironment.getApplication())
    }

    private fun picture(
        width: Int,
        height: Int,
        format: Bitmap.CompressFormat = Bitmap.CompressFormat.JPEG,
        orientation: Int = 1,
    ): String {
        val file = folder.newFile()
        file.outputStream().use { Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888).compress(format, 90, it) }
        if (orientation > 1) {
            ExifInterface(file.path).apply { setAttribute(ExifInterface.TAG_ORIENTATION, "$orientation") }.saveAttributes()
        }
        return file.path
    }

    /** "<mime type> <width>x<height> <EXIF orientation>" */
    private fun describe(path: String): String {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(path, bounds)
        val orientation = ExifInterface(path).getAttributeInt(ExifInterface.TAG_ORIENTATION, 0)
        return "${bounds.outMimeType} ${bounds.outWidth}x${bounds.outHeight} $orientation"
    }

    @Test
    fun aSmallPictureTheEngineReadsGoesInAsItIs() {
        for (path in listOf(picture(512, 256), picture(1024, 768, orientation = 6), picture(64, 64, Bitmap.CompressFormat.PNG))) {
            assertEquals(path, engineImage(path))
        }
    }

    @Test
    fun aLargePictureIsShrunk() {
        assertEquals("image/jpeg 1024x512 0", describe(engineImage(picture(2048, 1024))!!))
        assertEquals("image/jpeg 1024x512 0", describe(engineImage(picture(6000, 3000))!!))
    }

    @Test
    fun aShrunkPictureKeepsItsRotation() {
        for (orientation in 2..8) {
            assertEquals("image/jpeg 1024x682 $orientation", describe(engineImage(picture(3000, 2000, orientation = orientation))!!))
        }
    }

    @Suppress("DEPRECATION") // WEBP: its successors need Android 11
    @Test
    fun aFormatTheEngineCannotReadBecomesAJpeg() {
        val webp = picture(300, 200, Bitmap.CompressFormat.WEBP)
        assertEquals("image/jpeg 300x200 0", describe(engineImage(webp)!!))

        val embedded = folder.newFile().apply { writeBytes(engineImage(File(webp).readBytes())) }
        assertEquals("image/jpeg 300x200 0", describe(embedded.path))
    }

    @Test
    fun theEmbedderGetsAPictureTheEngineReadsByteForByte() {
        for (path in listOf(picture(2048, 1024, orientation = 6), picture(64, 64, Bitmap.CompressFormat.PNG))) {
            val bytes = File(path).readBytes()
            assertArrayEquals(bytes, engineImage(bytes))
        }
    }

    @Test
    fun whatIsNoPictureIsLeftToTheEngine() {
        val text = "not a picture".toByteArray()
        assertArrayEquals(text, engineImage(text))
        assertNull(engineImage(folder.newFile().apply { writeBytes(text) }.path))
    }

    @Test
    fun noCopyIsLeftBehindForTheEmbedder() {
        val cache = RuntimeEnvironment.getApplication().cacheDir
        val before = cache.list()!!.toSet()
        @Suppress("DEPRECATION")
        engineImage(File(picture(300, 200, Bitmap.CompressFormat.WEBP)).readBytes())
        assertEquals(before, cache.list()!!.toSet())
    }
}
