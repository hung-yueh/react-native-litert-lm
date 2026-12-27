package com.margelo.nitro.dev.litert.litertlm

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.ExifInterface
import dev.litert.litertlm.LiteRTLMInitProvider
import java.io.File
import java.util.UUID

/** What LiteRT-LM's image decoder reads (as of 0.21). HEIC, WebP and AVIF, which pickers hand out too, fail there. */
private val ENGINE_FORMATS = setOf("image/jpeg", "image/png", "image/gif", "image/bmp")

private fun cacheFile() = File(LiteRTLMInitProvider.applicationContext!!.cacheDir, "litert_image_${UUID.randomUUID()}.jpg")

/**
 * The picture at [path] as the engine can take it: [path] itself when the
 * engine reads its format and it is no larger than [maxDimension], else a JPEG
 * copy, which the caller deletes. Null when Android can't decode it.
 *
 * The cap keeps memory down: the engine decodes a picture whole before it
 * scales it to the model's input.
 */
internal fun engineImage(path: String, maxDimension: Int = 1024): String? {
    val options = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeFile(path, options)
    val longest = maxOf(options.outWidth, options.outHeight)
    if (longest <= maxDimension && options.outMimeType in ENGINE_FORMATS) return path

    // Whole, a 50 MP photo takes 200 MB: decode one that large at a half or a quarter of its size.
    options.inJustDecodeBounds = false
    options.inSampleSize = Integer.highestOneBit(longest / 2048)
    val decoded = BitmapFactory.decodeFile(path, options) ?: return null
    val scale = minOf(1f, maxDimension.toFloat() / maxOf(decoded.width, decoded.height))
    val scaled = Bitmap.createScaledBitmap(decoded, (decoded.width * scale).toInt(), (decoded.height * scale).toInt(), true)
    // The same bitmap when there is nothing to scale
    if (scaled !== decoded) decoded.recycle()
    val copy = cacheFile()
    copy.outputStream().use { scaled.compress(Bitmap.CompressFormat.JPEG, 90, it) }
    scaled.recycle()

    // The pixels are stored as the camera saw them; the engine turns them by this tag.
    val orientation = ExifInterface(path).getAttributeInt(ExifInterface.TAG_ORIENTATION, 1)
    // Only when there is a turn: Android 8.0 can't tag a JPEG under 5,000 bytes
    if (orientation > 1) {
        ExifInterface(copy.path).apply { setAttribute(ExifInterface.TAG_ORIENTATION, "$orientation") }.saveAttributes()
    }
    return copy.path
}

/**
 * A picture's bytes as the engine can take them: unchanged, whatever its size,
 * unless it is in a format only Android reads, which becomes a JPEG.
 */
internal fun engineImage(bytes: ByteArray): ByteArray {
    val options = BitmapFactory.Options().apply { inJustDecodeBounds = true }
    BitmapFactory.decodeByteArray(bytes, 0, bytes.size, options)
    if (options.outMimeType == null || options.outMimeType in ENGINE_FORMATS) return bytes
    val original = cacheFile()
    var copy: File? = null
    try {
        original.writeBytes(bytes)
        copy = engineImage(original.path)?.let(::File)
        return copy?.readBytes() ?: bytes
    } finally {
        original.delete()
        copy?.delete()
    }
}
