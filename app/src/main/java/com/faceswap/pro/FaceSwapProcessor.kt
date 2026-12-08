package com.faceswap.pro

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RadialGradient
import android.graphics.Rect
import android.graphics.Shader
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetectorOptions
import com.google.mlkit.vision.face.FaceLandmark
import kotlinx.coroutines.suspendCancellableCoroutine
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import kotlin.coroutines.resume
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class DetectedVideoFace(
    val id: Int,
    val thumbnail: Bitmap,
    val originalEmbedding: FloatArray?,
    val normCenterX: Float,
    val normCenterY: Float
)

data class FaceMappingInput(
    val targetFace: DetectedVideoFace,
    val replacementBitmap: Bitmap
)

data class PreparedFaceMapping(
    val targetFace: DetectedVideoFace,
    val replacementBitmap: Bitmap,
    val replacementFace: Face,
    val replacementEmbedding: FloatArray?
)

class FaceSwapProcessor(private val context: Context) {

    private val detectorOptions = FaceDetectorOptions.Builder()
        .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
        .setLandmarkMode(FaceDetectorOptions.LANDMARK_MODE_ALL)
        .build()

    private val detector = FaceDetection.getClient(detectorOptions)
    private val arcFaceModelName = "w600k_r50.onnx"
    private val inswapperModelName = "inswapper_128.onnx"

    private val ortEnv: OrtEnvironment by lazy { OrtEnvironment.getEnvironment() }
    private var arcFaceSession: OrtSession? = null
    private var inswapperSession: OrtSession? = null

    fun hasOnnxModels(): Boolean {
        return try {
            val assets = context.assets.list("")?.toSet() ?: emptySet()
            assets.contains(arcFaceModelName) && assets.contains(inswapperModelName)
        } catch (e: Exception) {
            false
        }
    }

    suspend fun detectAllFaces(bitmap: Bitmap): List<Face> =
        suspendCancellableCoroutine { cont ->
            val image = InputImage.fromBitmap(bitmap, 0)
            detector.process(image)
                .addOnSuccessListener { faces ->
                    cont.resume(faces.sortedBy { it.boundingBox.left })
                }
                .addOnFailureListener {
                    cont.resume(emptyList())
                }
        }

    suspend fun detectLargestFace(bitmap: Bitmap): Face? {
        val faces = detectAllFaces(bitmap)
        return faces.maxByOrNull { it.boundingBox.width() * it.boundingBox.height() }
    }

    fun buildDetectedVideoFaces(frameBitmap: Bitmap, faces: List<Face>): List<DetectedVideoFace> {
        if (hasOnnxModels()) {
            ensureSessionsLoaded()
        }
        return faces.mapIndexed { idx, face ->
            val box = clampRect(face.boundingBox, frameBitmap.width, frameBitmap.height)
            val thumb = Bitmap.createBitmap(frameBitmap, box.left, box.top, box.width(), box.height())
            val emb = if (hasOnnxModels()) extractArcFaceEmbedding(frameBitmap, face) else null
            DetectedVideoFace(
                id = idx,
                thumbnail = thumb,
                originalEmbedding = emb,
                normCenterX = box.centerX().toFloat() / frameBitmap.width,
                normCenterY = box.centerY().toFloat() / frameBitmap.height
            )
        }
    }

    suspend fun prepareMappings(inputs: List<FaceMappingInput>): List<PreparedFaceMapping> {
        if (hasOnnxModels()) {
            ensureSessionsLoaded()
        }
        return inputs.mapNotNull { item ->
            val repFace = detectLargestFace(item.replacementBitmap) ?: return@mapNotNull null
            val repEmb = if (hasOnnxModels()) extractArcFaceEmbedding(item.replacementBitmap, repFace) else null
            PreparedFaceMapping(
                targetFace = item.targetFace,
                replacementBitmap = item.replacementBitmap,
                replacementFace = repFace,
                replacementEmbedding = repEmb
            )
        }
    }

    suspend fun swapFrameMulti(
        frameBitmap: Bitmap,
        mappings: List<PreparedFaceMapping>
    ): Bitmap {
        val frameFaces = detectAllFaces(frameBitmap)
        if (frameFaces.isEmpty() || mappings.isEmpty()) return frameBitmap

        var currentFrame = frameBitmap
        val usedMappings = mutableSetOf<Int>()

        for (frameFace in frameFaces) {
            val matched = findBestMatchingMapping(frameBitmap, frameFace, mappings, usedMappings)
                ?: continue
            usedMappings.add(matched.targetFace.id)

            val repEmb = matched.replacementEmbedding
            currentFrame = if (hasOnnxModels() && repEmb != null && inswapperSession != null) {
                runOnnxInswapper(currentFrame, frameFace, repEmb)
                    ?: blendAlignedFaces(matched.replacementBitmap, currentFrame, matched.replacementFace, frameFace)
            } else {
                blendAlignedFaces(matched.replacementBitmap, currentFrame, matched.replacementFace, frameFace)
            }
        }
        return currentFrame
    }

    private fun findBestMatchingMapping(
        frameBitmap: Bitmap,
        frameFace: Face,
        mappings: List<PreparedFaceMapping>,
        usedIds: Set<Int>
    ): PreparedFaceMapping? {
        val available = mappings.filter { it.targetFace.id !in usedIds }
        if (available.isEmpty()) return null

        if (hasOnnxModels() && arcFaceSession != null && available.any { it.targetFace.originalEmbedding != null }) {
            val frameEmb = extractArcFaceEmbedding(frameBitmap, frameFace)
            if (frameEmb != null) {
                var bestMapping: PreparedFaceMapping? = null
                var bestSim = 0.28f
                for (m in available) {
                    val targetEmb = m.targetFace.originalEmbedding ?: continue
                    val sim = cosineSimilarity(frameEmb, targetEmb)
                    if (sim > bestSim) {
                        bestSim = sim
                        bestMapping = m
                    }
                }
                if (bestMapping != null) return bestMapping
            }
        }

        val cx = frameFace.boundingBox.centerX().toFloat() / frameBitmap.width
        val cy = frameFace.boundingBox.centerY().toFloat() / frameBitmap.height
        return available.minByOrNull { m ->
            hypot((cx - m.targetFace.normCenterX).toDouble(), (cy - m.targetFace.normCenterY).toDouble())
        }
    }

    private fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        var dot = 0f
        for (i in a.indices) {
            dot += a[i] * b[i]
        }
        return dot
    }

    private fun ensureSessionsLoaded() {
        try {
            if (arcFaceSession == null) {
                val arcFile = copyAssetToCacheIfNeeded(arcFaceModelName)
                arcFaceSession = ortEnv.createSession(arcFile.absolutePath, OrtSession.SessionOptions())
            }
            if (inswapperSession == null) {
                val swapFile = copyAssetToCacheIfNeeded(inswapperModelName)
                inswapperSession = ortEnv.createSession(swapFile.absolutePath, OrtSession.SessionOptions())
            }
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }

    private fun copyAssetToCacheIfNeeded(assetName: String): File {
        val outFile = File(context.cacheDir, assetName)
        if (!outFile.exists() || outFile.length() == 0L) {
            context.assets.open(assetName).use { input ->
                FileOutputStream(outFile).use { output ->
                    input.copyTo(output)
                }
            }
        }
        return outFile
    }

    private fun extractArcFaceEmbedding(bitmap: Bitmap, face: Face): FloatArray? {
        val session = arcFaceSession ?: return null
        return try {
            val (crop, _) = cropSquarePaddedFace(bitmap, face, 112, 1.15f)
            val inputBuffer = bitmapToNchwFloatBuffer(crop, 112, normalizeMinusOneToOne = true)
            val inputName = session.inputNames.first()
            val tensor = OnnxTensor.createTensor(ortEnv, inputBuffer, longArrayOf(1, 3, 112, 112))
            tensor.use { t ->
                session.run(mapOf(inputName to t)).use { results ->
                    val outTensor = results[0] as OnnxTensor
                    val fb = outTensor.floatBuffer
                    val arr = FloatArray(512)
                    fb.get(arr)
                    l2Normalize(arr)
                }
            }
        } catch (e: Exception) {
            e.printStackTrace()
            null
        }
    }

    private fun runOnnxInswapper(
        targetFrame: Bitmap,
        targetFace: Face,
        sourceEmbedding: FloatArray
    ): Bitmap? {
        val session = inswapperSession ?: return null
        return try {
            val angle = eyeAngle(targetFace)
            val (aligned128, paddedBox) = cropSquarePaddedFace(targetFrame, targetFace, 128, 1.25f)

            val targetBuffer = bitmapToNchwFloatBuffer(aligned128, 128, normalizeMinusOneToOne = false)
            val sourceBuffer = allocateDirectFloatBuffer(sourceEmbedding.size).apply {
                put(sourceEmbedding)
                rewind()
            }

            val targetInputName = session.inputNames.firstOrNull { it.contains("target", true) }
                ?: session.inputNames.elementAt(0)
            val sourceInputName = session.inputNames.firstOrNull { it.contains("source", true) }
                ?: session.inputNames.elementAt(1)

            val targetTensor = OnnxTensor.createTensor(ortEnv, targetBuffer, longArrayOf(1, 3, 128, 128))
            val sourceTensor = OnnxTensor.createTensor(ortEnv, sourceBuffer, longArrayOf(1, 512))

            val swapped128 = targetTensor.use { tTgt ->
                sourceTensor.use { tSrc ->
                    val inputs = mapOf(targetInputName to tTgt, sourceInputName to tSrc)
                    session.run(inputs).use { results ->
                        val outTensor = results[0] as OnnxTensor
                        floatBufferNchwToBitmap(outTensor.floatBuffer, 128)
                    }
                }
            }

            val scaledBack = Bitmap.createScaledBitmap(swapped128, paddedBox.width(), paddedBox.height(), true)
            val rotatedBack = rotateBitmap(scaledBack, angle)
            val feathered = applyStrictOvalFeatherMask(rotatedBack)

            val result = targetFrame.copy(Bitmap.Config.ARGB_8888, true)
            val canvas = Canvas(result)
            val drawX = paddedBox.centerX() - feathered.width / 2f
            val drawY = paddedBox.centerY() - feathered.height / 2f
            canvas.drawBitmap(feathered, drawX, drawY, Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG))
            result
        } catch (e: Exception) {
            e.printStackTrace()
            null
        }
    }

    private fun cropSquarePaddedFace(
        bitmap: Bitmap,
        face: Face,
        size: Int,
        scaleFactor: Float
    ): Pair<Bitmap, Rect> {
        val raw = face.boundingBox
        val side = (max(raw.width(), raw.height()) * scaleFactor).toInt().coerceAtLeast(16)
        val cx = raw.centerX()
        val cy = raw.centerY()
        val padded = clampRect(
            Rect(cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2),
            bitmap.width,
            bitmap.height
        )
        val cropped = Bitmap.createBitmap(bitmap, padded.left, padded.top, padded.width(), padded.height())
        val angle = eyeAngle(face)
        val upright = rotateBitmap(cropped, -angle)
        val resized = Bitmap.createScaledBitmap(upright, size, size, true)
        return Pair(resized, padded)
    }

    private fun allocateDirectFloatBuffer(count: Int): FloatBuffer {
        return ByteBuffer.allocateDirect(count * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
    }

    private fun bitmapToNchwFloatBuffer(
        bitmap: Bitmap,
        size: Int,
        normalizeMinusOneToOne: Boolean
    ): FloatBuffer {
        val pixels = IntArray(size * size)
        bitmap.getPixels(pixels, 0, size, 0, 0, size, size)
        val planeSize = size * size
        val buffer = allocateDirectFloatBuffer(3 * planeSize)

        for (i in 0 until planeSize) {
            val c = pixels[i]
            val r = Color.red(c).toFloat()
            val g = Color.green(c).toFloat()
            val b = Color.blue(c).toFloat()

            if (normalizeMinusOneToOne) {
                buffer.put(i, (r - 127.5f) / 127.5f)
                buffer.put(planeSize + i, (g - 127.5f) / 127.5f)
                buffer.put(2 * planeSize + i, (b - 127.5f) / 127.5f)
            } else {
                buffer.put(i, r / 255.0f)
                buffer.put(planeSize + i, g / 255.0f)
                buffer.put(2 * planeSize + i, b / 255.0f)
            }
        }
        buffer.rewind()
        return buffer
    }

    private fun floatBufferNchwToBitmap(fb: FloatBuffer, size: Int): Bitmap {
        val planeSize = size * size
        val data = FloatArray(3 * planeSize)
        fb.rewind()
        fb.get(data)

        val bmp = Bitmap.createBitmap(size, size, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(planeSize)
        for (i in 0 until planeSize) {
            val r = (data[i] * 255f).toInt().coerceIn(0, 255)
            val g = (data[planeSize + i] * 255f).toInt().coerceIn(0, 255)
            val b = (data[2 * planeSize + i] * 255f).toInt().coerceIn(0, 255)
            pixels[i] = Color.argb(255, r, g, b)
        }
        bmp.setPixels(pixels, 0, size, 0, 0, size, size)
        return bmp
    }

    private fun l2Normalize(vec: FloatArray): FloatArray {
        var sumSq = 0f
        for (v in vec) sumSq += v * v
        val norm = sqrt(sumSq).coerceAtLeast(1e-6f)
        return FloatArray(vec.size) { i -> vec[i] / norm }
    }

    private fun blendAlignedFaces(
        source: Bitmap,
        target: Bitmap,
        sourceFace: Face,
        targetFace: Face
    ): Bitmap {
        val srcBox = clampRect(sourceFace.boundingBox, source.width, source.height)
        val tgtBox = clampRect(targetFace.boundingBox, target.width, target.height)

        val croppedSrc = Bitmap.createBitmap(
            source,
            srcBox.left,
            srcBox.top,
            srcBox.width(),
            srcBox.height()
        )

        val srcAngle = eyeAngle(sourceFace)
        val tgtAngle = eyeAngle(targetFace)
        val rotationDelta = tgtAngle - srcAngle

        val scaledSrc = Bitmap.createScaledBitmap(croppedSrc, tgtBox.width(), tgtBox.height(), true)
        val rotatedSrc = rotateBitmap(scaledSrc, rotationDelta)
        val colorMatchedSrc = matchColorTone(rotatedSrc, target, tgtBox)
        val featheredFace = applyStrictOvalFeatherMask(colorMatchedSrc)

        val result = target.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(result)
        val drawX = tgtBox.centerX() - featheredFace.width / 2f
        val drawY = tgtBox.centerY() - featheredFace.height / 2f
        canvas.drawBitmap(
            featheredFace,
            drawX,
            drawY,
            Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)
        )
        return result
    }

    private fun eyeAngle(face: Face): Float {
        val leftEye = face.getLandmark(FaceLandmark.LEFT_EYE)?.position
        val rightEye = face.getLandmark(FaceLandmark.RIGHT_EYE)?.position
        if (leftEye == null || rightEye == null) return 0f
        return Math.toDegrees(
            atan2((rightEye.y - leftEye.y).toDouble(), (rightEye.x - leftEye.x).toDouble())
        ).toFloat()
    }

    private fun rotateBitmap(bitmap: Bitmap, degrees: Float): Bitmap {
        if (kotlin.math.abs(degrees) < 1f) return bitmap
        val matrix = Matrix().apply { postRotate(degrees) }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    private fun matchColorTone(src: Bitmap, target: Bitmap, tgtBox: Rect): Bitmap {
        val tgtCrop = Bitmap.createBitmap(target, tgtBox.left, tgtBox.top, tgtBox.width(), tgtBox.height())
        val (srcR, srcG, srcB) = averageRgb(src)
        val (tgtR, tgtG, tgtB) = averageRgb(tgtCrop)

        val out = src.copy(Bitmap.Config.ARGB_8888, true)
        val pixels = IntArray(out.width * out.height)
        out.getPixels(pixels, 0, out.width, 0, 0, out.width, out.height)

        val rGain = (tgtR / max(srcR, 1f)).coerceIn(0.75f, 1.35f)
        val gGain = (tgtG / max(srcG, 1f)).coerceIn(0.75f, 1.35f)
        val bGain = (tgtB / max(srcB, 1f)).coerceIn(0.75f, 1.35f)

        for (i in pixels.indices) {
            val c = pixels[i]
            val a = Color.alpha(c)
            if (a == 0) continue
            val r = (Color.red(c) * rGain).toInt().coerceIn(0, 255)
            val g = (Color.green(c) * gGain).toInt().coerceIn(0, 255)
            val b = (Color.blue(c) * bGain).toInt().coerceIn(0, 255)
            pixels[i] = Color.argb(a, r, g, b)
        }
        out.setPixels(pixels, 0, out.width, 0, 0, out.width, out.height)
        return out
    }

    private fun averageRgb(bitmap: Bitmap): Triple<Float, Float, Float> {
        var rSum = 0L
        var gSum = 0L
        var bSum = 0L
        var count = 0L
        val step = 6
        for (y in 0 until bitmap.height step step) {
            for (x in 0 until bitmap.width step step) {
                val c = bitmap.getPixel(x, y)
                if (Color.alpha(c) > 128) {
                    rSum += Color.red(c)
                    gSum += Color.green(c)
                    bSum += Color.blue(c)
                    count++
                }
            }
        }
        if (count == 0L) return Triple(128f, 128f, 128f)
        return Triple(rSum.toFloat() / count, gSum.toFloat() / count, bSum.toFloat() / count)
    }

    // قناع بيضاوي ناعم يضمن شفافية تامة (0 alpha) عند الحواف لمنع ظهور أي مربع
    private fun applyStrictOvalFeatherMask(src: Bitmap): Bitmap {
        val output = Bitmap.createBitmap(src.width, src.height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(output)
        val cx = src.width / 2f
        val cy = src.height / 2f
        val radius = min(cx, cy) * 0.85f

        val maskPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            shader = RadialGradient(
                cx,
                cy,
                radius,
                intArrayOf(Color.BLACK, Color.BLACK, Color.TRANSPARENT),
                floatArrayOf(0f, 0.45f, 1f),
                Shader.TileMode.CLAMP
            )
        }
        canvas.drawCircle(cx, cy, radius, maskPaint)

        val imgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            xfermode = PorterDuffXfermode(PorterDuff.Mode.SRC_IN)
        }
        canvas.drawBitmap(src, 0f, 0f, imgPaint)
        return output
    }

    private fun clampRect(rect: Rect, maxW: Int, maxH: Int): Rect {
        val left = max(0, rect.left)
        val top = max(0, rect.top)
        val right = min(maxW, rect.right)
        val bottom = min(maxH, rect.bottom)
        return Rect(left, top, max(left + 1, right), max(top + 1, bottom))
    }

    fun close() {
        try {
            arcFaceSession?.close()
            inswapperSession?.close()
        } catch (_: Exception) {
        }
    }
}
