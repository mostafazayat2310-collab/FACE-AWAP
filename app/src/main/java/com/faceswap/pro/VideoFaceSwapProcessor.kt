package com.faceswap.pro

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Paint
import android.media.MediaCodec
import android.media.MediaCodecInfo
import android.media.MediaExtractor
import android.media.MediaFormat
import android.media.MediaMetadataRetriever
import android.media.MediaMuxer
import android.net.Uri
import android.view.Surface
import com.google.mlkit.vision.face.Face
import java.io.File
import java.nio.ByteBuffer

class VideoFaceSwapProcessor(
    private val context: Context,
    private val faceProcessor: FaceSwapProcessor
) {

    suspend fun scanVideoForFaces(videoUri: Uri): List<DetectedVideoFace> {
        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(context, videoUri)
            val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: 0L

            val sampleTimesMs = listOf(0L, 500L, 1000L, 1500L, 2500L)
                .filter { it <= durationMs }
                .ifEmpty { listOf(0L) }

            var bestFrame: Bitmap? = null
            var bestFaces: List<Face> = emptyList()

            for (tMs in sampleTimesMs) {
                val frame = retriever.getFrameAtTime(tMs * 1000L, MediaMetadataRetriever.OPTION_CLOSEST)
                    ?: continue
                val faces = faceProcessor.detectAllFaces(frame)
                if (faces.size > bestFaces.size) {
                    bestFaces = faces
                    bestFrame = frame
                }
            }

            val chosenFrame = bestFrame ?: return emptyList()
            faceProcessor.buildDetectedVideoFaces(chosenFrame, bestFaces)
        } catch (e: Exception) {
            e.printStackTrace()
            emptyList()
        } finally {
            retriever.release()
        }
    }

    suspend fun processVideoMulti(
        mappingInputs: List<FaceMappingInput>,
        videoUri: Uri,
        outputFile: File,
        onProgress: (Int) -> Unit
    ): Boolean {
        val preparedMappings = faceProcessor.prepareMappings(mappingInputs)
        if (preparedMappings.isEmpty()) return false

        val retriever = MediaMetadataRetriever()
        return try {
            retriever.setDataSource(context, videoUri)
            val durationMs = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: return false
            val rawW = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_WIDTH)
                ?.toIntOrNull() ?: 720
            val rawH = retriever.extractMetadata(MediaMetadataRetriever.METADATA_KEY_VIDEO_HEIGHT)
                ?.toIntOrNull() ?: 1280

            val width = (rawW.coerceAtMost(720)) and 1.inv()
            val height = ((rawH * width) / rawW) and 1.inv()
            val fps = 15
            val frameStepUs = 1_000_000L / fps
            val totalFrames = ((durationMs * 1000L) / frameStepUs).toInt().coerceAtLeast(1)

            val tempVideoOnly = File(context.cacheDir, "temp_video_${System.currentTimeMillis()}.mp4")
            encodeProcessedFrames(
                retriever,
                preparedMappings,
                width,
                height,
                fps,
                frameStepUs,
                totalFrames,
                tempVideoOnly,
                onProgress
            )

            muxVideoAndAudio(tempVideoOnly, videoUri, outputFile)
            tempVideoOnly.delete()
            onProgress(100)
            true
        } catch (e: Exception) {
            e.printStackTrace()
            false
        } finally {
            retriever.release()
        }
    }

    private suspend fun encodeProcessedFrames(
        retriever: MediaMetadataRetriever,
        mappings: List<PreparedFaceMapping>,
        width: Int,
        height: Int,
        fps: Int,
        frameStepUs: Long,
        totalFrames: Int,
        outputVideoFile: File,
        onProgress: (Int) -> Unit
    ) {
        val format = MediaFormat.createVideoFormat(MediaFormat.MIMETYPE_VIDEO_AVC, width, height).apply {
            setInteger(MediaFormat.KEY_COLOR_FORMAT, MediaCodecInfo.CodecCapabilities.COLOR_FormatSurface)
            setInteger(MediaFormat.KEY_BIT_RATE, 2_500_000)
            setInteger(MediaFormat.KEY_FRAME_RATE, fps)
            setInteger(MediaFormat.KEY_I_FRAME_INTERVAL, 1)
        }

        val encoder = MediaCodec.createEncoderByType(MediaFormat.MIMETYPE_VIDEO_AVC)
        encoder.configure(format, null, null, MediaCodec.CONFIGURE_FLAG_ENCODE)
        val inputSurface: Surface = encoder.createInputSurface()
        encoder.start()

        val muxer = MediaMuxer(outputVideoFile.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)
        var muxerStarted = false
        val bufferInfo = MediaCodec.BufferInfo()
        val drawPaint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG)

        try {
            for (i in 0 until totalFrames) {
                val timeUs = i * frameStepUs
                val rawFrame = retriever.getFrameAtTime(timeUs, MediaMetadataRetriever.OPTION_CLOSEST)
                if (rawFrame != null) {
                    val scaledFrame = Bitmap.createScaledBitmap(rawFrame, width, height, true)
                    val swappedFrame = faceProcessor.swapFrameMulti(scaledFrame, mappings)

                    val canvas = inputSurface.lockCanvas(null)
                    try {
                        canvas.drawBitmap(swappedFrame, 0f, 0f, drawPaint)
                    } finally {
                        inputSurface.unlockCanvasAndPost(canvas)
                    }
                }

                drainEncoder(encoder, muxer, bufferInfo, false) { newFormat ->
                    if (!muxerStarted) {
                        muxer.addTrack(newFormat)
                        muxer.start()
                        muxerStarted = true
                    }
                }

                val pct = ((i + 1) * 90) / totalFrames
                onProgress(pct)
            }

            encoder.signalEndOfInputStream()
            drainEncoder(encoder, muxer, bufferInfo, true) { newFormat ->
                if (!muxerStarted) {
                    muxer.addTrack(newFormat)
                    muxer.start()
                    muxerStarted = true
                }
            }
        } finally {
            encoder.stop()
            encoder.release()
            inputSurface.release()
            if (muxerStarted) {
                muxer.stop()
            }
            muxer.release()
        }
    }

    private fun drainEncoder(
        encoder: MediaCodec,
        muxer: MediaMuxer,
        bufferInfo: MediaCodec.BufferInfo,
        endOfStream: Boolean,
        onFormatChanged: (MediaFormat) -> Unit
    ) {
        while (true) {
            val status = encoder.dequeueOutputBuffer(bufferInfo, 10_000)
            if (status == MediaCodec.INFO_TRY_AGAIN_LATER) {
                if (!endOfStream) break
            } else if (status == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                onFormatChanged(encoder.outputFormat)
            } else if (status >= 0) {
                val encodedData = encoder.getOutputBuffer(status) ?: continue
                if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_CODEC_CONFIG != 0) {
                    bufferInfo.size = 0
                }
                if (bufferInfo.size > 0) {
                    encodedData.position(bufferInfo.offset)
                    encodedData.limit(bufferInfo.offset + bufferInfo.size)
                    muxer.writeSampleData(0, encodedData, bufferInfo)
                }
                encoder.releaseOutputBuffer(status, false)
                if (bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) {
                    break
                }
            }
        }
    }

    private fun muxVideoAndAudio(videoOnlyFile: File, originalAudioUri: Uri, finalOut: File) {
        val videoExtractor = MediaExtractor()
        val audioExtractor = MediaExtractor()
        val muxer = MediaMuxer(finalOut.absolutePath, MediaMuxer.OutputFormat.MUXER_OUTPUT_MPEG_4)

        try {
            videoExtractor.setDataSource(videoOnlyFile.absolutePath)
            var videoTrackIndex = -1
            for (i in 0 until videoExtractor.trackCount) {
                val fmt = videoExtractor.getTrackFormat(i)
                if (fmt.getString(MediaFormat.KEY_MIME)?.startsWith("video/") == true) {
                    videoExtractor.selectTrack(i)
                    videoTrackIndex = muxer.addTrack(fmt)
                    break
                }
            }

            audioExtractor.setDataSource(context, originalAudioUri, null)
            var audioTrackIndex = -1
            for (i in 0 until audioExtractor.trackCount) {
                val fmt = audioExtractor.getTrackFormat(i)
                if (fmt.getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true) {
                    audioExtractor.selectTrack(i)
                    audioTrackIndex = muxer.addTrack(fmt)
                    break
                }
            }

            muxer.start()
            val buffer = ByteBuffer.allocate(512 * 1024)
            val info = MediaCodec.BufferInfo()

            if (videoTrackIndex >= 0) {
                while (true) {
                    val sampleSize = videoExtractor.readSampleData(buffer, 0)
                    if (sampleSize < 0) break
                    info.offset = 0
                    info.size = sampleSize
                    info.presentationTimeUs = videoExtractor.sampleTime
                    info.flags = videoExtractor.sampleFlags
                    muxer.writeSampleData(videoTrackIndex, buffer, info)
                    videoExtractor.advance()
                }
            }

            if (audioTrackIndex >= 0) {
                while (true) {
                    val sampleSize = audioExtractor.readSampleData(buffer, 0)
                    if (sampleSize < 0) break
                    info.offset = 0
                    info.size = sampleSize
                    info.presentationTimeUs = audioExtractor.sampleTime
                    info.flags = audioExtractor.sampleFlags
                    muxer.writeSampleData(audioTrackIndex, buffer, info)
                    audioExtractor.advance()
                }
            }
        } finally {
            videoExtractor.release()
            audioExtractor.release()
            muxer.stop()
            muxer.release()
        }
    }
}
