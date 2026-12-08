package com.faceswap.pro

import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.view.View
import android.widget.MediaController
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.faceswap.pro.databinding.ActivityMainBinding
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.InputStream

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var faceProcessor: FaceSwapProcessor
    private lateinit var videoProcessor: VideoFaceSwapProcessor

    private var sourceBitmap: Bitmap? = null
    private var targetVideoUri: Uri? = null
    private var outputVideoFile: File? = null

    private val pickSourceLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            uri?.let {
                sourceBitmap = loadBitmap(it)
                binding.ivSource.setImageBitmap(sourceBitmap)
            }
        }

    private val pickVideoLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            uri?.let {
                targetVideoUri = it
                binding.vvTarget.setVideoURI(it)
                binding.vvTarget.setOnPreparedListener { mp ->
                    mp.isLooping = true
                    binding.vvTarget.start()
                }
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        faceProcessor = FaceSwapProcessor(this)
        videoProcessor = VideoFaceSwapProcessor(this, faceProcessor)

        val engineMode = if (faceProcessor.hasOnnxModels()) {
            "محرك الفيديو نشط: ONNX AI (inswapper_128 + ArcFace)"
        } else {
            "محرك الدمج السريع نشط (ضع ملفات ONNX في assets لتفعيل AI)"
        }
        binding.tvStatus.text = engineMode

        val mediaController = MediaController(this)
        mediaController.setAnchorView(binding.vvResult)
        binding.vvResult.setMediaController(mediaController)

        binding.btnPickSource.setOnClickListener {
            pickSourceLauncher.launch("image/*")
        }

        binding.btnPickVideo.setOnClickListener {
            pickVideoLauncher.launch("video/*")
        }

        binding.btnSwapVideo.setOnClickListener {
            val src = sourceBitmap
            val vidUri = targetVideoUri
            if (src == null || vidUri == null) {
                Toast.makeText(this, "اختر صورة الوجه والفيديو أولاً", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }

            setProcessing(true)
            lifecycleScope.launch {
                val outFile = File(cacheDir, "swapped_${System.currentTimeMillis()}.mp4")
                val success = withContext(Dispatchers.Default) {
                    videoProcessor.processVideo(src, vidUri, outFile) { pct ->
                        runOnUiThread {
                            binding.progressBar.progress = pct
                            binding.tvProgress.text = "جاري معالجة الفيديو: $pct%"
                        }
                    }
                }
                setProcessing(false)

                if (success && outFile.exists()) {
                    outputVideoFile = outFile
                    binding.vvResult.setVideoURI(Uri.fromFile(outFile))
                    binding.vvResult.setOnPreparedListener { mp ->
                        mp.isLooping = true
                        binding.vvResult.start()
                    }
                    binding.btnSave.isEnabled = true
                } else {
                    Toast.makeText(
                        this@MainActivity,
                        "تعذرت معالجة الفيديو، تأكد من وضوح الوجه في الصورة",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }
        }

        binding.btnSave.setOnClickListener {
            outputVideoFile?.let { file ->
                val saved = saveVideoToGallery(file)
                val msg = if (saved) "تم حفظ الفيديو في المعرض" else "فشل حفظ الفيديو"
                Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        faceProcessor.close()
    }

    private fun setProcessing(active: Boolean) {
        binding.progressBar.visibility = if (active) View.VISIBLE else View.GONE
        binding.tvProgress.visibility = if (active) View.VISIBLE else View.GONE
        binding.btnSwapVideo.isEnabled = !active
        if (active) {
            binding.progressBar.progress = 0
            binding.tvProgress.text = "جاري تحضير الإطارات..."
        }
    }

    private fun loadBitmap(uri: Uri): Bitmap? {
        return try {
            val stream: InputStream? = contentResolver.openInputStream(uri)
            val options = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
            BitmapFactory.decodeStream(stream, null, options)
        } catch (e: Exception) {
            null
        }
    }

    private fun saveVideoToGallery(videoFile: File): Boolean {
        return try {
            val filename = "FaceSwap_${System.currentTimeMillis()}.mp4"
            val values = ContentValues().apply {
                put(MediaStore.Video.Media.DISPLAY_NAME, filename)
                put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                    put(MediaStore.Video.Media.RELATIVE_PATH, Environment.DIRECTORY_MOVIES + "/FaceSwapPro")
                }
            }
            val uri = contentResolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
                ?: return false
            contentResolver.openOutputStream(uri)?.use { out ->
                videoFile.inputStream().use { input ->
                    input.copyTo(out)
                }
            }
            true
        } catch (e: Exception) {
            false
        }
    }
}
