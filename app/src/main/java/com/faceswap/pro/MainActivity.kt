package com.faceswap.pro

import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.view.Gravity
import android.view.View
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.MediaController
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import com.faceswap.pro.databinding.ActivityMainBinding
import com.google.android.material.button.MaterialButton
import com.google.android.material.card.MaterialCardView
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.InputStream

class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private lateinit var faceProcessor: FaceSwapProcessor
    private lateinit var videoProcessor: VideoFaceSwapProcessor

    private var targetVideoUri: Uri? = null
    private var outputVideoFile: File? = null

    private var detectedFaces: List<DetectedVideoFace> = emptyList()
    private val selectedReplacements = mutableMapOf<Int, Bitmap>()
    private var activeFaceIndexForPick: Int = -1

    private val pickReplacementLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            val idx = activeFaceIndexForPick
            if (uri != null && idx >= 0) {
                val bmp = loadBitmap(uri)
                if (bmp != null) {
                    selectedReplacements[idx] = bmp
                    renderDetectedFacesUi()
                }
            }
        }

    private val pickVideoLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            uri?.let {
                targetVideoUri = it
                selectedReplacements.clear()
                detectedFaces = emptyList()
                binding.vvTarget.setVideoURI(it)
                binding.vvTarget.setOnPreparedListener { mp ->
                    mp.isLooping = true
                    binding.vvTarget.start()
                }
                scanFacesInVideo(it)
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        faceProcessor = FaceSwapProcessor(this)
        videoProcessor = VideoFaceSwapProcessor(this, faceProcessor)

        val engineMode = if (faceProcessor.hasOnnxModels()) {
            "محرك الفيديو نشط: ONNX AI (يدعم تحديد وتبديل عدة وجوه)"
        } else {
            "محرك الدمج السريع نشط (يدعم تحديد وتبديل عدة وجوه)"
        }
        binding.tvStatus.text = engineMode

        val mediaController = MediaController(this)
        mediaController.setAnchorView(binding.vvResult)
        binding.vvResult.setMediaController(mediaController)

        binding.btnPickVideo.setOnClickListener {
            pickVideoLauncher.launch("video/*")
        }

        binding.btnSwapVideo.setOnClickListener {
            val vidUri = targetVideoUri
            if (vidUri == null) {
                Toast.makeText(this, "اختر الفيديو أولاً", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }

            val mappings = detectedFaces.mapNotNull { target ->
                val repBmp = selectedReplacements[target.id] ?: return@mapNotNull null
                FaceMappingInput(target, repBmp)
            }

            if (mappings.isEmpty()) {
                Toast.makeText(
                    this,
                    "اختر وجهاً بديلاً على الأقل لواحد من الوجوه المكتشفة",
                    Toast.LENGTH_LONG
                ).show()
                return@setOnClickListener
            }

            setProcessing(true, "جاري تجهيز الوجوه المحددة...")
            lifecycleScope.launch {
                val outFile = File(cacheDir, "swapped_${System.currentTimeMillis()}.mp4")
                val success = withContext(Dispatchers.Default) {
                    videoProcessor.processVideoMulti(mappings, vidUri, outFile) { pct ->
                        runOnUiThread {
                            binding.progressBar.progress = pct
                            binding.tvProgress.text = "جاري معالجة الفيديو: $pct%"
                        }
                    }
                }
                setProcessing(false, "")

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
                        "تعذرت معالجة الفيديو، تأكد من وضوح الوجوه المختارة",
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

    private fun scanFacesInVideo(videoUri: Uri) {
        setProcessing(true, "جاري فحص الفيديو واكتشاف الوجوه...")
        lifecycleScope.launch {
            val found = withContext(Dispatchers.Default) {
                videoProcessor.scanVideoForFaces(videoUri)
            }
            setProcessing(false, "")
            detectedFaces = found
            if (found.isEmpty()) {
                binding.tvFacesHeader.visibility = View.GONE
                binding.hsvFaces.visibility = View.GONE
                Toast.makeText(this@MainActivity, "لم يتم العثور على وجوه واضحة في الفيديو", Toast.LENGTH_LONG).show()
            } else {
                renderDetectedFacesUi()
            }
        }
    }

    private fun renderDetectedFacesUi() {
        binding.tvFacesHeader.visibility = View.VISIBLE
        binding.hsvFaces.visibility = View.VISIBLE
        binding.llDetectedFaces.removeAllViews()

        val dp = resources.displayMetrics.density
        for (face in detectedFaces) {
            val card = MaterialCardView(this).apply {
                layoutParams = LinearLayout.LayoutParams(
                    (145 * dp).toInt(),
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply {
                    marginEnd = (10 * dp).toInt()
                }
                setCardBackgroundColor(Color.parseColor("#1E293B"))
                radius = 14 * dp
                strokeWidth = (1 * dp).toInt()
                strokeColor = if (selectedReplacements.containsKey(face.id)) {
                    Color.parseColor("#10B981")
                } else {
                    Color.parseColor("#334155")
                }
            }

            val container = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                gravity = Gravity.CENTER_HORIZONTAL
                setPadding((10 * dp).toInt(), (10 * dp).toInt(), (10 * dp).toInt(), (10 * dp).toInt())
            }

            val thumb = ImageView(this).apply {
                layoutParams = LinearLayout.LayoutParams((90 * dp).toInt(), (90 * dp).toInt())
                scaleType = ImageView.ScaleType.CENTER_CROP
                setImageBitmap(face.thumbnail)
            }
            container.addView(thumb)

            val label = TextView(this).apply {
                text = "وجه ${face.id + 1}"
                setTextColor(Color.parseColor("#F8FAFC"))
                textSize = 13f
                gravity = Gravity.CENTER
                setPadding(0, (6 * dp).toInt(), 0, (4 * dp).toInt())
            }
            container.addView(label)

            val repBmp = selectedReplacements[face.id]
            if (repBmp != null) {
                val repPreview = ImageView(this).apply {
                    layoutParams = LinearLayout.LayoutParams((46 * dp).toInt(), (46 * dp).toInt())
                    scaleType = ImageView.ScaleType.CENTER_CROP
                    setImageBitmap(repBmp)
                }
                container.addView(repPreview)
            }

            val btnPick = MaterialButton(this).apply {
                text = if (repBmp != null) "تغيير البديل" else "اختيار بديل"
                textSize = 11f
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                )
                setOnClickListener {
                    activeFaceIndexForPick = face.id
                    pickReplacementLauncher.launch("image/*")
                }
            }
            container.addView(btnPick)

            if (repBmp != null) {
                val btnClear = MaterialButton(this).apply {
                    text = "إلغاء"
                    textSize = 11f
                    setBackgroundColor(Color.parseColor("#EF4444"))
                    layoutParams = LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT,
                        LinearLayout.LayoutParams.WRAP_CONTENT
                    )
                    setOnClickListener {
                        selectedReplacements.remove(face.id)
                        renderDetectedFacesUi()
                    }
                }
                container.addView(btnClear)
            }

            card.addView(container)
            binding.llDetectedFaces.addView(card)
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        faceProcessor.close()
    }

    private fun setProcessing(active: Boolean, message: String) {
        binding.progressBar.visibility = if (active) View.VISIBLE else View.GONE
        binding.tvProgress.visibility = if (active) View.VISIBLE else View.GONE
        binding.btnSwapVideo.isEnabled = !active
        binding.btnPickVideo.isEnabled = !active
        if (active) {
            binding.progressBar.progress = 0
            binding.tvProgress.text = message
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
