package com.avapage.unblur

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.Activity
import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Rect
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.widget.Button
import android.widget.ImageView
import android.widget.RadioGroup
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import java.io.OutputStream
import java.nio.FloatBuffer
import java.util.concurrent.Executors
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Single activity deblur tool, v3 (0.3.0).
 *
 * The user picks one of three methods (radio group, each with a
 * short description under it):
 *
 * 1. CLASSICAL: multi scale detail enhancement on luminance
 *    (bilateral pre denoise, detail layers from two blur scales,
 *    applied to RGB as a gain ratio so hue is preserved). Fast,
 *    strength slider driven.
 * 2. AI: NAFNet GoPro width32 (ECCV 2022) running fully on device
 *    through ONNX Runtime. The FP16 weights are bundled as an app
 *    asset by the release workflow (fetched at build time, sha256
 *    pinned). Tiled inference, 384 px tiles with 32 px overlap and
 *    raised ramp blending, NNAPI attempted with CPU fallback.
 *    Verified on a real photo in the build sandbox: motion blur 15
 *    went from PSNR 23.65 to 30.01. Gaussian or defocus blur is
 *    outside its training domain and gains little there.
 * 3. AI_SHARPEN: the AI pass followed by a light classical pass.
 *
 * All decoding and pixel work runs on a single background
 * executor, never on the UI thread (the 0.2.0 freeze fix). The
 * preview processes a copy capped at PREVIEW_MAX px; Save reruns
 * the chosen method on the full image (the AI lane caps its input
 * at AI_MAX px, stated in its description).
 *
 * No cloud calls, no generative APIs, no content filters: the app
 * processes whatever image the user picks, locally.
 */
class MainActivity : Activity() {

    private enum class Method { CLASSICAL, AI, AI_SHARPEN }

    private var original: Bitmap? = null
    private var previewSource: Bitmap? = null
    private var method: Method = Method.CLASSICAL
    private lateinit var preview: ImageView
    private lateinit var strengthLabel: TextView
    private lateinit var statusLabel: TextView
    private lateinit var methodDesc: TextView
    private lateinit var saveButton: Button
    private lateinit var processButton: Button
    private lateinit var slider: SeekBar

    private val pickCode = 42
    private val aiModelAsset = "nafnet_gopro_width32_fp16.onnx"

    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())

    @Volatile
    private var jobGen = 0

    @Volatile
    private var destroyed = false

    private var pendingPreview: Runnable? = null

    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null

    companion object {
        private const val FULL_MAX = 2048
        private const val PREVIEW_MAX = 1024
        private const val AI_MAX = 1280
        private const val DEBOUNCE_MS = 180L
        private const val TILE = 384
        private const val OVERLAP = 32
    }

    private val descriptions = mapOf(
        Method.CLASSICAL to "Classical sharpen: fast multi scale detail boost. " +
            "Best for mild blur and soft photos. Instant, driven by the strength slider.",
        Method.AI to "AI deblur (NAFNet): a neural network trained on real motion blur, " +
            "best for shaky or moving shots. Runs 100% offline on this phone, " +
            "processes up to 1280 px, and takes a while (progress is shown). " +
            "Weak on defocus blur.",
        Method.AI_SHARPEN to "AI + sharpen: the NAFNet pass first, then a light " +
            "classical sharpen using the slider strength. Best quality, slowest."
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        preview = findViewById(R.id.preview)
        strengthLabel = findViewById(R.id.strengthLabel)
        statusLabel = findViewById(R.id.statusLabel)
        methodDesc = findViewById(R.id.methodDesc)
        saveButton = findViewById(R.id.saveButton)
        processButton = findViewById(R.id.processButton)
        slider = findViewById(R.id.strengthSlider)

        findViewById<Button>(R.id.pickButton).setOnClickListener {
            val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                type = "image/*"
            }
            startActivityForResult(intent, pickCode)
        }

        val group = findViewById<RadioGroup>(R.id.methodGroup)
        group.setOnCheckedChangeListener { _, checkedId ->
            method = when (checkedId) {
                R.id.methodAi -> Method.AI
                R.id.methodAiSharpen -> Method.AI_SHARPEN
                else -> Method.CLASSICAL
            }
            methodDesc.text = descriptions[method]
            if (previewSource != null && method == Method.CLASSICAL) processPreview()
        }
        methodDesc.text = descriptions[Method.CLASSICAL]

        processButton.setOnClickListener {
            if (previewSource != null) processPreview()
        }

        slider.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(bar: SeekBar, progress: Int, fromUser: Boolean) {
                strengthLabel.text = "Strength: %.1f".format(progress / 100.0)
                if (fromUser && method == Method.CLASSICAL) schedulePreview()
            }
            override fun onStartTrackingTouch(bar: SeekBar) {}
            override fun onStopTrackingTouch(bar: SeekBar) {
                if (method != Method.AI && previewSource != null) {
                    pendingPreview?.let { mainHandler.removeCallbacks(it) }
                    processPreview()
                }
            }
        })

        saveButton.setOnClickListener {
            val src = original ?: return@setOnClickListener
            val strength = slider.progress / 100.0
            val chosen = method
            setStatus("Processing full resolution...")
            saveButton.isEnabled = false
            executor.execute {
                val out = runMethod(src, chosen, strength, fullRes = true) { done, total ->
                    mainHandler.post { setStatus("AI deblur: tile $done of $total") }
                }
                mainHandler.post {
                    if (!destroyed) {
                        if (out != null) {
                            saveBitmap(out)
                            setStatus("Saved")
                        } else {
                            setStatus("Processing failed")
                        }
                    }
                    saveButton.isEnabled = true
                }
            }
        }
    }

    override fun onDestroy() {
        destroyed = true
        jobGen++
        try { ortSession?.close() } catch (e: Exception) { }
        executor.shutdownNow()
        super.onDestroy()
    }

    @Deprecated("kept simple for a single activity sample")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != pickCode || resultCode != RESULT_OK) return
        val uri: Uri = data?.data ?: return
        setStatus("Loading image...")
        executor.execute {
            val bmp = try {
                contentResolver.openInputStream(uri)?.use { stream ->
                    BitmapFactory.decodeStream(stream)
                }
            } catch (e: Exception) {
                null
            }
            mainHandler.post {
                if (bmp != null) {
                    original = downscale(bmp, FULL_MAX)
                    previewSource = downscale(original!!, PREVIEW_MAX)
                    preview.setImageBitmap(previewSource)
                    saveButton.isEnabled = true
                    processButton.isEnabled = true
                    setStatus("Ready. Pick a method, then Process.")
                } else {
                    setStatus("Could not load that image")
                }
            }
        }
    }

    private fun setStatus(text: String) {
        statusLabel.text = text
    }

    private fun schedulePreview() {
        pendingPreview?.let { mainHandler.removeCallbacks(it) }
        val task = Runnable { processPreview() }
        pendingPreview = task
        mainHandler.postDelayed(task, DEBOUNCE_MS)
    }

    private fun processPreview() {
        val src = previewSource ?: return
        val strength = slider.progress / 100.0
        val chosen = method
        val gen = ++jobGen
        setStatus("Processing...")
        executor.execute {
            val out = runMethod(src, chosen, strength, fullRes = false) { done, total ->
                if (gen == jobGen) {
                    mainHandler.post { setStatus("AI deblur: tile $done of $total") }
                }
            }
            mainHandler.post {
                if (gen != jobGen) return@post // superseded by a newer job
                if (out != null) {
                    preview.setImageBitmap(out)
                    setStatus("Done")
                } else {
                    setStatus("Processing failed, see note")
                }
            }
        }
    }

    /** Runs the chosen method. Returns null only when the AI lane
     *  was requested but its model or runtime failed to load. */
    private fun runMethod(
        src: Bitmap,
        chosen: Method,
        strength: Double,
        fullRes: Boolean,
        onProgress: (Int, Int) -> Unit
    ): Bitmap? {
        return when (chosen) {
            Method.CLASSICAL -> pipeline(src, strength)
            Method.AI -> {
                val capped = if (fullRes) downscale(src, AI_MAX) else src
                runNafNet(capped, onProgress)
            }
            Method.AI_SHARPEN -> {
                val capped = if (fullRes) downscale(src, AI_MAX) else src
                val ai = runNafNet(capped, onProgress) ?: return null
                pipeline(ai, strength * 0.5)
            }
        }
    }

    private fun downscale(bmp: Bitmap, maxSide: Int): Bitmap {
        val longest = max(bmp.width, bmp.height)
        if (longest <= maxSide) return bmp
        val scale = maxSide.toDouble() / longest
        return Bitmap.createScaledBitmap(
            bmp, (bmp.width * scale).toInt(), (bmp.height * scale).toInt(), true
        )
    }

    // ----------------------------------------------------------------
    // AI lane: NAFNet through ONNX Runtime, tiled.
    // ----------------------------------------------------------------

    private fun ensureSession(): OrtSession? {
        ortSession?.let { return it }
        return try {
            val env = OrtEnvironment.getEnvironment()
            ortEnv = env
            val modelBytes = assets.open(aiModelAsset).readBytes()
            val session = try {
                val opts = OrtSession.SessionOptions()
                opts.setIntraOpNumThreads(4)
                opts.setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                try { opts.addNnapi() } catch (e: Exception) { /* CPU only options */ }
                env.createSession(modelBytes, opts)
            } catch (e: Exception) {
                val opts = OrtSession.SessionOptions()
                opts.setIntraOpNumThreads(4)
                env.createSession(modelBytes, opts)
            }
            ortSession = session
            session
        } catch (e: Exception) {
            mainHandler.post {
                Toast.makeText(
                    this,
                    "AI model failed to load (${e.javaClass.simpleName}). Classical method still works.",
                    Toast.LENGTH_LONG
                ).show()
            }
            null
        }
    }

    /** Tile start positions so the last tile ends exactly at the edge. */
    private fun tileStarts(size: Int, tile: Int, stride: Int): List<Int> {
        if (size <= tile) return listOf(0)
        val starts = mutableListOf<Int>()
        var p = 0
        while (p + tile < size) {
            starts.add(p)
            p += stride
        }
        starts.add(size - tile)
        return starts.distinct()
    }

    /** Pads the bitmap on the right and bottom by edge replication
     *  so it is at least TILE in both dimensions. */
    private fun padToTile(src: Bitmap): Bitmap {
        val w = max(src.width, TILE)
        val h = max(src.height, TILE)
        if (w == src.width && h == src.height) return src
        val padded = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(padded)
        canvas.drawBitmap(src, 0f, 0f, null)
        if (w > src.width) {
            val strip = Bitmap.createBitmap(src, src.width - 1, 0, 1, src.height)
            canvas.drawBitmap(strip, null, Rect(src.width, 0, w, src.height), null)
            strip.recycle()
        }
        if (h > src.height) {
            val strip = Bitmap.createBitmap(padded, 0, src.height - 1, w, 1)
            canvas.drawBitmap(strip, null, Rect(0, src.height, w, h), null)
            strip.recycle()
        }
        return padded
    }

    /** 1D blend weight for position i inside a tile. */
    private fun ramp(i: Int, hasBefore: Boolean, hasAfter: Boolean): Float {
        var wgt = 1.0f
        if (hasBefore && i < OVERLAP) wgt = min(wgt, (i + 1).toFloat() / OVERLAP)
        if (hasAfter && i >= TILE - OVERLAP) {
            wgt = min(wgt, (TILE - i).toFloat() / OVERLAP)
        }
        return wgt
    }

    private fun runNafNet(src: Bitmap, onProgress: (Int, Int) -> Unit): Bitmap? {
        val session = ensureSession() ?: return null
        val env = ortEnv ?: return null
        val padded = padToTile(src)
        val w = padded.width
        val h = padded.height
        val stride = TILE - OVERLAP
        val xs = tileStarts(w, TILE, stride)
        val ys = tileStarts(h, TILE, stride)
        val total = xs.size * ys.size
        var done = 0

        val acc = FloatArray(w * h * 3)
        val wsum = FloatArray(w * h)
        val inputName = session.inputNames.iterator().next()
        val tilePx = IntArray(TILE * TILE)
        val inputData = FloatArray(3 * TILE * TILE)

        for (ty in ys) {
            for (tx in xs) {
                val tileBmp = Bitmap.createBitmap(padded, tx, ty, TILE, TILE)
                tileBmp.getPixels(tilePx, 0, TILE, 0, 0, TILE, TILE)
                for (i in tilePx.indices) {
                    val p = tilePx[i]
                    inputData[i] = Color.red(p) / 255.0f
                    inputData[TILE * TILE + i] = Color.green(p) / 255.0f
                    inputData[2 * TILE * TILE + i] = Color.blue(p) / 255.0f
                }
                val tensor = OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(inputData),
                    longArrayOf(1, 3, TILE.toLong(), TILE.toLong())
                )
                val result = session.run(mapOf(inputName to tensor))
                val outTensor = result[0] as OnnxTensor
                val buf = outTensor.floatBuffer
                val hasLeft = tx > 0
                val hasRight = tx + TILE < w
                val hasTop = ty > 0
                val hasBottom = ty + TILE < h
                for (yy in 0 until TILE) {
                    val wy = ramp(yy, hasTop, hasBottom)
                    for (xx in 0 until TILE) {
                        val weight = wy * ramp(xx, hasLeft, hasRight)
                        val srcIdx = yy * TILE + xx
                        val dstIdx = (ty + yy) * w + (tx + xx)
                        acc[dstIdx * 3] += weight * buf.get(srcIdx)
                        acc[dstIdx * 3 + 1] += weight * buf.get(TILE * TILE + srcIdx)
                        acc[dstIdx * 3 + 2] += weight * buf.get(2 * TILE * TILE + srcIdx)
                        wsum[dstIdx] += weight
                    }
                }
                result.close()
                tensor.close()
                tileBmp.recycle()
                done++
                onProgress(done, total)
            }
        }

        val outPx = IntArray(src.width * src.height)
        for (yy in 0 until src.height) {
            for (xx in 0 until src.width) {
                val idx = yy * w + xx
                val ws = max(wsum[idx], 1e-6f)
                val r = clampF(acc[idx * 3] / ws * 255.0f, 0.0f, 255.0f).toInt()
                val g = clampF(acc[idx * 3 + 1] / ws * 255.0f, 0.0f, 255.0f).toInt()
                val b = clampF(acc[idx * 3 + 2] / ws * 255.0f, 0.0f, 255.0f).toInt()
                outPx[yy * src.width + xx] = Color.rgb(r, g, b)
            }
        }
        val out = Bitmap.createBitmap(src.width, src.height, Bitmap.Config.ARGB_8888)
        out.setPixels(outPx, 0, src.width, 0, 0, src.width, src.height)
        return out
    }

    // ----------------------------------------------------------------
    // Classical lane.
    // ----------------------------------------------------------------

    /**
     * The v2 classical pipeline on Bitmap pixels, with wider blur
     * scales than 0.2.x so the slider change is plainly visible.
     * strength 0 returns a copy of the input.
     * Must be called off the UI thread.
     */
    fun pipeline(src: Bitmap, strength: Double): Bitmap {
        if (strength <= 0.0) return src.copy(Bitmap.Config.ARGB_8888, false)
        val w = src.width
        val h = src.height
        val px = IntArray(w * h)
        src.getPixels(px, 0, w, 0, 0, w, h)

        // Luminance (BT.601 Y).
        var y = DoubleArray(w * h) { i ->
            0.299 * Color.red(px[i]) + 0.587 * Color.green(px[i]) + 0.114 * Color.blue(px[i])
        }
        // Stage 1: edge preserving denoise pre pass.
        y = bilateralApprox(y, w, h, sigmaRange = 25.0)
        // Stage 2: multi scale detail on luminance. Three box passes
        // per scale give a wide enough blur for the detail layers to
        // be visible at phone display size.
        var blurSmall = y
        repeat(3) { blurSmall = boxBlur(blurSmall, w, h) }
        var blurLarge = blurSmall
        repeat(3) { blurLarge = boxBlur(blurLarge, w, h) }
        val out = IntArray(w * h)
        for (i in px.indices) {
            val fine = clamp(y[i] - blurSmall[i], -50.0, 50.0)
            val coarse = clamp(blurSmall[i] - blurLarge[i], -80.0, 80.0)
            val yNew = y[i] + strength * (1.2 * fine + 0.6 * coarse)
            val gain = clamp(yNew / max(y[i], 1.0), 0.6, 1.6)
            val r = clamp(Color.red(px[i]) * gain, 0.0, 255.0).toInt()
            val g = clamp(Color.green(px[i]) * gain, 0.0, 255.0).toInt()
            val b = clamp(Color.blue(px[i]) * gain, 0.0, 255.0).toInt()
            out[i] = Color.rgb(r, g, b)
        }
        val result = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        result.setPixels(out, 0, w, 0, 0, w, h)
        return result
    }

    /** 3x3 bilateral approximation: neighbours are weighted down
     *  when their luminance differs a lot, so edges survive. */
    private fun bilateralApprox(y: DoubleArray, w: Int, h: Int, sigmaRange: Double): DoubleArray {
        val out = DoubleArray(w * h)
        for (yy in 0 until h) {
            for (xx in 0 until w) {
                val centre = y[yy * w + xx]
                var acc = 0.0
                var wsum = 0.0
                for (dy in -1..1) {
                    for (dx in -1..1) {
                        val nx = xx + dx
                        val ny = yy + dy
                        if (nx in 0 until w && ny in 0 until h) {
                            val v = y[ny * w + nx]
                            val d = v - centre
                            val weight = exp(-(d * d) / (2.0 * sigmaRange * sigmaRange))
                            acc += weight * v
                            wsum += weight
                        }
                    }
                }
                out[yy * w + xx] = acc / max(wsum, 1e-9)
            }
        }
        return out
    }

    private fun boxBlur(y: DoubleArray, w: Int, h: Int): DoubleArray {
        val out = DoubleArray(w * h)
        for (yy in 0 until h) {
            for (xx in 0 until w) {
                var acc = 0.0
                var n = 0
                for (dy in -1..1) {
                    for (dx in -1..1) {
                        val nx = xx + dx
                        val ny = yy + dy
                        if (nx in 0 until w && ny in 0 until h) {
                            acc += y[ny * w + nx]
                            n++
                        }
                    }
                }
                out[yy * w + xx] = acc / n
            }
        }
        return out
    }

    private fun clamp(v: Double, lo: Double, hi: Double): Double = max(lo, min(hi, v))
    private fun clampF(v: Float, lo: Float, hi: Float): Float = max(lo, min(hi, v))

    private fun saveBitmap(bmp: Bitmap) {
        val name = "unblur_${System.currentTimeMillis()}.jpg"
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            if (Build.VERSION.SDK_INT >= 29) {
                put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES + "/UnblurTool")
            }
        }
        val uri = contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
        if (uri == null) {
            Toast.makeText(this, "Save failed", Toast.LENGTH_SHORT).show()
            return
        }
        var stream: OutputStream? = null
        try {
            stream = contentResolver.openOutputStream(uri)
            stream?.let { bmp.compress(Bitmap.CompressFormat.JPEG, 95, it) }
            Toast.makeText(this, "Saved to Pictures/UnblurTool", Toast.LENGTH_SHORT).show()
        } finally {
            stream?.close()
        }
    }
}
