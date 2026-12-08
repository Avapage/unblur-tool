package com.avapage.unblur

import android.app.Activity
import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.widget.Button
import android.widget.ImageView
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import java.io.OutputStream
import java.util.concurrent.Executors
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

/**
 * Single activity deblur tool, v2 (responsiveness fix in 0.2.1).
 *
 * Classical pipeline mirroring the Python engine as far as Bitmap
 * pixel code reasonably allows:
 *   1. Edge preserving denoise pre pass on luminance (a 3x3 bilateral
 *      approximation) so sharpening does not amplify noise.
 *   2. Multi scale detail enhancement on luminance only: detail
 *      layers from two blur scales, fine detail boosted more than
 *      coarse, each layer clamped against halos.
 *   3. The result is applied to RGB as a per pixel gain ratio, so
 *      colour ratios (and therefore hue) are preserved.
 * The FFT deconvolution stage of the Python engine (Wiener and
 * Richardson-Lucy with an explicit PSF) is not mirrored here; on
 * device it is approximated by the multi scale unsharp detail stage.
 *
 * Responsiveness (0.2.1): all decoding and pixel work runs on a
 * single background executor, never on the UI thread. The preview
 * processes a copy capped at PREVIEW_MAX px on the long side, the
 * slider is debounced and stale jobs are dropped by a generation
 * counter, and only Save runs the pipeline at full resolution.
 *
 * Heavy blur lane: if the asset nafnet_gopro_width32_fp16.onnx is
 * present in assets, a future build with ONNX Runtime Mobile can run
 * NAFNet locally. This build bundles no inference runtime and no
 * weights, so the heavy button reports that and falls back to the
 * classical pipeline. No cloud calls, no generative APIs.
 */
class MainActivity : Activity() {

    private var original: Bitmap? = null
    private var previewSource: Bitmap? = null
    private lateinit var preview: ImageView
    private lateinit var strengthLabel: TextView
    private lateinit var statusLabel: TextView
    private lateinit var saveButton: Button

    private val pickCode = 42
    private val aiModelAsset = "nafnet_gopro_width32_fp16.onnx"

    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())

    @Volatile
    private var jobGen = 0

    @Volatile
    private var destroyed = false

    private var pendingPreview: Runnable? = null

    companion object {
        private const val FULL_MAX = 2048
        private const val PREVIEW_MAX = 1024
        private const val DEBOUNCE_MS = 180L
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        preview = findViewById(R.id.preview)
        strengthLabel = findViewById(R.id.strengthLabel)
        statusLabel = findViewById(R.id.statusLabel)
        saveButton = findViewById(R.id.saveButton)
        val slider = findViewById<SeekBar>(R.id.strengthSlider)

        findViewById<Button>(R.id.pickButton).setOnClickListener {
            val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                type = "image/*"
            }
            startActivityForResult(intent, pickCode)
        }

        findViewById<Button>(R.id.heavyButton).setOnClickListener {
            if (original == null) return@setOnClickListener
            val hasModel = try {
                assets.list("")?.contains(aiModelAsset) == true
            } catch (e: Exception) {
                false
            }
            if (hasModel) {
                Toast.makeText(
                    this,
                    "AI model found, but this build has no ONNX runtime bundled. Using the classical pipeline.",
                    Toast.LENGTH_LONG
                ).show()
            } else {
                Toast.makeText(
                    this,
                    "Heavy blur AI model not bundled (see models/README). Using the classical pipeline.",
                    Toast.LENGTH_LONG
                ).show()
            }
            applyPreview(slider.progress / 100.0)
        }

        slider.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(bar: SeekBar, progress: Int, fromUser: Boolean) {
                strengthLabel.text = "Strength: %.1f".format(progress / 100.0)
                if (fromUser) schedulePreview(progress / 100.0)
            }
            override fun onStartTrackingTouch(bar: SeekBar) {}
            override fun onStopTrackingTouch(bar: SeekBar) {
                pendingPreview?.let { mainHandler.removeCallbacks(it) }
                applyPreview(bar.progress / 100.0)
            }
        })

        saveButton.setOnClickListener {
            val src = original ?: return@setOnClickListener
            val strength = slider.progress / 100.0
            setStatus("Processing full resolution...")
            saveButton.isEnabled = false
            executor.execute {
                val out = pipeline(src, strength)
                mainHandler.post {
                    if (!destroyed) {
                        saveBitmap(out)
                        setStatus("Saved")
                    }
                    saveButton.isEnabled = true
                }
            }
        }
    }

    override fun onDestroy() {
        destroyed = true
        jobGen++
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
                    saveButton.isEnabled = true
                    applyPreview(1.0)
                } else {
                    setStatus("Could not load that image")
                }
            }
        }
    }

    private fun setStatus(text: String) {
        statusLabel.text = text
    }

    /** Debounced preview: dragging the slider does not queue a full
     *  pipeline pass per tick, only the last position is processed. */
    private fun schedulePreview(strength: Double) {
        pendingPreview?.let { mainHandler.removeCallbacks(it) }
        val task = Runnable { applyPreview(strength) }
        pendingPreview = task
        mainHandler.postDelayed(task, DEBOUNCE_MS)
    }

    private fun applyPreview(strength: Double) {
        val src = previewSource ?: return
        val gen = ++jobGen
        setStatus("Processing...")
        executor.execute {
            val out = pipeline(src, strength)
            mainHandler.post {
                if (gen != jobGen) return@post // a newer job superseded this one
                preview.setImageBitmap(out)
                setStatus("Done")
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

    /**
     * The v2 classical pipeline on Bitmap pixels.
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
        // Stage 2: multi scale detail on luminance. Fine detail from
        // the small blur, coarse detail from the large blur, fine
        // gained higher, both clamped.
        val blurSmall = boxBlur(boxBlur(y, w, h), w, h)
        val blurLarge = boxBlur(boxBlur(blurSmall, w, h), w, h)
        val out = IntArray(w * h)
        for (i in px.indices) {
            val fine = clamp(y[i] - blurSmall[i], -40.0, 40.0)
            val coarse = clamp(blurSmall[i] - blurLarge[i], -60.0, 60.0)
            val yNew = y[i] + strength * (0.9 * fine + 0.45 * coarse)
            val gain = clamp(yNew / max(y[i], 1.0), 0.7, 1.4)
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
