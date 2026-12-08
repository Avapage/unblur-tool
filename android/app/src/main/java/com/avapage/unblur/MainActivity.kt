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
import android.provider.MediaStore
import android.widget.Button
import android.widget.ImageView
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import java.io.OutputStream
import kotlin.math.max
import kotlin.math.min

/**
 * Single activity deblur tool.
 * Classical unsharp masking on Bitmap pixels, no external APIs,
 * no generative AI. On API 31+ the preview could also use
 * RenderEffect, but the pixel path works on every supported device
 * and gives identical results when saving, so it is used for both.
 */
class MainActivity : Activity() {

    private var original: Bitmap? = null
    private lateinit var preview: ImageView
    private lateinit var strengthLabel: TextView
    private lateinit var saveButton: Button

    private val pickCode = 42

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        preview = findViewById(R.id.preview)
        strengthLabel = findViewById(R.id.strengthLabel)
        saveButton = findViewById(R.id.saveButton)
        val slider = findViewById<SeekBar>(R.id.strengthSlider)

        findViewById<Button>(R.id.pickButton).setOnClickListener {
            val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                type = "image/*"
            }
            startActivityForResult(intent, pickCode)
        }

        slider.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(bar: SeekBar, progress: Int, fromUser: Boolean) {
                strengthLabel.text = "Strength: %.1f".format(progress / 100.0)
                applyPreview(progress / 100.0)
            }
            override fun onStartTrackingTouch(bar: SeekBar) {}
            override fun onStopTrackingTouch(bar: SeekBar) {}
        })

        saveButton.setOnClickListener {
            val src = original ?: return@setOnClickListener
            val strength = slider.progress / 100.0
            val out = unsharp(src, strength)
            saveBitmap(out)
        }
    }

    @Deprecated("kept simple for a single activity sample")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != pickCode || resultCode != RESULT_OK) return
        val uri: Uri = data?.data ?: return
        contentResolver.openInputStream(uri)?.use { stream ->
            val bmp = BitmapFactory.decodeStream(stream)
            if (bmp != null) {
                // Work on a downscaled copy so big photos stay fast on device.
                original = downscale(bmp, 2048)
                saveButton.isEnabled = true
                applyPreview(1.0)
            }
        }
    }

    private fun applyPreview(strength: Double) {
        val src = original ?: return
        preview.setImageBitmap(unsharp(src, strength))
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
     * Unsharp mask: out = in + amount * (in - blurred).
     * The blur is a 3x3 box blur applied twice, a cheap Gaussian
     * approximation. The correction is clamped for contrast limiting.
     */
    fun unsharp(src: Bitmap, amount: Double): Bitmap {
        if (amount <= 0.0) return src.copy(Bitmap.Config.ARGB_8888, false)
        val w = src.width
        val h = src.height
        val px = IntArray(w * h)
        src.getPixels(px, 0, w, 0, 0, w, h)
        val blurred = boxBlur(boxBlur(px, w, h), w, h)
        val out = IntArray(w * h)
        val limit = 60.0
        for (i in px.indices) {
            val r = sharpenChannel(Color.red(px[i]), Color.red(blurred[i]), amount, limit)
            val g = sharpenChannel(Color.green(px[i]), Color.green(blurred[i]), amount, limit)
            val b = sharpenChannel(Color.blue(px[i]), Color.blue(blurred[i]), amount, limit)
            out[i] = Color.rgb(r, g, b)
        }
        val result = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        result.setPixels(out, 0, w, 0, 0, w, h)
        return result
    }

    private fun sharpenChannel(value: Int, blurredValue: Int, amount: Double, limit: Double): Int {
        val correction = max(-limit, min(limit, (value - blurredValue).toDouble()))
        return max(0, min(255, (value + amount * correction).toInt()))
    }

    private fun boxBlur(px: IntArray, w: Int, h: Int): IntArray {
        val out = IntArray(w * h)
        for (y in 0 until h) {
            for (x in 0 until w) {
                var r = 0; var g = 0; var b = 0; var n = 0
                for (dy in -1..1) {
                    for (dx in -1..1) {
                        val xx = x + dx; val yy = y + dy
                        if (xx in 0 until w && yy in 0 until h) {
                            val c = px[yy * w + xx]
                            r += Color.red(c); g += Color.green(c); b += Color.blue(c); n++
                        }
                    }
                }
                out[y * w + x] = Color.rgb(r / n, g / n, b / n)
            }
        }
        return out
    }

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
