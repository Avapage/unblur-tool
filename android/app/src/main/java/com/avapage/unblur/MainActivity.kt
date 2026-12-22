package com.avapage.unblur

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.ContentValues
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Rect
import android.media.ExifInterface
import android.net.Uri
import android.app.AlertDialog
import android.content.res.Configuration
import android.os.Bundle
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.text.style.RelativeSizeSpan
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.view.MotionEvent
import android.view.ViewConfiguration
import android.view.accessibility.AccessibilityNodeInfo
import android.view.View
import android.widget.Button
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.google.android.material.button.MaterialButtonToggleGroup
import com.google.android.material.card.MaterialCardView
import com.google.android.material.color.DynamicColors
import com.google.android.material.color.MaterialColors
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.google.android.material.slider.Slider
import java.nio.FloatBuffer
import java.util.concurrent.Executors
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Single activity deblur tool, v6 (0.6.0).
 *
 * Six methods, chosen by the user in the radio group, each with a
 * short description under the group:
 *
 * 1. CLASSICAL (manual enhancement): multi scale detail boost on
 *    luminance. Fast, but it is sharpening, not true deblurring.
 * 2. MATH (manual method, pure calculation): true deconvolution
 *    with a Gaussian kernel. Blind blur sigma estimation (reblur
 *    gradient ratio), Immerkaer noise estimation, Wiener
 *    deconvolution in the frequency domain (own radix-2 FFT),
 *    then Richardson-Lucy iterations, applied through an edge
 *    mask so smooth areas are not ringed.
 * 3. DEFOCUS (manual method, pure calculation): same engine with
 *    the true defocus kernel, a disk. Out of focus blur is a
 *    disk, and the Gaussian method gains nothing on it (measured
 *    at disk radius 6 and 8), while the disk inverts it when the
 *    radius is right (radius 6: 26.72 to 28.96 PSNR). The radius
 *    slider has a fast Wiener-only preview for dialling in.
 * 4. AI: NAFNet GoPro width32 through ONNX Runtime, weights
 *    bundled by the release workflow (sha256 pinned). Best for
 *    motion blur: verified 23.65 to 30.01 PSNR on a real photo.
 * 5. AI_DEFOCUS: Restormer single image defocus (DPDD) through
 *    ONNX Runtime, FP16 weights converted for this project and
 *    fetched by the workflow from the repo's models-v1 release
 *    (sha256 pinned). No settings, it infers the blur: matched
 *    the perfect radius disk result in tests (radius 6: 26.72
 *    to 28.78), and at large radii (14 to 26, manual focus
 *    error territory) it is the only lane that still gains,
 *    because the disk calculation collapses there. Stacking
 *    tricks were measured and rejected: a second Restormer
 *    pass, flip averaged runs, a sharpening finish and a
 *    residual disk pass all scored at or below the single
 *    pass. Slow, capped at 2048 px, tiled at 256.
 * 6. AI_SHARPEN: AI pass, then a light classical pass.
 *
 * Preview shows a before and after comparison: a split view
 * (BEFORE | AFTER) toggled by the compare button, and holding a
 * finger on the main preview shows the original while held.
 *
 * All work runs on a background executor. No cloud calls, no
 * generative APIs, no content filters: the app processes
 * whatever image the user picks, locally.
 */
class MainActivity : AppCompatActivity() {

    private enum class Method { ENHANCE, CLASSICAL, MATH, DEFOCUS, AI, AI_DEFOCUS, DEFOCUS_MAX, AI_SHARPEN }

    private var original: Bitmap? = null
    private var previewSource: Bitmap? = null
    private var lastResult: Bitmap? = null

    /** Fingerprint of the settings that produced lastResult in a
     *  full (non-fast) run. Save compares it against the current
     *  settings: on a match it writes lastResult directly instead
     *  of re-running the whole process from zero. */
    private var resultKey: String? = null

    private fun keyFor(
        chosen: Method,
        strength: Double,
        radius: Double,
        scale: Double?
    ): String {
        val srcId = System.identityHashCode(previewSource)
        val radiusPart = if (chosen == Method.DEFOCUS) radius else 0.0
        val scalePart = if (chosen == Method.ENHANCE) scale else null
        return "${chosen.name}|$strength|$radiusPart|$scalePart|$srcId"
    }

    /** Methods that actually consume the strength slider. */
    private fun usesStrength(m: Method): Boolean =
        m == Method.CLASSICAL || m == Method.MATH ||
            m == Method.DEFOCUS || m == Method.AI_SHARPEN
    private var method: Method = Method.ENHANCE
    private var compareOn: Boolean = false
    private var busy: Boolean = false
    private var currentUri: String? = null
    private var currentIsSample: Boolean = false
    private var termsDialog: AlertDialog? = null
    private var legalDialog: AlertDialog? = null

    private lateinit var preview: ImageView
    private lateinit var previewBox: View
    private lateinit var wipeView: CompareWipeView
    private lateinit var beforeView: ImageView
    private lateinit var afterView: ImageView
    private lateinit var strengthLabel: TextView
    private lateinit var statusLabel: TextView
    private lateinit var methodDesc: TextView
    private lateinit var saveButton: Button
    private lateinit var processButton: Button
    private lateinit var compareButton: Button
    private lateinit var zoomButton: Button
    private var zoomFill: Boolean = false
    private lateinit var slider: Slider
    private lateinit var radiusLabel: TextView
    private lateinit var radiusSlider: Slider
    private lateinit var scaleLabel: TextView
    private lateinit var progressBar: LinearProgressIndicator
    private lateinit var cancelButton: Button
    private lateinit var progressFloat: View
    private lateinit var percentChip: TextView
    private lateinit var originalPill: View
    private lateinit var statusIcon: ImageView
    private lateinit var methodCard: View
    private lateinit var scrollContent: View
    private var statusShownOnce: Boolean = false
    private lateinit var emptyHint: View
    private lateinit var statusCard: MaterialCardView
    private lateinit var changeChip: View
    private lateinit var previewFrame: FrameLayout
    private lateinit var compareBox: FrameLayout
    private lateinit var methodGroup: RadioGroup
    private lateinit var scaleGroup: MaterialButtonToggleGroup
    private lateinit var adjustCard: View
    private lateinit var sampleButton: Button
    private var previewDownAt: Long = 0L
    private var peeking: Boolean = false
    private val peekRunnable = Runnable {
        val src = previewSource
        if (src != null && lastResult != null) {
            preview.setImageBitmap(src)
            originalPill.visibility = View.VISIBLE
            fadeIn(originalPill, 120)
            preview.performHapticFeedback(
                android.view.HapticFeedbackConstants.LONG_PRESS
            )
            peeking = true
        }
    }

    private var blurRadius: Double = 5.0

    /** Advanced override for the Enhance downscale step:
     *  null means Auto (sharpness check decides). */
    private var scaleOverride: Double? = null

    @Volatile
    private var cancelRequested: Boolean = false

    /** Which execution provider the last AI session actually
     *  got ("NNAPI" or "CPU"), so the screen can say what ran
     *  instead of falling back silently. */
    private val backendByAsset =
        java.util.concurrent.ConcurrentHashMap<String, String>()

    private fun backendNote(asset: String?): String {
        val b = asset?.let { backendByAsset[it] } ?: return ""
        return if (b.isEmpty()) "" else " on $b"
    }

    private fun assetFor(chosen: Method): String? = when (chosen) {
        Method.ENHANCE -> esrganAsset
        Method.AI, Method.AI_SHARPEN -> aiModelAsset
        Method.AI_DEFOCUS, Method.DEFOCUS_MAX -> defocusModelAsset
        else -> null
    }

    private val TERMS_VERSION = 1

    private val TERMS_SUMMARY = """
        By tapping I agree you accept the Terms of Use and Privacy
        Policy of Unblur Tool:

        1. Only process images you have the right to process,
        including consent of identifiable people where required.
        2. AI methods reconstruct plausible detail, not proven
        detail. Output is not an authentic record and must not be
        used as forensic, medical, legal or journalistic
        evidence.
        3. The app collects no data, declares no permissions and
        works fully offline on this device.
        4. Provided "as is", without warranty and with liability
        limited as the full terms state. Keep your originals;
        they are never overwritten.

        Full texts: tap Full terms, or see TERMS.md and
        PRIVACY.md in the project repository.
    """.trimIndent()

    private val TERMS_FULL = """
        1. Licence. The source code is MIT licensed. Bundled
        models and libraries keep their own licences (Restormer
        and NAFNet MIT, Real-ESRGAN BSD 3-Clause, ONNX Runtime
        MIT, Material, AndroidX and Kotlin Apache 2.0), listed
        in THIRD_PARTY_NOTICES.md and the in-app Privacy and
        licences screen.

        2. Your images, your responsibility. You may only process
        images you have the right to process, including consent
        of identifiable people pictured where the law requires
        it. You are responsible for complying with all laws that
        apply to your use and output.

        3. Output limits. Deblurring cannot recover information
        that blur destroyed. Classical methods invert a blur
        model; AI methods reconstruct plausible detail that may
        not have been in the scene. Do not present output as an
        authentic record or use it for forensic, medical, legal
        or journalistic evidence.

        4. Privacy. No data is collected, no account exists, the
        app declares no INTERNET permission and contains no
        network code. Photos are processed on this device. The
        only stored value is your acceptance of these terms, kept
        on this device. Saved results are new files and do not
        copy the original EXIF metadata.

        5. No warranty. Provided "as is" without warranty of any
        kind, express or implied.

        6. Limitation of liability. To the maximum extent
        permitted by law the developer is not liable for claims
        or damages arising from use of the software or output.

        7. Trademarks belong to their owners; mention is for
        attribution only, not endorsement.

        8. No support obligation. The software is provided
        without any obligation to maintain, update or support it.

        9. Takedown. Rights holders who believe the project
        infringes their rights can report it through the project
        repository issues.

        10. Changes and governing law. These terms may change;
        the current version lives in TERMS.md and PRIVACY.md in
        the project repository, and a material change asks for
        acceptance again. Governed by the laws of Indonesia.
    """.trimIndent()

    private val LEGAL_NOTICE = """
        Privacy: this app collects no data. It declares no
        permissions, contains no network code, and processes every
        photo on this device. Saved results are new files in
        Pictures/UnblurTool; originals are never modified, and
        saved files do not copy the original EXIF metadata.

        Your responsibility: only process images you have the
        right to process. AI methods reconstruct plausible detail,
        not proven detail, so output is not an authentic record
        and must not be used as forensic, medical or legal
        evidence.

        Licences: this app is MIT licensed. Bundled AI models:
        Restormer (Zamir et al., MIT), NAFNet (Chen et al., MIT),
        Real-ESRGAN (Wang et al., BSD 3-Clause). Libraries: ONNX
        Runtime (Microsoft, MIT), Material Components and
        AndroidX (Apache 2.0), Kotlin (Apache 2.0). Full texts:
        THIRD_PARTY_NOTICES.md in the project repository.

        Provided "as is", without warranty of any kind.
    """.trimIndent()

    private val methodLabels = mapOf(
        Method.ENHANCE to "Enhance",
        Method.CLASSICAL to "Classical sharpen",
        Method.MATH to "Mathematical deblur",
        Method.DEFOCUS to "Defocus fix",
        Method.AI to "AI deblur",
        Method.AI_DEFOCUS to "AI defocus fix",
        Method.DEFOCUS_MAX to "AI defocus MAX",
        Method.AI_SHARPEN to "AI + sharpen"
    )

    private val pickCode = 42
    private val aiModelAsset = "nafnet_gopro_width32_fp16.onnx"
    private val defocusModelAsset = "restormer_defocus_fp16.onnx"
    private val esrganAsset = "realesr_general_x4v3.onnx"
    private val x4plusAsset = "realesrgan_x4plus_fp16.onnx"

    private val executor = Executors.newSingleThreadExecutor()
    private val mainHandler = Handler(Looper.getMainLooper())

    @Volatile
    private var jobGen = 0

    @Volatile
    private var destroyed = false

    private var pendingPreview: Runnable? = null

    private var ortEnv: OrtEnvironment? = null
    private val ortSessions =
        java.util.concurrent.ConcurrentHashMap<String, OrtSession>()

    companion object {
        private const val FULL_MAX = 2048
        private const val PREVIEW_MAX = 1024
        private const val AI_MAX = 1280
        private const val DEFOCUS_AI_MAX = 2048
        private const val MATH_MAX = 1024
        private const val DEBOUNCE_MS = 180L
    }

    private val descriptions = mapOf(
        Method.ENHANCE to "Main mode, fully automatic: a sharpness check picks " +
            "the working scale (50%, or 35% for very soft photos, unless " +
            "overridden in Adjust), Real-ESRGAN x4 rebuilds detail, and the " +
            "result is resized back to the loaded size. Photos load at up " +
            "to 2048 px. Best first try for soft photos. Offline, slow.",
        Method.CLASSICAL to "Fast detail boost for slight softness. " +
            "Sharpening, not true deblurring.",
        Method.MATH to "Pure calculation, Gaussian kernel, blind blur " +
            "estimation. For mild softness, up to 1024 px. Strength 2 or " +
            "higher runs a second pass.",
        Method.DEFOCUS to "Pure calculation with the true defocus disk kernel. " +
            "Best for mild to moderate blur (radius up to about 10). Drag the " +
            "radius slider until the edges snap, then tap Enhance photo. " +
            "Up to 1024 px.",
        Method.AI to "NAFNet, for motion blur smeared one way (camera shake). " +
            "Offline, up to 1280 px, slow.",
        Method.AI_DEFOCUS to "Restormer, trained on real out of focus photos. " +
            "One tap, no settings. Strongest faithful lane at every blur size " +
            "tested. " +
            "Offline, up to 2048 px, slow.",
        Method.DEFOCUS_MAX to "Two models in sequence: Restormer removes the " +
            "defocus, then Real-ESRGAN x4plus rebuilds texture and the result " +
            "is resized back. On heavy blur it measured 15 to 20 times the " +
            "edge energy of Restormer alone, the sharpest-looking output in " +
            "the app, but the finest detail is synthesised, not recovered. " +
            "Offline, up to 1024 px, very slow.",
        Method.AI_SHARPEN to "NAFNet pass plus a light sharpen, for motion " +
            "blur that also needs crispness. Slower than AI deblur."
    )

    override fun onCreate(savedInstanceState: Bundle?) {
        // Material You: adopt the wallpaper palette where the
        // system offers one (Android 12+); the brand scheme in
        // themes.xml covers everything older.
        DynamicColors.applyToActivityIfAvailable(this)
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        window.statusBarColor = Color.TRANSPARENT
        window.navigationBarColor = Color.TRANSPARENT
        val night = (resources.configuration.uiMode and
            Configuration.UI_MODE_NIGHT_MASK) ==
            Configuration.UI_MODE_NIGHT_YES
        WindowInsetsControllerCompat(window, window.decorView).apply {
            isAppearanceLightStatusBars = !night
            isAppearanceLightNavigationBars = !night
        }
        setContentView(R.layout.activity_main)
        val root = findViewById<View>(R.id.rootLayout)
        val stickyBar = findViewById<View>(R.id.stickyBar)
        ViewCompat.setOnApplyWindowInsetsListener(root) { v, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            val side = resources.getDimensionPixelSize(R.dimen.screen_padding)
            val edge = resources.getDimensionPixelSize(R.dimen.bar_padding)
            v.setPadding(side, bars.top + edge, side, 0)
            stickyBar.setPadding(side, edge, side, bars.bottom + edge)
            insets
        }

        preview = findViewById(R.id.preview)
        previewBox = findViewById(R.id.previewBox)
        wipeView = findViewById(R.id.wipeView)
        beforeView = findViewById(R.id.beforeView)
        afterView = findViewById(R.id.afterView)
        strengthLabel = findViewById(R.id.strengthLabel)
        statusLabel = findViewById(R.id.statusLabel)
        methodDesc = findViewById(R.id.methodDesc)
        saveButton = findViewById(R.id.saveButton)
        processButton = findViewById(R.id.processButton)
        compareButton = findViewById(R.id.compareButton)
        zoomButton = findViewById(R.id.zoomButton)
        zoomButton.setOnClickListener {
            zoomFill = !zoomFill
            val st = if (zoomFill) ImageView.ScaleType.CENTER_CROP
                else ImageView.ScaleType.FIT_CENTER
            preview.scaleType = st
            beforeView.scaleType = st
            afterView.scaleType = st
            zoomButton.text = if (zoomFill) "Zoom: fill" else "Zoom: fit"
        }
        slider = findViewById(R.id.strengthSlider)
        radiusLabel = findViewById(R.id.radiusLabel)
        radiusSlider = findViewById(R.id.radiusSlider)
        scaleLabel = findViewById(R.id.scaleLabel)
        progressBar = findViewById(R.id.progressBar)
        cancelButton = findViewById(R.id.cancelButton)
        progressFloat = findViewById(R.id.progressFloat)
        percentChip = findViewById(R.id.percentChip)
        originalPill = findViewById(R.id.originalPill)
        statusIcon = findViewById(R.id.statusIcon)
        methodCard = findViewById(R.id.methodCard)
        scrollContent = findViewById(R.id.scrollContent)
        emptyHint = findViewById(R.id.emptyHint)
        statusCard = findViewById(R.id.statusCard)
        changeChip = findViewById(R.id.changeChip)
        previewFrame = findViewById(R.id.previewFrame)
        compareBox = findViewById(R.id.compareBox)
        methodGroup = findViewById(R.id.methodGroup)
        scaleGroup = findViewById(R.id.scaleGroup)
        adjustCard = findViewById(R.id.adjustCard)
        sampleButton = findViewById(R.id.sampleButton)
        // Dashed empty-state border follows dynamic color like
        // every other surface.
        (emptyHint.background as? android.graphics.drawable.GradientDrawable)
            ?.mutate()
            ?.let { it as android.graphics.drawable.GradientDrawable }
            ?.setStroke(
                (1.5f * resources.displayMetrics.density).toInt(),
                MaterialColors.getColor(
                    this,
                    com.google.android.material.R.attr.colorOutlineVariant,
                    Color.GRAY
                ),
                7f * resources.displayMetrics.density,
                5f * resources.displayMetrics.density
            )
        changeChip.setOnClickListener { openPicker() }
        styleMethodLabels()
        val pillColor = MaterialColors.getColor(
            this,
            com.google.android.material.R.attr.colorSurfaceContainerHigh,
            Color.GRAY
        )
        val pillTint = ColorStateList.valueOf(
            Color.argb(
                235, Color.red(pillColor),
                Color.green(pillColor), Color.blue(pillColor)
            )
        )
        for (id in listOf(
            R.id.beforeLabel, R.id.afterLabel,
            R.id.changeChip, R.id.originalPill
        )) {
            findViewById<TextView>(id).backgroundTintList = pillTint
        }
        slider.setLabelFormatter { value ->
            "%.1f".format(value.toInt() / 100.0)
        }
        radiusSlider.setLabelFormatter { value ->
            "%.1f".format((value.toInt() + 4) / 2.0)
        }
        cancelButton.setOnClickListener {
            cancelRequested = true
            jobGen++
            showProgress(false)
            setBusy(false)
            setStatus("Cancelled")
        }

        findViewById<Button>(R.id.legalButton).setOnClickListener {
            legalDialog = AlertDialog.Builder(this)
                .setTitle("Privacy and licences")
                .setMessage(LEGAL_NOTICE)
                .setPositiveButton("Close", null)
                .show()
        }
        requireTermsAcceptance()

        sampleButton.setOnClickListener { loadSample() }

        val group = findViewById<RadioGroup>(R.id.methodGroup)
        group.setOnCheckedChangeListener { _, checkedId ->
            method = when (checkedId) {
                R.id.methodMath -> Method.MATH
                R.id.methodDefocus -> Method.DEFOCUS
                R.id.methodAi -> Method.AI
                R.id.methodAiDefocus -> Method.AI_DEFOCUS
                R.id.methodDefocusMax -> Method.DEFOCUS_MAX
                R.id.methodAiSharpen -> Method.AI_SHARPEN
                R.id.methodClassical -> Method.CLASSICAL
                else -> Method.ENHANCE
            }
            if (!reducedMotion()) {
                android.transition.TransitionManager
                    .beginDelayedTransition(
                        scrollContent as android.view.ViewGroup,
                        android.transition.AutoTransition()
                            .setDuration(250)
                    )
            }
            methodDesc.text = descriptions[method]
            fadeIn(methodDesc, 150)
            val radiusVis = if (method == Method.DEFOCUS) View.VISIBLE else View.GONE
            radiusLabel.visibility = radiusVis
            radiusSlider.visibility = radiusVis
            val scaleVis = if (method == Method.ENHANCE) View.VISIBLE else View.GONE
            scaleLabel.visibility = scaleVis
            scaleGroup.visibility = scaleVis
            val strengthVis = if (usesStrength(method)) View.VISIBLE else View.GONE
            strengthLabel.visibility = strengthVis
            slider.visibility = strengthVis
            // No Adjust card at all when the method has no settings.
            adjustCard.visibility = if (
                usesStrength(method) || method == Method.ENHANCE
            ) View.VISIBLE else View.GONE
            if (previewSource != null && method == Method.CLASSICAL) processPreview()
            if (previewSource != null && method == Method.DEFOCUS) processPreview(fast = true)
        }
        methodDesc.text = descriptions[Method.ENHANCE]

        scaleGroup
            .addOnButtonCheckedListener { _, checkedId, isChecked ->
                if (isChecked) {
                    scaleOverride = when (checkedId) {
                        R.id.scale50 -> 0.5
                        R.id.scale35 -> 0.35
                        else -> null
                    }
                }
            }

        radiusSlider.addOnChangeListener { _, value, fromUser ->
            blurRadius = (value.toInt() + 4) / 2.0
            radiusLabel.text = "Blur radius: %.1f".format(blurRadius)
            if (fromUser && method == Method.DEFOCUS) schedulePreview(fast = true)
        }
        radiusSlider.addOnSliderTouchListener(object : Slider.OnSliderTouchListener {
            override fun onStartTrackingTouch(slider: Slider) {}
            override fun onStopTrackingTouch(slider: Slider) {
                if (method == Method.DEFOCUS && previewSource != null) {
                    pendingPreview?.let { mainHandler.removeCallbacks(it) }
                    processPreview()
                }
            }
        })

        processButton.setOnClickListener {
            if (previewSource != null) processPreview()
        }

        compareButton.setOnClickListener {
            val result = lastResult
            val src = previewSource
            if (result == null || src == null) {
                Toast.makeText(
                    this, "Enhance a photo first, then compare",
                    Toast.LENGTH_SHORT
                ).show()
                return@setOnClickListener
            }
            setCompare(!compareOn)
        }

        // Empty state: tap the preview to pick a photo. Loaded:
        // hold to peek at the original, nothing else; replacing
        // the photo is the Change photo chip's job.
        val touchSlop = ViewConfiguration.get(this).scaledTouchSlop
        var downX = 0f
        var downY = 0f
        var gestureCancelled = false
        preview.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    previewDownAt = event.eventTime
                    downX = event.x
                    downY = event.y
                    gestureCancelled = false
                    peeking = false
                    preview.postDelayed(peekRunnable, 300)
                }
                MotionEvent.ACTION_MOVE -> {
                    if (!gestureCancelled &&
                        (kotlin.math.abs(event.x - downX) > touchSlop ||
                            kotlin.math.abs(event.y - downY) > touchSlop)
                    ) {
                        gestureCancelled = true
                        preview.removeCallbacks(peekRunnable)
                    }
                }
                MotionEvent.ACTION_UP -> {
                    preview.removeCallbacks(peekRunnable)
                    if (peeking) {
                        lastResult?.let { preview.setImageBitmap(it) }
                        originalPill.visibility = View.GONE
                        peeking = false
                    } else if (!gestureCancelled && previewSource == null &&
                        event.eventTime - previewDownAt < 300
                    ) {
                        openPicker()
                    }
                }
                MotionEvent.ACTION_CANCEL -> {
                    gestureCancelled = true
                    preview.removeCallbacks(peekRunnable)
                    if (peeking) {
                        lastResult?.let { preview.setImageBitmap(it) }
                        originalPill.visibility = View.GONE
                        peeking = false
                    }
                }
            }
            true
        }
        // TalkBack equivalent of hold-to-peek.
        preview.accessibilityDelegate = object : View.AccessibilityDelegate() {
            override fun onInitializeAccessibilityNodeInfo(
                host: View,
                info: AccessibilityNodeInfo
            ) {
                super.onInitializeAccessibilityNodeInfo(host, info)
                if (previewSource == null) {
                    info.addAction(
                        AccessibilityNodeInfo.AccessibilityAction.ACTION_CLICK
                    )
                }
                if (lastResult != null) {
                    info.addAction(
                        AccessibilityNodeInfo.AccessibilityAction(
                            R.id.peek_action,
                            if (peeking) "Show result" else "Peek at original"
                        )
                    )
                }
            }

            override fun performAccessibilityAction(
                host: View,
                action: Int,
                args: Bundle?
            ): Boolean {
                if (action ==
                    AccessibilityNodeInfo.AccessibilityAction.ACTION_CLICK.id &&
                    previewSource == null
                ) {
                    openPicker()
                    return true
                }
                if (action == R.id.peek_action) {
                    if (peeking) {
                        lastResult?.let { preview.setImageBitmap(it) }
                        originalPill.visibility = View.GONE
                        peeking = false
                    } else {
                        previewSource?.let { preview.setImageBitmap(it) }
                        peeking = true
                    }
                    return true
                }
                return super.performAccessibilityAction(host, action, args)
            }
        }

        slider.addOnChangeListener { _, value, fromUser ->
            strengthLabel.text = "Strength: %.1f".format(value.toInt() / 100.0)
            if (fromUser && method == Method.CLASSICAL) schedulePreview()
        }
        slider.addOnSliderTouchListener(object : Slider.OnSliderTouchListener {
            override fun onStartTrackingTouch(slider: Slider) {}
            override fun onStopTrackingTouch(slider: Slider) {
                if (usesStrength(method) && previewSource != null) {
                    pendingPreview?.let { mainHandler.removeCallbacks(it) }
                    processPreview()
                }
            }
        })

        saveButton.setOnClickListener { saveCurrent() }
    }

    /** Expected full-save dimensions for a method, so a cached
     *  preview result is only reused when it already is the full
     *  output size. */
    private fun expectedSaveDims(chosen: Method): Pair<Int, Int>? {
        val src = original ?: return null
        val cap = when (chosen) {
            Method.MATH, Method.DEFOCUS, Method.DEFOCUS_MAX -> MATH_MAX
            Method.AI, Method.AI_SHARPEN -> AI_MAX
            else -> FULL_MAX
        }
        val longest = max(src.width, src.height)
        if (longest <= cap) return src.width to src.height
        val scale = cap.toDouble() / longest
        return max(1, (src.width * scale).toInt()) to
            max(1, (src.height * scale).toInt())
    }

    private fun saveCurrent() {
        val src = original ?: return
        if (busy) return
        val strength = slider.value.toInt() / 100.0
        val chosen = method
        val radius = blurRadius
        val scale = scaleOverride
        val key = keyFor(chosen, strength, radius, scale)
        val cached = lastResult
        val dims = expectedSaveDims(chosen)
        val cachedIsFull = cached != null && dims != null &&
            cached.width == dims.first && cached.height == dims.second
        setBusy(true)
        cancelRequested = false
        val gen = ++jobGen
        if (cached != null && cachedIsFull && resultKey == key) {
            executor.execute {
                val ok = saveBitmap(cached)
                mainHandler.post {
                    setBusy(false)
                    if (destroyed) return@post
                    if (ok) {
                        hapticConfirm()
                        setStatus(
                            "Saved ${cached.width} x ${cached.height} " +
                                "(${methodLabels[chosen]}" +
                                "${backendNote(assetFor(chosen))}) " +
                                "to Pictures/UnblurTool"
                        )
                    } else {
                        hapticReject()
                        setStatus("Save failed", isError = true)
                    }
                }
            }
            return
        }
        setStatus("Processing for save...")
        val tiledSave = assetFor(chosen) != null
        showProgress(true, indeterminate = !tiledSave)
        executor.execute {
            if (gen != jobGen) return@execute
            val out = try {
                runMethod(
                    src, chosen, strength, radius, scale,
                    fullRes = true,
                    onProgress = { d, t ->
                        if (gen == jobGen) reportProgress(d, t)
                    }
                ) { text ->
                    if (gen == jobGen) {
                        mainHandler.post { setStatus(text, announce = false) }
                    }
                }
            } catch (e: Throwable) {
                null
            }
            val saved = if (out != null && !cancelRequested) {
                saveBitmap(out)
            } else {
                false
            }
            mainHandler.post {
                if (gen != jobGen) return@post
                showProgress(false)
                setBusy(false)
                if (destroyed) return@post
                when {
                    cancelRequested -> setStatus("Cancelled")
                    out != null && saved -> {
                        hapticConfirm()
                        lastResult = out
                        resultKey = key
                        preview.setImageBitmap(out)
                        if (compareOn) afterView.setImageBitmap(out)
                        compareButton.isEnabled = true
                        setStatus(
                            "Saved ${out.width} x ${out.height} " +
                                "(${methodLabels[chosen]}" +
                                "${backendNote(assetFor(chosen))}) " +
                                "to Pictures/UnblurTool"
                        )
                    }
                    out != null -> {
                        hapticReject()
                        setStatus("Save failed", isError = true)
                    }
                    else -> setStatus(
                        "Failed: ${methodLabels[chosen]} could not run",
                        isError = true
                    )
                }
            }
        }
    }

    /** One busy rule for every job: controls that could queue or
     *  mutate a running job are disabled, Cancel stays live. */
    private fun setBusy(value: Boolean) {
        busy = value
        processButton.text = if (value) "Processing..." else "Enhance photo"
        val cardAlpha = if (value) 0.6f else 1f
        if (reducedMotion()) {
            methodCard.alpha = cardAlpha
            adjustCard.alpha = cardAlpha
        } else {
            methodCard.animate().alpha(cardAlpha).setDuration(150).start()
            adjustCard.animate().alpha(cardAlpha).setDuration(150).start()
        }
        processButton.isEnabled = !value && previewSource != null
        saveButton.isEnabled = !value && lastResult != null
        for (i in 0 until methodGroup.childCount) {
            methodGroup.getChildAt(i).isEnabled = !value
        }
        slider.isEnabled = !value
        radiusSlider.isEnabled = !value
        for (i in 0 until scaleGroup.childCount) {
            scaleGroup.getChildAt(i).isEnabled = !value
        }
        changeChip.isEnabled = !value
        sampleButton.isEnabled = !value
    }

    private fun reducedMotion(): Boolean =
        android.provider.Settings.Global.getFloat(
            contentResolver,
            android.provider.Settings.Global.ANIMATOR_DURATION_SCALE,
            1f
        ) == 0f

    private fun hapticConfirm() {
        if (android.os.Build.VERSION.SDK_INT >= 30) {
            window.decorView.performHapticFeedback(
                android.view.HapticFeedbackConstants.CONFIRM
            )
        } else {
            window.decorView.performHapticFeedback(
                android.view.HapticFeedbackConstants.LONG_PRESS
            )
        }
    }

    private fun hapticReject() {
        if (android.os.Build.VERSION.SDK_INT >= 30) {
            window.decorView.performHapticFeedback(
                android.view.HapticFeedbackConstants.REJECT
            )
        } else {
            window.decorView.performHapticFeedback(
                android.view.HapticFeedbackConstants.LONG_PRESS
            )
        }
    }

    private fun fadeIn(view: View, duration: Long = 200) {
        if (reducedMotion()) {
            view.alpha = 1f
            return
        }
        view.alpha = 0f
        view.animate().alpha(1f).setDuration(duration)
            .setInterpolator(
                android.view.animation.PathInterpolator(0.05f, 0.7f, 0.1f, 1f)
            )
            .start()
    }

    private fun setCompare(on: Boolean) {
        compareOn = on
        val chipParent = changeChip.parent as? android.view.ViewGroup
        if (on) {
            beforeView.setImageBitmap(previewSource)
            afterView.setImageBitmap(lastResult)
            previewBox.visibility = View.GONE
            compareBox.visibility = View.VISIBLE
            fadeIn(compareBox, 180)
            compareButton.text = "Hide compare"
            if (chipParent !== compareBox) {
                chipParent?.removeView(changeChip)
                compareBox.addView(changeChip)
            }
        } else {
            previewBox.visibility = View.VISIBLE
            fadeIn(previewBox, 180)
            compareBox.visibility = View.GONE
            compareButton.text = "Compare"
            if (chipParent !== previewFrame) {
                chipParent?.removeView(changeChip)
                previewFrame.addView(changeChip)
            }
        }
    }

    private fun loadSample() {
        setStatus("Loading sample photo...")
        executor.execute {
            val bmp = try {
                assets.open("sample.jpg").use { BitmapFactory.decodeStream(it) }
            } catch (e: Throwable) {
                null
            }
            onImageLoaded(bmp, uri = null, isSample = true)
        }
    }

    private fun loadUri(uri: Uri) {
        setStatus("Loading image...")
        executor.execute {
            val bmp = decodeSampled(uri)
            onImageLoaded(bmp, uri = uri.toString(), isSample = false)
        }
    }

    /** Bounds-first sampled decode: a 200 MP photo must not be
     *  allocated at native size just to be downscaled after. */
    private fun decodeSampled(uri: Uri): Bitmap? {
        return try {
            val bounds = BitmapFactory.Options().apply {
                inJustDecodeBounds = true
            }
            contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, bounds)
            }
            var sample = 1
            while (max(bounds.outWidth, bounds.outHeight) / (sample * 2) >= 4096) {
                sample *= 2
            }
            val opts = BitmapFactory.Options().apply { inSampleSize = sample }
            val raw = contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(stream, null, opts)
            } ?: return null
            val orientation = try {
                contentResolver.openInputStream(uri)?.use { stream ->
                    ExifInterface(stream).getAttributeInt(
                        ExifInterface.TAG_ORIENTATION,
                        ExifInterface.ORIENTATION_NORMAL
                    )
                } ?: ExifInterface.ORIENTATION_NORMAL
            } catch (e: Exception) {
                ExifInterface.ORIENTATION_NORMAL
            }
            applyOrientation(raw, orientation)
        } catch (e: Throwable) {
            null
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        outState.putString("uri", currentUri)
        outState.putBoolean("sample", currentIsSample)
        outState.putString("method", method.name)
        outState.putInt("strength", slider.value.toInt())
        outState.putDouble("radius", blurRadius)
        outState.putDouble("scale", scaleOverride ?: -1.0)
        outState.putBoolean("zoom", zoomFill)
        outState.putFloat("wipe", wipeView.fraction)
    }

    override fun onRestoreInstanceState(savedInstanceState: Bundle) {
        super.onRestoreInstanceState(savedInstanceState)
        // View state restores the widgets but not the fields
        // behind them; re-apply both from the saved values.
        val restored = try {
            Method.valueOf(
                savedInstanceState.getString("method") ?: Method.ENHANCE.name
            )
        } catch (e: Exception) {
            Method.ENHANCE
        }
        methodGroup.check(
            when (restored) {
                Method.CLASSICAL -> R.id.methodClassical
                Method.MATH -> R.id.methodMath
                Method.DEFOCUS -> R.id.methodDefocus
                Method.AI -> R.id.methodAi
                Method.AI_DEFOCUS -> R.id.methodAiDefocus
                Method.DEFOCUS_MAX -> R.id.methodDefocusMax
                Method.AI_SHARPEN -> R.id.methodAiSharpen
                Method.ENHANCE -> R.id.methodEnhance
            }
        )
        slider.value = savedInstanceState.getInt("strength", 100).toFloat()
        blurRadius = savedInstanceState.getDouble("radius", 5.0)
        radiusSlider.value = (blurRadius * 2 - 4).toFloat()
        val savedScale = savedInstanceState.getDouble("scale", -1.0)
        scaleGroup.check(
            when (savedScale) {
                0.5 -> R.id.scale50
                0.35 -> R.id.scale35
                else -> R.id.scaleAuto
            }
        )
        wipeView.fraction = savedInstanceState.getFloat("wipe", 0.5f)
        if (savedInstanceState.getBoolean("zoom", false) && !zoomFill) {
            zoomButton.performClick()
        }
        val uri = savedInstanceState.getString("uri")
        when {
            uri != null -> loadUri(Uri.parse(uri))
            savedInstanceState.getBoolean("sample", false) -> loadSample()
        }
    }

    override fun onDestroy() {
        destroyed = true
        cancelRequested = true
        jobGen++
        mainHandler.removeCallbacksAndMessages(null)
        termsDialog?.dismiss()
        legalDialog?.dismiss()
        // Close sessions on the executor thread, after any running
        // inference observes cancellation, never under it.
        executor.execute {
            for (session in ortSessions.values) {
                try { session.close() } catch (e: Exception) { }
            }
            ortSessions.clear()
        }
        executor.shutdown()
        super.onDestroy()
    }

    @Deprecated("kept simple for a single activity sample")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != pickCode || resultCode != RESULT_OK) return
        val uri: Uri = data?.data ?: return
        try {
            contentResolver.takePersistableUriPermission(
                uri, Intent.FLAG_GRANT_READ_URI_PERMISSION
            )
        } catch (e: Exception) { /* grant may not be persistable */ }
        loadUri(uri)
    }

    /** First-launch consent: the app cannot be used until the
     *  terms are accepted. Acceptance is stored with a version
     *  number, so a material terms change re-prompts. Declining
     *  closes the app. */
    private fun requireTermsAcceptance() {
        val prefs = getSharedPreferences("legal", MODE_PRIVATE)
        if (prefs.getInt("terms_accepted_version", 0) >= TERMS_VERSION) {
            return
        }
        val dialog = AlertDialog.Builder(this)
            .setTitle("Terms of Use")
            .setMessage(TERMS_SUMMARY)
            .setCancelable(false)
            .setPositiveButton("I agree") { _, _ ->
                prefs.edit()
                    .putInt("terms_accepted_version", TERMS_VERSION)
                    .apply()
            }
            .setNegativeButton("Decline") { _, _ -> finish() }
            .setNeutralButton("Full terms", null)
            .create()
        dialog.setOnShowListener {
            dialog.getButton(AlertDialog.BUTTON_NEUTRAL)
                .setOnClickListener { dialog.setMessage(TERMS_FULL) }
        }
        termsDialog = dialog
        dialog.show()
    }

    private fun openPicker() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "image/*"
        }
        try {
            startActivityForResult(intent, pickCode)
        } catch (e: android.content.ActivityNotFoundException) {
            Toast.makeText(
                this, "No photo picker found on this device",
                Toast.LENGTH_LONG
            ).show()
        }
    }

    /** Two-line method labels: plain title, muted subtitle with
     *  the speed and size expectations up front. */
    private fun styleMethodLabels() {
        val muted = MaterialColors.getColor(
            this,
            com.google.android.material.R.attr.colorOnSurfaceVariant,
            Color.GRAY
        )
        val labels = listOf(
            R.id.methodEnhance to
                ("Enhance" to
                    "Automatic, Real-ESRGAN, slow, same size out"),
            R.id.methodClassical to
                ("Classical sharpen" to "Fast, manual strength slider"),
            R.id.methodMath to
                ("Mathematical deblur" to
                    "Calculation, Gaussian kernel, medium speed"),
            R.id.methodDefocus to
                ("Defocus fix" to
                    "Manual disk kernel, drag radius to match blur"),
            R.id.methodAi to
                ("AI deblur, NAFNet" to
                    "Heavy motion blur, slow, up to 1280 px"),
            R.id.methodAiDefocus to
                ("AI defocus fix, Restormer" to
                    "Out of focus, slow, up to 2048 px"),
            R.id.methodDefocusMax to
                ("AI defocus MAX" to
                    "Restormer + Real-ESRGAN, very slow, up to 1024 px"),
            R.id.methodAiSharpen to
                ("AI + sharpen" to "NAFNet plus sharpen, slower")
        )
        for ((id, pair) in labels) {
            val (title, subtitle) = pair
            val text = SpannableStringBuilder(title)
                .append("\n")
                .append(subtitle)
            text.setSpan(
                RelativeSizeSpan(0.82f), title.length + 1, text.length,
                Spanned.SPAN_EXCLUSIVE_EXCLUSIVE
            )
            text.setSpan(
                ForegroundColorSpan(muted), title.length + 1, text.length,
                Spanned.SPAN_EXCLUSIVE_EXCLUSIVE
            )
            findViewById<RadioButton>(id).text = text
        }
    }

    private fun onImageLoaded(
        bmp: Bitmap?,
        uri: String?,
        isSample: Boolean
    ) {
        mainHandler.post {
            if (destroyed) return@post
            if (bmp != null) {
                // Invalidate any job still running on the previous
                // photo before swapping state, so its result can
                // never land on, or be saved as, the new photo.
                jobGen++
                cancelRequested = true
                showProgress(false)
                setBusy(false)
                currentUri = uri
                currentIsSample = isSample
                original = downscale(bmp, FULL_MAX)
                previewSource = downscale(original!!, PREVIEW_MAX)
                lastResult = null
                resultKey = null
                if (compareOn) setCompare(false)
                wipeView.fraction = 0.5f
                preview.setImageBitmap(previewSource)
                fadeIn(preview, 200)
                preview.contentDescription =
                    "Loaded photo. Enhance it, then hold to see " +
                        "the original"
                emptyHint.visibility = View.GONE
                val params =
                    previewBox.layoutParams as LinearLayout.LayoutParams
                if (reducedMotion() || params.weight >= 1.4f) {
                    params.weight = 1.4f
                } else {
                    android.animation.ValueAnimator
                        .ofFloat(params.weight, 1.4f)
                        .apply {
                            duration = 300
                            interpolator =
                                android.view.animation.PathInterpolator(
                                    0.05f, 0.7f, 0.1f, 1f
                                )
                            addUpdateListener {
                                params.weight = it.animatedValue as Float
                                previewBox.requestLayout()
                            }
                            start()
                        }
                }
                (previewBox as MaterialCardView).strokeColor =
                    MaterialColors.getColor(
                        this,
                        com.google.android.material.R.attr
                            .colorOutlineVariant,
                        Color.GRAY
                    )
                previewBox.requestLayout()
                saveButton.isEnabled = false
                processButton.isEnabled = true
                compareButton.isEnabled = false
                zoomButton.isEnabled = true
                changeChip.visibility = View.VISIBLE
                fadeIn(changeChip, 200)
                setStatus("Ready. Pick a method, then Enhance photo.")
            } else {
                setStatus("Could not load that image", isError = true)
            }
        }
    }

    private fun setStatus(
        text: String,
        isError: Boolean = false,
        announce: Boolean = true
    ) {
        statusLabel.accessibilityLiveRegion = if (announce) {
            View.ACCESSIBILITY_LIVE_REGION_POLITE
        } else {
            View.ACCESSIBILITY_LIVE_REGION_NONE
        }
        statusCard.setCardBackgroundColor(
            MaterialColors.getColor(
                this,
                if (isError) {
                    com.google.android.material.R.attr.colorErrorContainer
                } else {
                    com.google.android.material.R.attr.colorSurfaceContainerHigh
                },
                Color.GRAY
            )
        )
        statusLabel.setTextColor(
            MaterialColors.getColor(
                this,
                if (isError) {
                    com.google.android.material.R.attr.colorOnErrorContainer
                } else {
                    com.google.android.material.R.attr.colorOnSurface
                },
                Color.BLACK
            )
        )
        val iconRes = when {
            isError -> R.drawable.ic_error
            text.startsWith("Done") || text.startsWith("Saved") ->
                R.drawable.ic_check
            else -> R.drawable.ic_info
        }
        statusIcon.setImageResource(iconRes)
        statusIcon.imageTintList = ColorStateList.valueOf(
            MaterialColors.getColor(
                this,
                if (isError) {
                    com.google.android.material.R.attr.colorOnErrorContainer
                } else {
                    com.google.android.material.R.attr.colorOnSurfaceVariant
                },
                Color.GRAY
            )
        )
        statusCard.visibility = View.VISIBLE
        statusLabel.text = text
        if (!statusShownOnce) {
            statusShownOnce = true
            if (!reducedMotion()) {
                statusCard.alpha = 0f
                statusCard.translationY =
                    8f * resources.displayMetrics.density
                statusCard.animate().alpha(1f).translationY(0f)
                    .setDuration(200)
                    .setInterpolator(
                        android.view.animation.PathInterpolator(
                            0.05f, 0.7f, 0.1f, 1f
                        )
                    )
                    .start()
            }
        }
    }

    /** Applies an EXIF orientation to the pixels themselves. */
    private fun applyOrientation(bmp: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> {
                matrix.postRotate(90f)
                matrix.postScale(-1f, 1f)
            }
            ExifInterface.ORIENTATION_TRANSVERSE -> {
                matrix.postRotate(270f)
                matrix.postScale(-1f, 1f)
            }
            else -> return bmp
        }
        return Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, matrix, true)
    }

    private fun showProgress(show: Boolean, indeterminate: Boolean = false) {
        if (show) {
            progressBar.isIndeterminate = indeterminate
            if (!indeterminate) {
                progressBar.setProgressCompat(0, false)
                percentChip.text = "0%"
                percentChip.visibility = View.VISIBLE
            } else {
                percentChip.visibility = View.GONE
            }
            progressFloat.visibility = View.VISIBLE
            fadeIn(progressFloat, 150)
        } else {
            progressFloat.visibility = View.GONE
        }
    }

    private fun reportProgress(done: Int, total: Int) {
        mainHandler.post {
            if (!destroyed && total > 0) {
                val pct = done * 100 / total
                progressBar.setProgressCompat(pct, true)
                percentChip.text = "$pct%"
            }
        }
    }

    private fun schedulePreview(fast: Boolean = false) {
        pendingPreview?.let { mainHandler.removeCallbacks(it) }
        val task = Runnable { processPreview(fast) }
        pendingPreview = task
        mainHandler.postDelayed(task, DEBOUNCE_MS)
    }

    private fun processPreview(fast: Boolean = false) {
        val src = previewSource ?: return
        if (busy || destroyed) return
        val strength = slider.value.toInt() / 100.0
        val chosen = method
        val radius = blurRadius
        val scale = scaleOverride
        val gen = ++jobGen
        cancelRequested = false
        setBusy(true)
        setStatus("Processing...")
        val tiled = assetFor(chosen) != null
        showProgress(true, indeterminate = !tiled)
        executor.execute {
            if (gen != jobGen) return@execute // stale, skip the work
            val out = try {
                runMethod(
                    src, chosen, strength, radius, scale,
                    fullRes = false, fast = fast,
                    onProgress = { d, t ->
                        if (gen == jobGen) reportProgress(d, t)
                    }
                ) { text ->
                    if (gen == jobGen) {
                        mainHandler.post { setStatus(text, announce = false) }
                    }
                }
            } catch (e: Throwable) {
                null
            }
            mainHandler.post {
                if (gen != jobGen) return@post // superseded or cancelled
                showProgress(false)
                setBusy(false)
                if (destroyed) return@post
                if (cancelRequested) {
                    setStatus("Cancelled")
                    return@post
                }
                if (out != null) {
                    // Only a full run is a saveable result. A fast
                    // preview (defocus radius dialling) clears the
                    // key so Save never writes the quick preview
                    // by mistake.
                    resultKey = if (fast) null
                        else keyFor(chosen, strength, radius, scale)
                    val previous = lastResult ?: previewSource
                    lastResult = out
                    if (!reducedMotion() && previous != null &&
                        previous !== out
                    ) {
                        val fade = android.graphics.drawable
                            .TransitionDrawable(
                                arrayOf(
                                    android.graphics.drawable
                                        .BitmapDrawable(resources, previous),
                                    android.graphics.drawable
                                        .BitmapDrawable(resources, out)
                                )
                            )
                        preview.setImageDrawable(fade)
                        fade.startTransition(250)
                    } else {
                        preview.setImageBitmap(out)
                    }
                    preview.contentDescription =
                        "Processed photo. Hold to see the original"
                    saveButton.isEnabled = true
                    compareButton.isEnabled = true
                    if (compareOn) afterView.setImageBitmap(out)
                    hapticConfirm()
                    setStatus(
                        "Done: ${methodLabels[chosen]}" +
                            "${backendNote(assetFor(chosen))}. " +
                            "Hold the photo for the original."
                    )
                } else {
                    setStatus(
                        "Failed: ${methodLabels[chosen]} could not run",
                        isError = true
                    )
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
        radius: Double,
        scale: Double?,
        fullRes: Boolean,
        fast: Boolean = false,
        onProgress: (Int, Int) -> Unit = { _, _ -> },
        onStatus: (String) -> Unit
    ): Bitmap? {
        return when (chosen) {
            Method.ENHANCE -> runEnhance(src, scale, onStatus, onProgress)
            Method.CLASSICAL -> pipeline(src, strength)
            Method.MATH -> pipelineMath(src, strength, onStatus)
            Method.DEFOCUS -> pipelineDefocus(src, radius, strength, onStatus, fast)
            Method.AI -> {
                val capped = if (fullRes) downscale(src, AI_MAX) else src
                runAiModel(capped, aiModelAsset, 384, 32) { done, total ->
                    onStatus("AI deblur: tile $done of $total")
                    onProgress(done, total)
                }
            }
            Method.AI_DEFOCUS -> {
                val capped = downscale(src, DEFOCUS_AI_MAX)
                runAiModel(capped, defocusModelAsset, 256, 16) { done, total ->
                    onStatus("AI defocus: tile $done of $total")
                    onProgress(done, total)
                }
            }
            Method.DEFOCUS_MAX -> {
                // Restormer first (the only lane that recovers
                // anything at heavy defocus), then the x4plus GAN
                // rebuilds texture on its output. The SR stage is
                // fed at most 768 px so its 4x buffers stay bounded;
                // the result is resized back to the Restormer
                // output size.
                val capped = downscale(src, 1024)
                val restored = runAiModel(capped, defocusModelAsset, 256, 16) { done, total ->
                    onStatus("AI defocus MAX, Restormer: tile $done of $total")
                    onProgress(done * 50 / total, 100)
                } ?: return null
                val srIn = if (max(restored.width, restored.height) > 768) {
                    downscale(restored, 768)
                } else {
                    restored
                }
                val sr = runSrModel(srIn, x4plusAsset, 256, 32) { done, total ->
                    onStatus("AI defocus MAX, Real-ESRGAN: tile $done of $total")
                    onProgress(50 + done * 50 / total, 100)
                } ?: return null
                Bitmap.createScaledBitmap(sr, restored.width, restored.height, true)
            }
            Method.AI_SHARPEN -> {
                val capped = if (fullRes) downscale(src, AI_MAX) else src
                val ai = runAiModel(capped, aiModelAsset, 384, 32) { done, total ->
                    onStatus("AI deblur: tile $done of $total")
                    onProgress(done, total)
                } ?: return null
                pipeline(ai, strength * 0.5)
            }
        }
    }

    /** Sharpness check for the Enhance scale choice: gradient
     *  energy ratio between the image and a lightly reblurred
     *  copy. A sharp photo keeps a high ratio (1.44 measured);
     *  heavy blur collapses it (1.03 to 1.06 measured from disk
     *  radius 4 up). At or below 1.04 the photo counts as very
     *  soft and the Enhance pipeline works at 35% instead of
     *  50%, which measured equal or better on heavy blur. */
    private fun sharpnessRatio(bmp: Bitmap): Double {
        val w = bmp.width
        val h = bmp.height
        val px = IntArray(w * h)
        bmp.getPixels(px, 0, w, 0, 0, w, h)
        val y = FloatArray(w * h) { i ->
            (0.299f * Color.red(px[i]) + 0.587f * Color.green(px[i]) +
                0.114f * Color.blue(px[i])) / 255.0f
        }
        val e0 = gradEnergy(y, w, h)
        val e1 = gradEnergy(gaussBlurSep(y, w, h, 1.2), w, h)
        return e0 / max(e1, 1e-9)
    }

    /** The main automatic mode: downscale a working copy (50%,
     *  or 35% for very soft photos, or the Advanced override),
     *  run Real-ESRGAN x4 on it in blended tiles, resize the
     *  result back to exactly the source dimensions. Everything
     *  happens in memory; no temporary files exist to delete.
     *  A memory guard lowers the scale when the x4 output would
     *  exceed 3072 px on a side. */
    private fun runEnhance(
        src: Bitmap,
        scaleOverride: Double?,
        onStatus: (String) -> Unit,
        onProgress: (Int, Int) -> Unit
    ): Bitmap? {
        var scale = scaleOverride
        if (scale == null) {
            onStatus("Enhance: sharpness check")
            scale = if (sharpnessRatio(src) <= 1.04) 0.35 else 0.5
        }
        var s = scale
        // Bound both the x4 side and the x4 pixel count: a square
        // image at the side cap alone allocates hundreds of MB of
        // float accumulators.
        while (s > 0.1 &&
            (max(src.width, src.height) * s * 4 > 3072 ||
                src.width * s * 4 * (src.height * s * 4) > 6_300_000)
        ) {
            s *= 0.8
        }
        onStatus("Enhance: working at ${(s * 100).toInt()}%")
        val small = Bitmap.createScaledBitmap(
            src,
            max(8, (src.width * s).toInt()),
            max(8, (src.height * s).toInt()),
            true
        )
        val sr = runSrModel(small, esrganAsset, 256, 32) { done, total ->
            onStatus("Enhance: tile $done of $total")
            onProgress(done, total)
        } ?: return null
        onStatus("Enhance: resizing back to ${src.width} x ${src.height}")
        return Bitmap.createScaledBitmap(sr, src.width, src.height, true)
    }

    private fun downscale(bmp: Bitmap, maxSide: Int): Bitmap {
        val longest = max(bmp.width, bmp.height)
        if (longest <= maxSide) return bmp
        val scale = maxSide.toDouble() / longest
        return Bitmap.createScaledBitmap(
            bmp,
            max(1, (bmp.width * scale).toInt()),
            max(1, (bmp.height * scale).toInt()),
            true
        )
    }

    // ----------------------------------------------------------------
    // Mathematical lane: Wiener deconvolution + Richardson-Lucy,
    // edge masked, on luminance, applied to RGB as a gain ratio.
    // ----------------------------------------------------------------

    private fun nextPow2(n: Int): Int {
        var p = 1
        while (p < n) p = p shl 1
        return p
    }

    private fun immerkaer(y: FloatArray, w: Int, h: Int): Double {
        if (w < 3 || h < 3) return 0.0
        var sum = 0.0
        for (yy in 1 until h - 1) {
            for (xx in 1 until w - 1) {
                val i = yy * w + xx
                val c = y[i - w - 1] - 2 * y[i - w] + y[i - w + 1] -
                    2 * y[i - 1] + 4 * y[i] - 2 * y[i + 1] +
                    y[i + w - 1] - 2 * y[i + w] + y[i + w + 1]
                sum += kotlin.math.abs(c)
            }
        }
        return sqrt(Math.PI / 2.0) * sum / (6.0 * (w - 2) * (h - 2))
    }

    /** Separable Gaussian blur on a float plane, edge clamped. */
    private fun gaussBlurSep(src: FloatArray, w: Int, h: Int, sigma: Double): FloatArray {
        val rad = max(1, Math.ceil(3 * sigma).toInt())
        val k = FloatArray(2 * rad + 1)
        var ksum = 0.0f
        for (i in k.indices) {
            val d = (i - rad).toDouble()
            k[i] = exp(-(d * d) / (2 * sigma * sigma)).toFloat()
            ksum += k[i]
        }
        for (i in k.indices) k[i] /= ksum
        val tmp = FloatArray(w * h)
        val out = FloatArray(w * h)
        for (yy in 0 until h) {
            for (xx in 0 until w) {
                var acc = 0.0f
                for (t in k.indices) {
                    val nx = min(w - 1, max(0, xx + t - rad))
                    acc += k[t] * src[yy * w + nx]
                }
                tmp[yy * w + xx] = acc
            }
        }
        for (yy in 0 until h) {
            for (xx in 0 until w) {
                var acc = 0.0f
                for (t in k.indices) {
                    val ny = min(h - 1, max(0, yy + t - rad))
                    acc += k[t] * tmp[ny * w + xx]
                }
                out[yy * w + xx] = acc
            }
        }
        return out
    }

    private fun gradEnergy(y: FloatArray, w: Int, h: Int): Double {
        var sum = 0.0
        for (yy in 0 until h) {
            for (xx in 0 until w - 1) {
                sum += kotlin.math.abs(y[yy * w + xx + 1] - y[yy * w + xx])
            }
        }
        for (yy in 0 until h - 1) {
            for (xx in 0 until w) {
                sum += kotlin.math.abs(y[(yy + 1) * w + xx] - y[yy * w + xx])
            }
        }
        return sum
    }

    /** Blind blur sigma: reblur with a known sigma of 1.0 and use
     *  the gradient energy ratio, s = r / sqrt(R^2 - 1). The raw
     *  estimator overshoots by about 15 percent in tests, so a
     *  0.9 correction is applied. */
    private fun estimateSigma(y: FloatArray, w: Int, h: Int): Double {
        val e0 = gradEnergy(y, w, h)
        val e1 = gradEnergy(gaussBlurSep(y, w, h, 1.0), w, h)
        val r = e0 / max(e1, 1e-9)
        if (r <= 1.05) return 0.8
        val s = 1.0 / sqrt(r * r - 1.0) * 0.9
        return max(0.8, min(6.0, s))
    }

    private fun pipelineMath(
        src: Bitmap,
        strength: Double,
        onStatus: (String) -> Unit
    ): Bitmap {
        if (strength <= 0.0) return src.copy(Bitmap.Config.ARGB_8888, false)
        // Strength 2 and up runs a second full pass (re-estimate
        // the blur on the first result, deblur again). Measured on
        // a real photo with Gaussian blur 3.5: one pass +0.3 dB,
        // two passes +0.8 dB. Heavy Gaussian blur (sigma ~5) and
        // motion blur gain little from this method at any setting;
        // motion blur belongs to the AI lane.
        var result = deblurPass(src, strength, onStatus, 1)
        if (strength >= 2.0) {
            result = deblurPass(result, strength, onStatus, 2)
        }
        return result
    }

    private fun pipelineDefocus(
        src: Bitmap,
        radius: Double,
        strength: Double,
        onStatus: (String) -> Unit,
        fast: Boolean
    ): Bitmap {
        // Defocus blur is a disk kernel, not a Gaussian. With the
        // true radius this inverts it well (measured on a real
        // photo: radius 6 blur 26.72 dB to 28.96 dB, radius 4 to
        // 31.77 dB), while the Gaussian method gains nothing at
        // radius 6 and 8. Radius within about 1 of the truth
        // keeps most of the gain, so the fast preview exists for
        // dialling it in.
        return if (fast) {
            deblurPass(downscale(src, 512), strength, onStatus, 1,
                diskRadius = radius, wienerOnly = true)
        } else {
            deblurPass(src, strength, onStatus, 1, diskRadius = radius)
        }
    }

    private fun deblurPass(
        src: Bitmap,
        strength: Double,
        onStatus: (String) -> Unit,
        pass: Int,
        diskRadius: Double? = null,
        wienerOnly: Boolean = false
    ): Bitmap {
        val tag = if (diskRadius != null) "Defocus" else "Math pass $pass"
        val work = downscale(src, MATH_MAX)
        val w = work.width
        val h = work.height
        val px = IntArray(w * h)
        work.getPixels(px, 0, w, 0, 0, w, h)
        val y = FloatArray(w * h) { i ->
            (0.299f * Color.red(px[i]) + 0.587f * Color.green(px[i]) +
                0.114f * Color.blue(px[i])) / 255.0f
        }

        onStatus("$tag: estimating noise")
        val noise = immerkaer(y, w, h)
        val sigma = if (diskRadius == null) estimateSigma(y, w, h) else 0.0

        val w2 = nextPow2(w)
        val h2 = nextPow2(h)
        val n = w2 * h2
        val fft = Fft2(w2, h2)

        // PSF embedded at the origin with wrap-around, then its FFT.
        val hre = FloatArray(n)
        val him = FloatArray(n)
        val rad = if (diskRadius != null) Math.ceil(diskRadius).toInt()
            else Math.ceil(3 * sigma).toInt()
        var psum = 0.0
        for (dy in -rad..rad) {
            for (dx in -rad..rad) {
                val v = if (diskRadius != null) {
                    if (dx * dx + dy * dy <= diskRadius * diskRadius) 1.0 else 0.0
                } else {
                    exp(-(dx * dx + dy * dy).toDouble() / (2 * sigma * sigma))
                }
                val idx = ((dy % h2 + h2) % h2) * w2 + ((dx % w2 + w2) % w2)
                hre[idx] = v.toFloat()
                psum += v
            }
        }
        for (i in hre.indices) hre[i] = (hre[i] / psum).toFloat()
        fft.transform(hre, him, inverse = false)

        // Padded luminance FFT.
        val fre = FloatArray(n)
        val fim = FloatArray(n)
        for (yy in 0 until h2) {
            val sy = min(yy, h - 1)
            for (xx in 0 until w2) {
                val sx = min(xx, w - 1)
                fre[yy * w2 + xx] = y[sy * w + sx]
            }
        }
        val yPad = fre.copyOf()
        fft.transform(fre, fim, inverse = false)

        // Wiener: G = conj(H) F / (|H|^2 + K).
        if (diskRadius != null) {
            onStatus("$tag: Wiener deconvolution (disk radius %.1f)".format(diskRadius))
        } else {
            onStatus("$tag: Wiener deconvolution (sigma %.1f)".format(sigma))
        }
        var signalVar = 0.0
        var mean = 0.0
        for (v in y) mean += v
        mean /= y.size
        for (v in y) signalVar += (v - mean) * (v - mean)
        signalVar /= y.size
        val kReg = max(0.0008, min(0.02,
            (noise * noise) / max(signalVar, 1e-6) * 4.0)) / (0.6 + 0.4 * strength)
        val est = FloatArray(n)
        for (i in 0 until n) {
            val denom = hre[i] * hre[i] + him[i] * him[i] + kReg
            val gr = (hre[i] * fre[i] + him[i] * fim[i]) / denom
            val gi = (hre[i] * fim[i] - him[i] * fre[i]) / denom
            fre[i] = gr.toFloat()
            fim[i] = gi.toFloat()
        }
        fft.transform(fre, fim, inverse = true)
        for (i in 0 until n) est[i] = max(fre[i], 0.0f)

        // Richardson-Lucy iterations on the padded luminance.
        val iterations = if (wienerOnly) 0 else 4 + (2 * strength).toInt()
        val cRe = FloatArray(n)
        val cIm = FloatArray(n)
        for (iter in 1..iterations) {
            onStatus("$tag: Richardson-Lucy $iter of $iterations")
            // conv = IFFT(FFT(est) * H)
            est.copyInto(cRe)
            cIm.fill(0.0f)
            fft.transform(cRe, cIm, inverse = false)
            for (i in 0 until n) {
                val nr = cRe[i] * hre[i] - cIm[i] * him[i]
                val ni = cRe[i] * him[i] + cIm[i] * hre[i]
                cRe[i] = nr
                cIm[i] = ni
            }
            fft.transform(cRe, cIm, inverse = true)
            // ratio, then corr = IFFT(FFT(ratio) * conj(H))
            for (i in 0 until n) {
                cRe[i] = yPad[i] / max(cRe[i], 1e-4f)
                cIm[i] = 0.0f
            }
            fft.transform(cRe, cIm, inverse = false)
            for (i in 0 until n) {
                val nr = cRe[i] * hre[i] + cIm[i] * him[i]
                val ni = cIm[i] * hre[i] - cRe[i] * him[i]
                cRe[i] = nr
                cIm[i] = ni
            }
            fft.transform(cRe, cIm, inverse = true)
            for (i in 0 until n) {
                est[i] = max(0.0f, min(1.5f, est[i] * max(cRe[i], 0.0f)))
            }
        }

        // Edge mask from the observed luminance gradient, softened
        // once, so the correction lands on edges and textures only.
        onStatus("$tag: applying at edges")
        val mask = FloatArray(w * h)
        for (yy in 0 until h) {
            for (xx in 0 until w) {
                val i = yy * w + xx
                val gx = if (xx + 1 < w) kotlin.math.abs(y[i + 1] - y[i]) else 0.0f
                val gy = if (yy + 1 < h) kotlin.math.abs(y[i + w] - y[i]) else 0.0f
                val g = sqrt(gx * gx + gy * gy)
                mask[i] = max(0.0f, min(1.0f, (g - 0.02f) / 0.05f))
            }
        }
        val softMask = gaussBlurSep(mask, w, h, 1.0)

        val out = IntArray(w * h)
        for (yy in 0 until h) {
            for (xx in 0 until w) {
                val i = yy * w + xx
                val estHere = max(0.0f, min(1.0f, est[yy * w2 + xx]))
                val yOut = y[i] + softMask[i] * (estHere - y[i])
                val gain = max(0.5f, min(2.0f, yOut / max(y[i], 1.0f / 255.0f)))
                val r = clampF(Color.red(px[i]) * gain, 0.0f, 255.0f).toInt()
                val g = clampF(Color.green(px[i]) * gain, 0.0f, 255.0f).toInt()
                val b = clampF(Color.blue(px[i]) * gain, 0.0f, 255.0f).toInt()
                out[i] = Color.rgb(r, g, b)
            }
        }
        val result = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        result.setPixels(out, 0, w, 0, 0, w, h)
        return result
    }

    // ----------------------------------------------------------------
    // AI lane: NAFNet through ONNX Runtime, tiled.
    // ----------------------------------------------------------------

    private fun ensureSession(asset: String): OrtSession? {
        ortSessions[asset]?.let { return it }
        return try {
            val env = OrtEnvironment.getEnvironment()
            ortEnv = env
            val modelBytes = assets.open(asset).use { it.readBytes() }
            var backend = "CPU"
            val session = try {
                val opts = OrtSession.SessionOptions()
                opts.setIntraOpNumThreads(4)
                opts.setOptimizationLevel(
                    OrtSession.SessionOptions.OptLevel.ALL_OPT
                )
                var nnapiAdded = false
                try {
                    opts.addNnapi()
                    nnapiAdded = true
                } catch (e: Exception) { /* CPU only options */ }
                val created = opts.use { env.createSession(modelBytes, it) }
                if (nnapiAdded) backend = "NNAPI"
                created
            } catch (e: Exception) {
                val opts = OrtSession.SessionOptions()
                opts.setIntraOpNumThreads(4)
                opts.use { env.createSession(modelBytes, it) }
            }
            backendByAsset[asset] = backend
            ortSessions[asset] = session
            session
        } catch (e: Throwable) {
            if (!destroyed) {
                mainHandler.post {
                    if (!destroyed) {
                        Toast.makeText(
                            this,
                            "AI model failed to load " +
                                "(${e.javaClass.simpleName}). " +
                                "The other methods still work.",
                            Toast.LENGTH_LONG
                        ).show()
                    }
                }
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
     *  so it is at least tile in both dimensions. */
    private fun padToTile(src: Bitmap, tile: Int): Bitmap {
        val w = max(src.width, tile)
        val h = max(src.height, tile)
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
    private fun ramp(
        i: Int,
        hasBefore: Boolean,
        hasAfter: Boolean,
        tile: Int,
        overlap: Int
    ): Float {
        var wgt = 1.0f
        if (hasBefore && i < overlap) wgt = min(wgt, (i + 1).toFloat() / overlap)
        if (hasAfter && i >= tile - overlap) {
            wgt = min(wgt, (tile - i).toFloat() / overlap)
        }
        return wgt
    }

    private fun runAiModel(
        src: Bitmap,
        asset: String,
        tile: Int,
        overlap: Int,
        onProgress: (Int, Int) -> Unit
    ): Bitmap? {
        val session = ensureSession(asset) ?: return null
        val env = ortEnv ?: return null
        val padded = padToTile(src, tile)
        val w = padded.width
        val h = padded.height
        val stride = tile - overlap
        val xs = tileStarts(w, tile, stride)
        val ys = tileStarts(h, tile, stride)
        val total = xs.size * ys.size
        var done = 0

        val acc = FloatArray(w * h * 3)
        val wsum = FloatArray(w * h)
        val inputName = session.inputNames.iterator().next()
        val tilePx = IntArray(tile * tile)
        val inputData = FloatArray(3 * tile * tile)

        for (ty in ys) {
            for (tx in xs) {
                if (cancelRequested) {
                    if (padded !== src) padded.recycle()
                    return null
                }
                val tileBmp = Bitmap.createBitmap(padded, tx, ty, tile, tile)
                tileBmp.getPixels(tilePx, 0, tile, 0, 0, tile, tile)
                for (i in tilePx.indices) {
                    val p = tilePx[i]
                    inputData[i] = Color.red(p) / 255.0f
                    inputData[tile * tile + i] = Color.green(p) / 255.0f
                    inputData[2 * tile * tile + i] = Color.blue(p) / 255.0f
                }
                val tensor = OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(inputData),
                    longArrayOf(1, 3, tile.toLong(), tile.toLong())
                )
                val result = try {
                    session.run(mapOf(inputName to tensor))
                } catch (e: Throwable) {
                    tensor.close()
                    tileBmp.recycle()
                    throw e
                }
                val outTensor = result[0] as OnnxTensor
                val buf = outTensor.floatBuffer
                val hasLeft = tx > 0
                val hasRight = tx + tile < w
                val hasTop = ty > 0
                val hasBottom = ty + tile < h
                for (yy in 0 until tile) {
                    val wy = ramp(yy, hasTop, hasBottom, tile, overlap)
                    for (xx in 0 until tile) {
                        val weight = wy * ramp(xx, hasLeft, hasRight, tile, overlap)
                        val srcIdx = yy * tile + xx
                        val dstIdx = (ty + yy) * w + (tx + xx)
                        acc[dstIdx * 3] += weight * buf.get(srcIdx)
                        acc[dstIdx * 3 + 1] += weight * buf.get(tile * tile + srcIdx)
                        acc[dstIdx * 3 + 2] += weight * buf.get(2 * tile * tile + srcIdx)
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
        if (padded !== src) padded.recycle()
        val out = Bitmap.createBitmap(src.width, src.height, Bitmap.Config.ARGB_8888)
        out.setPixels(outPx, 0, src.width, 0, 0, src.width, src.height)
        return out
    }

    /** Real-ESRGAN x4 lane: same tiling and blending as the
     *  same-size model lane, but each input tile produces a 4x
     *  output tile, blended in output space. Returns a bitmap
     *  exactly 4x the source in both dimensions. */
    private fun runSrModel(
        src: Bitmap,
        asset: String,
        tile: Int,
        overlap: Int,
        onProgress: (Int, Int) -> Unit
    ): Bitmap? {
        val session = ensureSession(asset) ?: return null
        val env = ortEnv ?: return null
        val padded = padToTile(src, tile)
        val w = padded.width
        val h = padded.height
        val ow = w * 4
        val oh = h * 4
        val ot = tile * 4
        val overlapOut = overlap * 4
        val stride = tile - overlap
        val xs = tileStarts(w, tile, stride)
        val ys = tileStarts(h, tile, stride)
        val total = xs.size * ys.size
        var done = 0

        val acc = FloatArray(ow * oh * 3)
        val wsum = FloatArray(ow * oh)
        val inputName = session.inputNames.iterator().next()
        val tilePx = IntArray(tile * tile)
        val inputData = FloatArray(3 * tile * tile)

        for (ty in ys) {
            for (tx in xs) {
                if (cancelRequested) {
                    if (padded !== src) padded.recycle()
                    return null
                }
                val tileBmp = Bitmap.createBitmap(padded, tx, ty, tile, tile)
                tileBmp.getPixels(tilePx, 0, tile, 0, 0, tile, tile)
                for (i in tilePx.indices) {
                    val p = tilePx[i]
                    inputData[i] = Color.red(p) / 255.0f
                    inputData[tile * tile + i] = Color.green(p) / 255.0f
                    inputData[2 * tile * tile + i] = Color.blue(p) / 255.0f
                }
                val tensor = OnnxTensor.createTensor(
                    env, FloatBuffer.wrap(inputData),
                    longArrayOf(1, 3, tile.toLong(), tile.toLong())
                )
                val result = try {
                    session.run(mapOf(inputName to tensor))
                } catch (e: Throwable) {
                    tensor.close()
                    tileBmp.recycle()
                    throw e
                }
                val outTensor = result[0] as OnnxTensor
                val buf = outTensor.floatBuffer
                val ox = tx * 4
                val oy = ty * 4
                val hasLeft = tx > 0
                val hasRight = tx + tile < w
                val hasTop = ty > 0
                val hasBottom = ty + tile < h
                for (yy in 0 until ot) {
                    val wy = ramp(yy, hasTop, hasBottom, ot, overlapOut)
                    for (xx in 0 until ot) {
                        val weight = wy * ramp(xx, hasLeft, hasRight, ot, overlapOut)
                        val srcIdx = yy * ot + xx
                        val dstIdx = (oy + yy) * ow + (ox + xx)
                        acc[dstIdx * 3] += weight * buf.get(srcIdx)
                        acc[dstIdx * 3 + 1] += weight * buf.get(ot * ot + srcIdx)
                        acc[dstIdx * 3 + 2] += weight * buf.get(2 * ot * ot + srcIdx)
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

        val outW = src.width * 4
        val outH = src.height * 4
        val outPx = IntArray(outW * outH)
        for (yy in 0 until outH) {
            for (xx in 0 until outW) {
                val idx = yy * ow + xx
                val ws = max(wsum[idx], 1e-6f)
                val r = clampF(acc[idx * 3] / ws * 255.0f, 0.0f, 255.0f).toInt()
                val g = clampF(acc[idx * 3 + 1] / ws * 255.0f, 0.0f, 255.0f).toInt()
                val b = clampF(acc[idx * 3 + 2] / ws * 255.0f, 0.0f, 255.0f).toInt()
                outPx[yy * outW + xx] = Color.rgb(r, g, b)
            }
        }
        if (padded !== src) padded.recycle()
        val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        out.setPixels(outPx, 0, outW, 0, 0, outW, outH)
        return out
    }

    // ----------------------------------------------------------------
    // Classical lane.
    // ----------------------------------------------------------------

    /**
     * The v2 classical pipeline on Bitmap pixels, with wide blur
     * scales so the slider change is plainly visible.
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
        // Stage 2: multi scale detail on luminance.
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

    /** Writes a new JPEG to Pictures/UnblurTool. Runs off the UI
     *  thread. Returns true only when bytes actually landed; a
     *  failed write deletes its MediaStore row instead of leaving
     *  an orphan. */
    private fun saveBitmap(bmp: Bitmap): Boolean {
        val name = "unblur_${System.currentTimeMillis()}.jpg"
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(
                MediaStore.Images.Media.RELATIVE_PATH,
                Environment.DIRECTORY_PICTURES + "/UnblurTool"
            )
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val uri = try {
            contentResolver.insert(
                MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values
            )
        } catch (e: Exception) {
            null
        } ?: return false
        val toWrite = if (bmp.hasAlpha()) {
            val flat = Bitmap.createBitmap(
                bmp.width, bmp.height, Bitmap.Config.ARGB_8888
            )
            val canvas = Canvas(flat)
            canvas.drawColor(Color.WHITE)
            canvas.drawBitmap(bmp, 0f, 0f, null)
            flat
        } else {
            bmp
        }
        val ok = try {
            contentResolver.openOutputStream(uri)?.use { stream ->
                toWrite.compress(Bitmap.CompressFormat.JPEG, 95, stream)
            } ?: false
        } catch (e: Exception) {
            false
        }
        if (toWrite !== bmp) toWrite.recycle()
        if (!ok) {
            try { contentResolver.delete(uri, null, null) }
            catch (e: Exception) { }
            return false
        }
        val done = ContentValues().apply {
            put(MediaStore.Images.Media.IS_PENDING, 0)
        }
        try {
            contentResolver.update(uri, done, null, null)
        } catch (e: Exception) { }
        return true
    }
}

/** In-place 2D FFT on separate real and imaginary float planes.
 *  Width and height must both be powers of two. The inverse
 *  transform includes the 1/(w*h) scaling. */
private class Fft2(private val w: Int, private val h: Int) {

    fun transform(re: FloatArray, im: FloatArray, inverse: Boolean) {
        val rowRe = FloatArray(w)
        val rowIm = FloatArray(w)
        for (yy in 0 until h) {
            val off = yy * w
            re.copyInto(rowRe, 0, off, off + w)
            im.copyInto(rowIm, 0, off, off + w)
            fft1d(rowRe, rowIm, inverse)
            rowRe.copyInto(re, off)
            rowIm.copyInto(im, off)
        }
        val colRe = FloatArray(h)
        val colIm = FloatArray(h)
        for (xx in 0 until w) {
            for (yy in 0 until h) {
                colRe[yy] = re[yy * w + xx]
                colIm[yy] = im[yy * w + xx]
            }
            fft1d(colRe, colIm, inverse)
            for (yy in 0 until h) {
                re[yy * w + xx] = colRe[yy]
                im[yy * w + xx] = colIm[yy]
            }
        }
        if (inverse) {
            val s = 1.0f / (w * h)
            for (i in re.indices) {
                re[i] *= s
                im[i] *= s
            }
        }
    }

    companion object {
        /** Iterative radix-2 Cooley-Tukey FFT, in place. */
        fun fft1d(re: FloatArray, im: FloatArray, inverse: Boolean) {
            val n = re.size
            var j = 0
            for (i in 1 until n) {
                var bit = n shr 1
                while (j and bit != 0) {
                    j = j xor bit
                    bit = bit shr 1
                }
                j = j xor bit
                if (i < j) {
                    var t = re[i]; re[i] = re[j]; re[j] = t
                    t = im[i]; im[i] = im[j]; im[j] = t
                }
            }
            var len = 2
            while (len <= n) {
                val ang = 2.0 * Math.PI / len * (if (inverse) 1 else -1)
                val wr = Math.cos(ang).toFloat()
                val wi = Math.sin(ang).toFloat()
                var i = 0
                while (i < n) {
                    var cwr = 1.0f
                    var cwi = 0.0f
                    for (k in 0 until len / 2) {
                        val a = i + k
                        val b = i + k + len / 2
                        val ur = re[a]
                        val ui = im[a]
                        val vr = re[b] * cwr - im[b] * cwi
                        val vi = re[b] * cwi + im[b] * cwr
                        re[a] = ur + vr
                        im[a] = ui + vi
                        re[b] = ur - vr
                        im[b] = ui - vi
                        val nwr = cwr * wr - cwi * wi
                        cwi = cwr * wi + cwi * wr
                        cwr = nwr
                    }
                    i += len
                }
                len = len shl 1
            }
        }
    }
}
