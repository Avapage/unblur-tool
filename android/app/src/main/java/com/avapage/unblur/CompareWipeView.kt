package com.avapage.unblur

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.os.Bundle
import android.util.AttributeSet
import android.view.GestureDetector
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.accessibility.AccessibilityNodeInfo
import android.widget.FrameLayout
import android.widget.ImageView
import com.google.android.material.color.MaterialColors

/**
 * Before/after wipe comparison: the processed image fills the
 * frame, the original is clipped to the left of a draggable
 * divider. Drag anywhere to move it, double-tap to recenter.
 * TalkBack gets range info plus scroll actions in 10% steps, so
 * the gesture is never the only path.
 */
class CompareWipeView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : FrameLayout(context, attrs) {

    var fraction: Float = 0.5f
        set(value) {
            val clamped = value.coerceIn(0f, 1f)
            val crossedCenter =
                (field < 0.5f && clamped >= 0.5f) ||
                    (field > 0.5f && clamped <= 0.5f)
            field = clamped
            if (crossedCenter) {
                performHapticFeedback(HapticFeedbackConstants.VIRTUAL_KEY)
            }
            applyClip()
            updateLabels()
            stateDescription = "Divider at ${(clamped * 100).toInt()} percent"
            invalidate()
        }

    private var beforeView: ImageView? = null
    private var beforeLabel: View? = null
    private var afterLabel: View? = null

    private val density = resources.displayMetrics.density
    private val linePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = MaterialColors.getColor(
            context,
            com.google.android.material.R.attr.colorSurfaceContainerHigh,
            Color.WHITE
        )
        strokeWidth = 2f * density
    }
    private val handlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = MaterialColors.getColor(
            context,
            com.google.android.material.R.attr.colorPrimary,
            Color.GRAY
        )
        style = Paint.Style.FILL
    }
    private val chevronPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = MaterialColors.getColor(
            context,
            com.google.android.material.R.attr.colorOnPrimary,
            Color.WHITE
        )
        style = Paint.Style.STROKE
        strokeWidth = 2.5f * density
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }

    private val gestureDetector = GestureDetector(
        context,
        object : GestureDetector.SimpleOnGestureListener() {
            override fun onDoubleTap(e: MotionEvent): Boolean {
                val start = fraction
                android.animation.ValueAnimator.ofFloat(start, 0.5f)
                    .apply {
                        duration = 250
                        interpolator = android.view.animation.PathInterpolator(
                            0.05f, 0.7f, 0.1f, 1f
                        )
                        addUpdateListener {
                            fraction = it.animatedValue as Float
                        }
                        start()
                    }
                return true
            }
        }
    )

    override fun onFinishInflate() {
        super.onFinishInflate()
        beforeView = findViewById(R.id.beforeView)
        beforeLabel = findViewById(R.id.beforeLabel)
        afterLabel = findViewById(R.id.afterLabel)
        accessibilityDelegate = object : AccessibilityDelegate() {
            override fun onInitializeAccessibilityNodeInfo(
                host: View,
                info: AccessibilityNodeInfo
            ) {
                super.onInitializeAccessibilityNodeInfo(host, info)
                info.className = "android.widget.SeekBar"
                info.rangeInfo = AccessibilityNodeInfo.RangeInfo.obtain(
                    AccessibilityNodeInfo.RangeInfo.RANGE_TYPE_PERCENT,
                    0f, 100f, fraction * 100f
                )
                info.addAction(
                    AccessibilityNodeInfo.AccessibilityAction
                        .ACTION_SCROLL_FORWARD
                )
                info.addAction(
                    AccessibilityNodeInfo.AccessibilityAction
                        .ACTION_SCROLL_BACKWARD
                )
            }

            override fun performAccessibilityAction(
                host: View,
                action: Int,
                args: Bundle?
            ): Boolean {
                return when (action) {
                    AccessibilityNodeInfo.AccessibilityAction
                        .ACTION_SCROLL_FORWARD.id -> {
                        fraction += 0.1f
                        true
                    }
                    AccessibilityNodeInfo.AccessibilityAction
                        .ACTION_SCROLL_BACKWARD.id -> {
                        fraction -= 0.1f
                        true
                    }
                    else -> super.performAccessibilityAction(host, action, args)
                }
            }
        }
    }

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        applyClip()
    }

    private fun applyClip() {
        val before = beforeView ?: return
        if (width == 0 || height == 0) return
        before.clipBounds = Rect(0, 0, (width * fraction).toInt(), height)
    }

    private fun updateLabels() {
        // Fade a label when the divider passes over its side.
        beforeLabel?.alpha = if (fraction < 0.18f) 0.4f else 1f
        afterLabel?.alpha = if (fraction > 0.82f) 0.4f else 1f
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        gestureDetector.onTouchEvent(event)
        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN, MotionEvent.ACTION_MOVE -> {
                if (width > 0) {
                    fraction = event.x / width
                }
                parent?.requestDisallowInterceptTouchEvent(true)
                return true
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                parent?.requestDisallowInterceptTouchEvent(false)
                return true
            }
        }
        return super.onTouchEvent(event)
    }

    override fun dispatchDraw(canvas: Canvas) {
        super.dispatchDraw(canvas)
        if (width == 0 || height == 0) return
        val x = width * fraction
        canvas.drawLine(x, 0f, x, height.toFloat(), linePaint)
        val cy = height / 2f
        val r = 24f * density
        canvas.drawCircle(x, cy, r, handlePaint)
        val c = 7f * density
        val left = android.graphics.Path().apply {
            moveTo(x - c * 0.4f, cy - c)
            lineTo(x - c * 1.3f, cy)
            lineTo(x - c * 0.4f, cy + c)
        }
        val right = android.graphics.Path().apply {
            moveTo(x + c * 0.4f, cy - c)
            lineTo(x + c * 1.3f, cy)
            lineTo(x + c * 0.4f, cy + c)
        }
        canvas.drawPath(left, chevronPaint)
        canvas.drawPath(right, chevronPaint)
    }
}
