# Unblur Tool

A generic, open source image deblur and sharpening tool.
It uses classical signal processing only: no generative AI, no cloud
APIs, no external models. Everything runs locally, on your own engine.

Two parts:

1. A Python CLI engine (numpy + Pillow).
2. An Android app (Kotlin, single activity, Android framework only).

## What it does, and what it cannot do

Deblur here means: estimate the blurred signal, then boost the detail
that blur removed, using unsharp masking and a Wiener deconvolution
approximation that assumes a Gaussian blur. It sharpens soft photos
and recovers edge contrast. It cannot invent detail that was never
recorded, and very heavy blur, motion blur in one direction, and out
of focus faces will only improve partly. That is an honest limit of
any classical method.

## Python CLI

### Setup

```bash
cd unblur-tool
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

### Usage

```bash
.venv/bin/python -m unblur input.jpg -o output.jpg --strength 1.5
.venv/bin/python -m unblur input.png -o output.png --strength 2.0 --method wiener --sigma 2.0
.venv/bin/python -m unblur input.jpg -o output.jpg --strength 1.0 --method unsharp --autocontrast
```

Options:

| Flag | Default | Meaning |
| --- | --- | --- |
| `-o, --output` | required | Output image path |
| `--strength` | 1.0 | Deblur strength, 0 to 4 |
| `--sigma` | 1.5 | Assumed blur radius in pixels |
| `--method` | both | `unsharp`, `wiener`, or `both` |
| `--autocontrast` | off | Percentile auto contrast after deblur |

### Methods

- Unsharp mask: `out = in + amount * (in - gaussian_blur(in))`, with
  the correction clamped per pixel (contrast limited sharpening) so
  highlights do not blow out.
- Wiener deconvolution approximation: per channel FFT, Gaussian point
  spread function, filter `conj(H) / (|H|^2 + K)`. Stronger requests
  lower K, so more high frequency signal is recovered.
- Auto contrast: 1st to 99th percentile stretch per channel.

### Self check (synthetic image only)

```bash
.venv/bin/python tests/self_check.py
```

It generates a sharp checkerboard and gradient test image, blurs it,
runs the CLI, and checks that the output Laplacian variance (a standard
sharpness metric) is higher than the blurred input.

Verified result on 2026-12-08:

```text
laplacian variance: sharp=1620.7 blurred=175.0 deblurred=532.3
PASS: output exists and is sharper than the blurred input
```

## Android app

Project location: `android/`

Features: pick an image, move a strength slider (0.0 to 3.0) with a
live preview, save the result to `Pictures/UnblurTool` via MediaStore.
The sharpening is a Bitmap pixel unsharp mask (3x3 box blur applied
twice as a Gaussian approximation, correction clamped). No external
dependencies, no network, no generative APIs. Minimum SDK 26,
target SDK 34. On API 31+ devices `android.graphics.RenderEffect` is
available as an alternative GPU path; the pixel path is used by
default because it gives identical preview and saved results.

### Build in Android Studio

1. Open the `android/` folder in Android Studio.
2. Let Gradle sync (it downloads Gradle 8.7 and AGP 8.5.2).
3. Run the `app` configuration, or Build, Build APK(s).

### Build from the command line

Requires JDK 17 and the Android SDK (platform 34, build tools 34):

```bash
cd android
# first time only, generate the wrapper jar if it is missing:
#   gradle wrapper --gradle-version 8.7
./gradlew assembleDebug
# APK: app/build/outputs/apk/debug/app-debug.apk
```

## Repository layout

```text
unblur/            Python engine and CLI (python -m unblur)
tests/             Synthetic self check
android/           Android Studio project
dist/              Built APK, when one has been built locally
```

## License

MIT, see LICENSE.
