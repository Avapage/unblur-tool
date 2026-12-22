# Unblur Tool: offline photo deblur for Android

![Unblur Tool, free offline Android app to unblur blurry photos on device with AI defocus fix, motion deblur and enhance, no uploads and no internet permission](docs/social-preview.png)

Unblur blurry photos on your phone, fully offline. On-device AI
defocus fix (Restormer), motion deblur (NAFNet), Real-ESRGAN
enhance and mathematical deconvolution, with no uploads, no
account and no INTERNET permission. Also a Python CLI engine for
desktop deblurring.

<p align="center">
  <a href="android/"><img src="https://img.shields.io/badge/Android-10%2B-3DDC84?style=flat-square&logo=android&logoColor=white" alt="Android 10+"></a>
  <a href="android/"><img src="https://img.shields.io/badge/Kotlin-1.9-7F52FF?style=flat-square&logo=kotlin&logoColor=white" alt="Kotlin"></a>
  <a href="android/"><img src="https://img.shields.io/badge/Material%203-dynamic%20color-757575?style=flat-square&logo=materialdesign&logoColor=white" alt="Material 3"></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/ONNX%20Runtime-1.22-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX Runtime 1.22"></a>
  <a href="#python-cli"><img src="https://img.shields.io/badge/Python-CLI-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python CLI"></a>
  <a href="../../releases"><img src="https://img.shields.io/badge/APK-GitHub%20Releases-006A72?style=flat-square&logo=github&logoColor=white" alt="APK releases"></a>
  <a href="../../releases"><img src="https://img.shields.io/badge/APK-158%20MB-455A64?style=flat-square" alt="APK size"></a>
</p>

<p align="center">
  <a href="PRIVACY.md"><img src="https://img.shields.io/badge/100%25-offline-2E7D32?style=flat-square" alt="100% offline"></a>
  <a href="#android-app"><img src="https://img.shields.io/badge/no-INTERNET%20permission-C62828?style=flat-square" alt="No INTERNET permission"></a>
  <a href="#heavy-blur-ai-lane"><img src="https://img.shields.io/badge/AI-on%20device-6A1B9A?style=flat-square" alt="On-device AI"></a>
  <a href="#heavy-blur-ai-lane"><img src="https://img.shields.io/badge/Restormer-defocus-455A64?style=flat-square" alt="Restormer"></a>
  <a href="#heavy-blur-ai-lane"><img src="https://img.shields.io/badge/NAFNet-motion%20blur-455A64?style=flat-square" alt="NAFNet"></a>
  <a href="#android-app"><img src="https://img.shields.io/badge/Real--ESRGAN-enhance-455A64?style=flat-square" alt="Real-ESRGAN"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Avapage/unblur-tool?style=flat-square&color=blue" alt="License"></a>
</p>

<p align="center">
  <a href="../../releases"><img src="https://img.shields.io/github/v/release/Avapage/unblur-tool?label=latest%20release&color=006A72&style=flat-square" alt="Latest release"></a>
  <a href="../../releases"><img src="https://img.shields.io/github/release-date/Avapage/unblur-tool?label=released&color=006A72&style=flat-square" alt="Release date"></a>
  <a href="../../actions"><img src="https://img.shields.io/github/actions/workflow/status/Avapage/unblur-tool/release.yml?label=build&style=flat-square" alt="Build"></a>
  <a href="../../releases"><img src="https://img.shields.io/github/downloads/Avapage/unblur-tool/total?color=2E7D32&style=flat-square" alt="Downloads"></a>
  <a href="../../stargazers"><img src="https://img.shields.io/github/stars/Avapage/unblur-tool?color=F9A825&style=flat-square" alt="GitHub stars"></a>
  <a href="../../commits"><img src="https://img.shields.io/github/last-commit/Avapage/unblur-tool?color=455A64&style=flat-square" alt="Last commit"></a>
  <a href="../../issues"><img src="https://img.shields.io/github/issues/Avapage/unblur-tool?color=455A64&style=flat-square" alt="Open issues"></a>
</p>


[Android app](#android-app) · [Python CLI](#python-cli) ·
[How it works](#the-classical-pipeline-v2) ·
[AI lane](#heavy-blur-ai-lane) · [Research](RESEARCH.md) ·
[Benchmark](BENCHMARK.md)

## Why

Most unblur apps upload your photo to a server. This one cannot:
the Android app declares no INTERNET permission and contains no
network code, so every model runs on the phone and the photo
never leaves it. Heavy defocus and motion blur get learned
restoration; mild blur gets mathematical deconvolution; the
app names the method and backend that actually ran after every
job instead of falling back silently.

## Features

- **Fix out-of-focus photos** with Restormer AI defocus
  deblurring, trained on real defocus pairs (DPDD), plus an
  AI defocus MAX mode for the heaviest blur.
- **Remove motion blur** from camera shake with NAFNet.
- **Enhance soft photos** automatically: a sharpness check picks
  the working scale, Real-ESRGAN rebuilds detail, output returns
  at the loaded size (photos load at up to 2048 px).
- **Mathematical deblur** with no AI: blind blur estimation,
  Wiener deconvolution and Richardson-Lucy, plus a manual disk
  kernel mode for defocus.
- **Before and after comparison**, hold to peek at the original,
  progress and cancel on every model lane.
- **Private by construction:** no INTERNET permission, no
  account, no analytics, originals never overwritten, saved
  results carry no copied EXIF metadata.
- **Material 3 interface** with dynamic color and dark mode.
- **Python CLI** with the full classical pipeline for desktop
  deblurring.

| Blur problem | Method | Engine | Speed |
| --- | --- | --- | --- |
| Slightly soft photo | Enhance | Real-ESRGAN x4 | Slow |
| Out of focus | AI defocus fix | Restormer | Slow |
| Heaviest defocus | AI defocus MAX | Restormer + Real-ESRGAN x4plus | Very slow |
| Camera shake, motion blur | AI deblur | NAFNet | Slow |
| Mild blur, automatic | Mathematical deblur | Wiener + Richardson-Lucy | Medium |
| Defocus, manual control | Defocus fix | Disk deconvolution | Medium |
| Quick crispness | Classical sharpen | Multi-scale detail | Fast |
| Motion blur plus crispness | AI + sharpen | NAFNet + sharpen | Slower |

## Download

Get the APK from [GitHub Releases](../../releases): download
`unblur-tool-vX.Y.Z.apk`, allow installs from your browser if
Android asks, and open it. Requires Android 10 or newer. The
first launch asks you to accept the terms of use. Updates install
over older versions from v0.9.0 onward; coming from v0.8.0 or
older, uninstall once first because the signing key changed.

Two parts:

1. A Python CLI engine (numpy + Pillow, optional torch or
   onnxruntime for the AI lane).
2. An Android app (Kotlin, single activity, Material 3 UI with
   dynamic color) with ONNX Runtime for Android and four bundled
   on-device models: Real-ESRGAN x4 (main Enhance mode),
   Restormer (defocus), Real-ESRGAN x4plus (defocus MAX finish)
   and NAFNet (motion blur). The models are fetched by CI into the APK
   assets at build time and verified against pinned SHA-256
   hashes; the app itself has no INTERNET permission and never
   downloads anything.

## The classical pipeline (v2)

Six stages, in order. Deconvolution runs per channel with one shared
PSF (the identical filter on every channel is what keeps it colour
neutral); the detail and contrast stages run on luminance only.

1. **Noise estimation.** Immerkaer Laplacian method estimates the
   noise sigma, which sets the Wiener noise to signal ratio
   automatically instead of guessing it.
2. **Edge preserving pre denoise** (optional, `--denoise`). A
   bilateral filter smooths flat areas while keeping edges, so the
   deconvolution does not amplify noise into ringing.
3. **PSF estimation.** Either the sigma you pass, a parametric motion
   kernel (`--psf motion --motion-length 9 --motion-angle 30`), or a
   blind estimate (`--psf auto`) that measures how much strong edge
   gradients fall off under a known extra blur and inverts the ratio.
4. **Deconvolution.** Wiener in the FFT domain (with a gain cap where
   the PSF transfer is near zero), or Richardson-Lucy iterations with
   a damped, clamped update that suppresses halos, or `both`: the two
   run from the same input and are blended 0.35 Wiener / 0.65 Lucy,
   which measured better than either alone or in sequence. Borders
   are reflection padded before the FFT, which replaces edge tapering
   and removes circular wrap ringing.
5. **Multi scale detail enhancement.** The luminance is split into
   detail layers at sigma 0.8, 2.0 and 4.0; fine detail is amplified
   more than coarse detail, every layer is clamped, and the result is
   applied to RGB as a per pixel gain ratio so colour ratios and hue
   are preserved and no colour halos appear.
6. **Local contrast** (optional). `--clahe` runs CLAHE on luminance
   (histograms clipped at 2x the mean bin count, bilinear blending
   between tiles). `--autocontrast` keeps the v1 global percentile
   stretch.

### Honest limits

Classical deconvolution cannot recover information that heavy blur
destroyed. Where the PSF transfer function is effectively zero, the
signal is gone, and any method that appears to restore it is
inventing detail. That is exactly the gap the AI lane below exists
for: a learned model can plausibly reconstruct heavy blur, at the
cost of sometimes hallucinating. For mild and moderate blur with a
roughly known PSF, the classical pipeline is exact, predictable and
needs no model at all.

## Heavy blur AI lane

`--method ai` runs **NAFNet** (GoPro deblurring variant) locally.
Model selection research, including the licence checks and the hard
phone feasibility gate that picked the width32 variant over
Restormer, MPRNet, FFTformer and others, is in [RESEARCH.md](RESEARCH.md).

- For the Python CLI the weights are NOT bundled and are never
  downloaded automatically. Place `nafnet_gopro_width32.onnx`
  (preferred, onnxruntime) or `nafnet_gopro_width32.pth` (torch)
  in `models/`. Exact download source, file contract and licence
  check: [models/README.md](models/README.md).
- Inference is tiled (256 px tiles, 32 px overlap, raised cosine
  blending) so full resolution photos fit in memory.
- If the model or runtime is missing, the CLI exits with code 2 and
  a message saying exactly what to place where. The classical
  pipeline is unaffected.
- Android: the models ARE bundled. CI downloads the FP16 ONNX
  conversions into the app assets and verifies their SHA-256
  hashes before building (NAFNet width32 for motion blur,
  Restormer for defocus, Real-ESRGAN general x4v3 for the
  Enhance mode, Real-ESRGAN x4plus for AI defocus MAX). If a model fails to load on a device, the app
  says so on screen; it never substitutes another method
  silently, and after every job the status line names the method
  and backend (NNAPI or CPU) that actually ran.
- Measured on a real photo (details in RESEARCH.md): NAFNet
  takes synthetic motion blur from PSNR 23.65 to 30.01;
  Restormer takes disk defocus radius 6 from 26.72 to 28.78;
  the Real-ESRGAN Enhance pipeline raises edge energy about
  20x on a moderately defocused photo.

## Python CLI

### Setup

```bash
cd unblur-tool
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# optional, AI lane only: pip install onnxruntime, or the CPU torch build
```

### Usage

```bash
.venv/bin/python -m unblur input.jpg -o output.jpg --strength 1.5
.venv/bin/python -m unblur input.jpg -o output.jpg --method lucy --iterations 30 --denoise --psf auto
.venv/bin/python -m unblur input.jpg -o output.jpg --method wiener --psf motion --motion-length 12 --motion-angle 25
.venv/bin/python -m unblur input.jpg -o output.jpg --method both --clahe --strength 2.0
.venv/bin/python -m unblur input.jpg -o output.jpg --method ai
```

Options:

| Flag | Default | Meaning |
| --- | --- | --- |
| `-o, --output` | required | Output image path |
| `--strength` | 1.0 | Deblur strength, 0 to 4 |
| `--sigma` | 1.5 | Assumed Gaussian blur radius in pixels |
| `--method` | both | `unsharp`, `wiener`, `lucy`, `both`, `ai` |
| `--psf` | given | `given`, `gaussian`, `motion`, `auto` (blind sigma) |
| `--denoise` | off | Bilateral pre denoise before deconvolution |
| `--iterations` | 20 | Richardson-Lucy iterations |
| `--clahe` | off | CLAHE local contrast on luminance |
| `--autocontrast` | off | v1 percentile auto contrast |
| `--motion-length` | 9 | Motion PSF length in pixels |
| `--motion-angle` | 0 | Motion PSF angle in degrees |
| `--model` | auto | AI model path for `--method ai` |

### Benchmark and self check (synthetic images only)

```bash
.venv/bin/python tests/benchmark.py   # writes BENCHMARK.md
.venv/bin/python tests/self_check.py
```

Benchmark summary (two synthetic scenes, four known kernels, full
table in BENCHMARK.md): the v2 pipeline beats the blurred input on
PSNR and SSIM in all 8 cases, and beats the v1 pipeline on both
metrics in all 8 cases. Examples: photo scene, Gaussian sigma 2,
PSNR 23.76 blurred / 24.42 v1 / 25.37 v2; photo scene, motion
length 15, PSNR 21.84 / 18.61 / 23.98, SSIM 0.8171 / 0.5968 / 0.8598.

## Android app

Project location: `android/`

Features: pick an image (EXIF orientation honoured), then either
tap **Enhance photo**, the automatic main mode (a sharpness check picks
a 50% or 35% working scale, Real-ESRGAN x4 rebuilds detail in
blended tiles, and the result is resized back to the loaded
size; photos load at up to 2048 px), or pick one of the other methods: classical
sharpen with a strength slider (0.0 to 3.0), mathematical
deconvolution, manual disk defocus with a radius slider, NAFNet
for motion blur, Restormer for defocus, AI defocus MAX
(Restormer plus Real-ESRGAN x4plus, for the heaviest blur), or
AI + sharpen (NAFNet plus a light sharpen).
Before and after comparison (split view, or hold the image to see
the original), a progress bar and cancel button for the model
lanes, and results saved as new files to `Pictures/UnblurTool`
via MediaStore (originals are never overwritten). The UI is
Material 3 with dynamic color (wallpaper palette on Android 12+,
brand scheme below that) and follows the system light/dark
setting. Dependencies: ONNX Runtime for Android 1.22.0, Material
Components 1.12.0, AndroidX AppCompat and Kotlin. No INTERNET
permission, no network code. Minimum SDK 29 (Android 10),
target SDK 34.

### Get the APK

APKs are built on GitHub, not locally: pushing a version tag (for
example `v0.9.0`) runs `.github/workflows/release.yml`, which sets
up JDK 17 and the Android SDK, fetches the model files into the
app assets (hash verified), builds with Gradle 8.7 and publishes
the APK as a GitHub Release asset. The workflow uses the Gradle
distribution from the setup action because the repo ships
`gradle-wrapper.properties` without a wrapper jar.

Since v0.9.0 the published APK is the **release build, signed
with the project's permanent keystore** (kept in GitHub secrets:
KEYSTORE_BASE64, KEYSTORE_PASSWORD, KEY_ALIAS, KEY_PASSWORD), so
updates install over each other. Builds up to v0.8.0 were debug
signed, and the debug key is generated per CI machine, which
could block updates; installing v0.9.0 over an older build
requires uninstalling the old app once.

### Build in Android Studio

1. Open the `android/` folder in Android Studio.
2. Let Gradle sync (it downloads Gradle 8.7 and AGP 8.5.2).
3. Run the `app` configuration, or Build, Build APK(s).

## Repository layout

```text
unblur/            Python engine, CLI and AI lane (python -m unblur)
models/            AI model slot for the Python CLI (weights not
                   bundled there; the Android app bundles its own
                   via CI), see its README
signing/           Release keystore and credentials (gitignored,
                   never committed; the CI copy lives in GitHub
                   secrets)
tests/             Synthetic self check and benchmark
android/           Android Studio project
RESEARCH.md        Model selection research and licence checks
BENCHMARK.md       Synthetic benchmark, v1 vs v2, AI lane status
.github/workflows/ CI release build for the APK
```

## FAQ

### How do I unblur a photo on Android without uploading it?

Install the APK from Releases, accept the terms on first
launch, tap the preview to pick the photo, choose a method and
tap Enhance photo. Everything runs on the
phone: the app has no INTERNET permission, so uploading is
impossible rather than merely promised against.

### Can an out-of-focus photo actually be fixed?

Partly. Heavy defocus destroys fine detail permanently, so no
tool can recover the original exactly. Restormer reconstructs
plausible detail learned from real defocus photo pairs, which
usually turns an unusable photo into a clearly sharper one. The
app labels synthesised detail honestly instead of pretending the
original came back.

### What is the difference between defocus blur and motion blur?

Defocus blur spreads every point into a disk because the lens
focused at the wrong distance. Motion blur smears points along a
path because the camera or subject moved. They need different
mathematics, which is why this app ships separate Restormer
(defocus) and NAFNet (motion) models instead of one generic
sharpen filter.

### Is Unblur Tool free?

Yes. The app and source are MIT licensed, with no ads, no
account and no paid tier. Bundled models keep their own open
licences, listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

### Why is the APK about 158 MB?

Four AI models are bundled inside the app so it works fully
offline: Restormer, NAFNet and two Real-ESRGAN variants. Nothing
is downloaded at runtime.

### Does it work on iPhone or desktop?

The app is Android only. On desktop, the Python CLI in this
repository runs the classical deblur engine and an optional
local AI lane.

## Legal

- [Privacy Policy](PRIVACY.md): no data collection, no INTERNET
  permission, everything on device.
- [Terms of Use](TERMS.md): accepted in the app on first launch
  before anything can be processed; your images are your
  responsibility; AI output is plausible detail rather than
  proof, no warranty.
- [Third-Party Notices](THIRD_PARTY_NOTICES.md): bundled model
  and library licences with full texts (Restormer and NAFNet MIT,
  Real-ESRGAN BSD 3-Clause, ONNX Runtime MIT, Material and
  AndroidX Apache 2.0).
- [Security Policy](SECURITY.md): supported versions, reporting,
  and the release signing certificate fingerprint.

## License

MIT, see LICENSE.
