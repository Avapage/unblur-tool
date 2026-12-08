# Unblur Tool

A generic, open source image deblur and sharpening tool.
Everything runs locally: a classical signal processing pipeline for
mild and moderate blur, and an optional local AI lane (NAFNet) for
heavy blur. No cloud APIs, no external generative services.

Two parts:

1. A Python CLI engine (numpy + Pillow, optional torch or
   onnxruntime for the AI lane).
2. An Android app (Kotlin, single activity, Android framework only).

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

- Weights are NOT bundled and are never downloaded automatically.
  Place `nafnet_gopro_width32.onnx` (preferred, onnxruntime) or
  `nafnet_gopro_width32.pth` (torch) in `models/`. Exact download
  source, file contract and licence check: [models/README.md](models/README.md).
- Inference is tiled (256 px tiles, 32 px overlap, raised cosine
  blending) so full resolution photos fit in memory.
- If the model or runtime is missing, the CLI exits with code 2 and
  a message saying exactly what to place where. The classical
  pipeline is unaffected.
- Android: the app looks for the asset
  `nafnet_gopro_width32_fp16.onnx` (about 34 MB in FP16, inside the
  phone budget). Without it, the heavy button says so and falls back
  to the classical pipeline.
- The AI lane is not benchmarked in this repo yet: the sandbox that
  built it could not fetch the official weights (Google Drive
  returned a warning page instead of the file). No AI quality
  numbers are claimed. See BENCHMARK.md.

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

Features: pick an image, move a strength slider (0.0 to 3.0) with a
live preview, save the result to `Pictures/UnblurTool` via
MediaStore, plus a heavy blur button for the AI lane described
above. The on device pipeline mirrors the Python stages as far as
Bitmap pixel code allows: bilateral style denoise pre pass on
luminance, multi scale detail on luminance applied as a gain ratio.
The FFT deconvolution stage is approximated on device by the multi
scale detail stage. No external dependencies, no network.
Minimum SDK 26, target SDK 34.

### Get the APK

APKs are built on GitHub, not locally: pushing a version tag (for
example `v0.2.0`) runs `.github/workflows/release.yml`, which sets
up JDK 17 and the Android SDK, builds with Gradle 8.7 and publishes
the APK as a GitHub Release asset. The workflow uses the Gradle
distribution from the setup action because the repo ships
`gradle-wrapper.properties` without a wrapper jar.

The published APK is the **debug build, signed with the standard
Android debug key**: no release keystore or signing secrets exist
in this project. It is for sideloading and testing.

### Build in Android Studio

1. Open the `android/` folder in Android Studio.
2. Let Gradle sync (it downloads Gradle 8.7 and AGP 8.5.2).
3. Run the `app` configuration, or Build, Build APK(s).

## Repository layout

```text
unblur/            Python engine, CLI and AI lane (python -m unblur)
models/            AI model slot (weights not bundled), see its README
tests/             Synthetic self check and benchmark
android/           Android Studio project
RESEARCH.md        Model selection research and licence checks
BENCHMARK.md       Synthetic benchmark, v1 vs v2, AI lane status
.github/workflows/ CI release build for the APK
```

## License

MIT, see LICENSE.
