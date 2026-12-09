# Research: local deblurring and restoration models

Written 2026-12-08 from the papers, official repos and model cards
linked below. Purpose: pick ONE model for the heavy blur lane of
this tool, under a hard phone feasibility gate.

## Selection gates

1. Licence permits private local use and bundling (code and weights
   checked separately).
2. Weights downloadable from an official or clearly authorised source.
3. ONNX export exists, or a PyTorch checkpoint that our engine can
   run and convert.
4. Phone gate (hard): TFLite or ONNX Runtime Mobile path, a quantized
   FP16 or INT8 variant or a width scaled small variant, ideally
   under about 50 MB of weights, tile based inference for full
   resolution photos, Android GPU or NNAPI delegate compatibility
   at least partially available.

## Candidates

### NAFNet (chosen)

- Paper: Simple Baselines for Image Restoration, ECCV 2022,
  arXiv:2204.04676. Authors: Chen, Chu, Zhang, Sun.
- Repo: https://github.com/megvii-research/NAFNet
- Licence: code MIT. Weights: distributed by the same repo (Google
  Drive and Baidu links in its readme); the repo has a single MIT
  LICENSE and no separate weights licence was found, so bundling
  into a distributed app needs a fresh check by the distributor.
  Private local use is fine.
- Weights: `NAFNet-GoPro-width32.pth` about 68 MB FP32 (Google Drive
  file id 1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj), width64 about 272 MB.
  No official ONNX; the architecture is plain convolutions, gates
  and pooling, so it exports cleanly to ONNX (our engine includes a
  standalone implementation and an export path, see models/README).
- Size and input: width32 about 17 M parameters, width64 about
  68 M. Any input size, internal padding to a multiple of 16, and
  the official test config adds a test time local converter for
  large images. Our lane tiles at 256 px instead.
- Reported results (official repo readme, RGB): GoPro width32
  32.87 dB PSNR, 0.9606 SSIM. GoPro width64 33.71 dB, 0.9668 SSIM.
  REDS width64 29.09 dB (denoising and deblurring family results in
  the paper).
- Phone gate: PASS with the width32 variant. FP16 ONNX is about
  34 MB, INT8 about 17 MB, both under the 50 MB target. All ops
  (conv, depthwise conv, pooling, elementwise multiply, LayerNorm
  over channels) exist in ONNX Runtime Mobile; NNAPI and GPU
  delegates cover the convolutions, LayerNorm may fall back to CPU,
  which is acceptable per tile. RAM: a 256 px tile at width 32 keeps
  the largest feature maps at 256x256x32 (about 8 MB per FP32
  tensor), with the full working set in the low hundreds of MB in
  FP32 and roughly half in FP16, inside a modern phone budget.
  Latency: no official phone numbers exist; the width32 model needs
  roughly an order of magnitude fewer MACs than MPRNet class models
  (the paper reports the width64 model at 65 GMACs for a 256x256
  input in the SIDD configuration family, width32 is about a
  quarter of that), so expect seconds per tile on CPU and well
  under a second per tile with a GPU delegate. These are estimates
  from the published compute figures, not measurements.
- Tradeoff taken: width64 is 0.84 dB better on GoPro but at 272 MB
  FP32 (about 136 MB even in FP16) it fails the phone gate. The app
  and the default engine lane use width32; width64 remains a
  desktop only option in the same code path.

### Restormer (runner up, fails phone size gate)

- Paper: Restormer: Efficient Transformer for High-Resolution Image
  Restoration, CVPR 2022, arXiv:2111.09881.
- Repo: https://github.com/swz30/Restormer
- Licence: code MIT, weights MIT (GitHub release v1.0).
- Weights: `motion_deblurring.pth`, 105 MB FP32, direct GitHub
  release download, the cleanest distribution of any candidate.
  26.13 M parameters. No official ONNX export.
- Reported results: GoPro 32.92 dB, 0.9496 SSIM; HIDE 31.23 dB,
  0.9345; RealBlur-R 35.91 dB, 0.9707 (Y channel); RealBlur-J
  28.44 dB, 0.8681 (Y channel).
- Phone gate: FAIL on size. FP32 is 105 MB, FP16 is still about
  53 MB, and its transposed attention blocks are heavier per tile
  than NAFNet convolutions, with weaker NNAPI coverage. It stays
  the best documented fallback if the size target is ever relaxed,
  because its weights licence is unambiguous and the download is a
  plain GitHub release asset.

### MPRNet (fails licence gate)

- Paper: Multi-Stage Progressive Image Restoration, CVPR 2021,
  arXiv:2102.02808.
- Repo: https://github.com/swz30/MPRNet
- Licence: the repo LICENSE is the SNU licence, which restricts use
  to non commercial academic purposes. That fails gate 1 for
  bundling into a general tool.
- Reported results: GoPro 32.66 dB. Weights via Google Drive.
- Phone gate: not evaluated further, licence already fails.

### FFTformer (fails licence verification)

- Paper: Efficient Frequency Domain-based Transformers for
  High-Quality Image Deblurring, CVPR 2023, arXiv:2211.12250.
- Repo: https://github.com/kkkls/FFTformer
- Reported results: GoPro 34.21 dB headline figure, 16.56 M
  parameters, the strongest small deblurrer in this list.
- Licence: no clear LICENSE file was found in the repo during this
  review, and the weights are Google Drive only. Unverified licence
  fails gate 1 today; worth revisiting if the repo adds one.

### AdaRevD (fails phone and verification gates)

- Paper: AdaRevD: Adaptive Patch Exiting Reversible Decoder Pushes
  the Limit of Image Deblurring, CVPR 2024, arXiv:2406.09135.
- Reported results: GoPro 34.60 dB, the highest in this list.
- Repo: https://github.com/DeepMed-Lab-ECNU/Single-Image-Deblur
- Licence and weight distribution were not clearly documented in
  the repo during this review, there is no ONNX export, and the
  multi decoder design is built for GPU servers, not phones.

### DeblurGAN-v2 (fails licence verification, dated quality)

- Paper: DeblurGAN-v2: Deblurring (Orders-of-Magnitude) Faster and
  Better, ICCV 2019 workshops, arXiv:1908.03826.
- Repo: https://github.com/KupynOrest/DeblurGANv2
- Reported results: GoPro 29.55 dB, 0.934 SSIM (Inception-ResNet
  backbone). The MobileNet variant is only about 4 MB and phone
  friendly, but quality is far below the 2022 models and the repo
  licence situation is not clearly documented.

### Real-ESRGAN (wrong task)

- Paper: Real-ESRGAN: Training Real-World Blind Super-Resolution
  with Pure Synthetic Data, ICCV 2021 workshops, arXiv:2107.10833.
- Repo: https://github.com/xinntao/Real-ESRGAN
- Licence: code and weights BSD 3-Clause, weights 67 MB on GitHub
  releases, ONNX and NCNN exports widely available.
- It is a 4x super resolver, not a same size deblurrer. It can
  sharpen as a side effect but does not solve heavy blur at native
  resolution, so it fails the task fit despite passing licence,
  download and phone size checks.

### SwinIR (wrong task)

- Paper: SwinIR: Image Restoration Using Swin Transformer, ICCV
  2021 workshops, arXiv:2108.10257.
- Repo: https://github.com/JingyunLiang/SwinIR
- Licence: code and weights Apache 2.0. ONNX exports exist for the
  super resolution models. There is no GoPro motion deblurring
  checkpoint (its restoration models cover denoising, JPEG artefact
  removal and super resolution), so it fails the task fit.

### HAT (wrong task, too large)

- Paper: Activating More Pixels in Image Super-Resolution
  Transformer, CVPR 2023, arXiv:2205.04437.
- Repo: https://github.com/XPixelGroup/HAT
- Licence: Apache 2.0 code and weights per the repo. The x4 model
  is about 85 MB and it is a super resolver only, with no deblur
  checkpoint. Fails task fit and the phone size target.

## Decision

NAFNet, GoPro width32 variant, is the only candidate that clears
every gate: MIT licensed repo, official weights, a PyTorch
checkpoint our engine runs directly and can export to ONNX, state
of the art class quality (32.87 dB on GoPro, within 0.05 dB of
Restormer at a third of the FP16 size), and a width scaled variant
that fits the phone budget in FP16 with ordinary ONNX Runtime
Mobile tiling.

## The mathematical method (added v0.4.0, user request)

Deblurring is an inverse problem: the observed image is the sharp
image convolved with a point spread function (PSF) plus noise.
The classical mathematics for inverting it, implemented as the
app's separate manual method, distinct from both the sharpening
enhancement and the AI lane:

- Wiener deconvolution (Wiener, 1949): the optimal linear inverse
  filter in the frequency domain, G = conj(H) / (|H|^2 + K), with
  K the noise to signal ratio. Needs a real K, so noise is
  estimated from the image itself (Immerkaer, 1996, Laplacian
  based estimator).
- Richardson-Lucy (Richardson, 1972; Lucy, 1974): iterative
  maximum likelihood deconvolution under Poisson noise, refines
  the Wiener result.
- Blind PSF estimation: the blur sigma is estimated by reblurring
  with a known sigma and comparing gradient energies
  (s = r / sqrt(R^2 - 1)); the raw estimator overshot by about
  15 percent in tests, corrected by a 0.9 factor.
- Spatially adaptive application: plain deconvolution scored
  BELOW the blurred input in PSNR on a real photo (ringing in
  smooth areas costs more than edges gain), so the correction is
  applied through a softened gradient edge mask. With the mask:
  Gaussian blur 2.5 improved PSNR 27.60 to 28.61 and Gaussian
  1.5 improved 30.18 to 31.49 on the same photo, using the same
  algorithm later ported to Kotlin (own radix-2 FFT, no native
  libraries). Gaussian and defocus blur are this method's home
  domain; motion blur belongs to the AI lane.

Follow-up measurements (v0.5.0): heavier Gaussian blur 3.5 gains
only +0.3 dB from one pass; a second pass (re-estimate, deblur
again) at strength 3 reaches +0.8 dB, so strength 2 and up now
runs two passes. Gaussian blur at sigma 5 gains nothing from
this method (the high frequencies are gone, not merely
attenuated), and motion blur gains nothing from a Gaussian PSF
at any setting (double pass makes it worse, 24.67 to 23.48):
blur type, not effort, is the deciding factor. A brute force
PSF search (candidate Gaussian sigmas and motion lengths and
angles scored by sharpness and reblur residual on a proxy) was
prototyped and rejected: it picked the wrong PSF family in
both test cases, because artifact energy scores as sharpness.
The shipped estimator (reblur gradient ratio for Gaussian,
NAFNet for motion) stays.

Defocus addendum (v0.6.0): the user confirmed their blur is
out of focus. Defocus is a disk (pillbox) kernel, not a
Gaussian, and the measurements explain the earlier "no effect"
reports: at disk radius 6 the Gaussian PSF method scored 26.33
against a blurred 26.72 (worse), at radius 8 it gained 0.05.
Disk PSF Wiener plus Richardson-Lucy with the true radius:
radius 4, 28.92 to 31.77; radius 6, 26.72 to 28.96; radius 8,
25.53 to 27.20. Radius tolerance: running radius 5 or 7 on a
radius 6 blur keeps most of the gain (27.96 and 28.56), radius
4 loses it, so the app ships a radius slider with a fast
Wiener-only preview for dialling in. Automatic radius
estimation failed twice (reblur residual picked radius 2 to 3
for true 4 to 8; the radial spectrum minimum sat at radius
about 2 regardless), so estimation is not shipped. The AI
answer is Restormer single image defocus (DPDD, 25.98 dB
published, MIT): an FP32 ONNX export converted to FP16 here
(55.9 MB, PSNR unchanged at 28.78 against 28.79 on radius 6)
matches the true radius disk result at every tested radius
with no settings, at about 80 to 90 seconds per 512 px frame
on the throttled build sandbox CPU. It ships as the AI defocus
method, tiled at 256, capped at 1024 px.

Large blur follow-up (v0.7.0): the user's photo is their own,
blurred by a manual focus error in pro mode (focus left at the
infinity end of the slider), so large uniform disk blur was
tested at radius 14, 20 and 26 on the same photo. The disk
calculation collapses there (radius 14: 23.41 to 23.97, radius
20: 22.10 to 22.18, radius 26: no gain), because a large disk
transfer function has so many zeros that most frequency bands
carry no signal to invert. Restormer degrades gracefully and
wins at every large radius (25.03, 23.61, 21.98). Stacking on
Restormer was measured and rejected: second pass 24.46 and
23.37 (worse), flip averaged TTA 25.20 and 23.52 (noise level,
triple cost), sharpening finish 24.06 and 23.23 (worse),
residual disk pass 24.83 and 23.64 (noise level). Model
swapping is also not the lever: on DPDD the field spans
Restormer 25.98 to 26.32 combined PSNR. The one shipped change
is headroom: the AI defocus lane cap rose from 1024 to 2048 px
so large photos are not downscaled before deblurring. The
remaining ceiling is physical: frequencies at the disk zeros
are absent from the file, and learned models can only fill in
plausible detail there.

Enhance mode addendum (v0.8.0): at the user's specification the
main mode is now Real-ESRGAN x4 (general x4v3, SRVGGNetCompact,
1.2M parameters, BSD-3-Clause; FP32 ONNX 4.9 MB, sha256
a946f7a9..., an export of the official v0.2.5.0 weights whose
own sha256 is 8dc7edb9...). The specified pipeline (downscale
to 50% or 35%, x4, resize back to the original size) was
validated on the usual test photo: at disk radius 6 the edge
energy (Laplacian variance) rose about 20x (0.00002 to 0.00045)
while PSNR stayed flat (26.72 to 26.28 at 50%, 26.87 at 35%),
which is the expected signature of a GAN restorer: it
synthesises plausible detail rather than recovering the exact
original pixels. At radius 14 the same pipeline barely moved
(0.00000 to 0.00003), so heavy defocus stays with the Restormer
lane, and RealESRGAN x4plus (RRDBNet) is the named alternative
if a heavier GAN is ever wanted, at about 64 MB and much slower
on a phone CPU. The scale auto rule uses the gradient energy
ratio against a 1.2 sigma reblur: sharp photo 1.44, radius 4
1.06, radius 6 and up 1.03 and below; the very soft threshold
sits at 1.04. The NAFNet lane was audited at the same time
(session loading, planar RGB 0..1 input, blended tile write
back, saved file equals the processed output) and is correct;
its invisibility on the user's photos is a blur type mismatch,
not a bug. One real bug was found and fixed in this version:
EXIF orientation was ignored at load, so rotated photos
displayed and saved sideways.

LaKDNet comparison (2026-12-09, at the user's request after
reviewing the Awesome-Deblurring list): LaKDNet-L (38.4M
parameters, DPDD 26.25, the stronger checkpoint) was run on
the same real photo protocol as the Restormer measurements.
It lost at every radius: radius 6, LaKDNet 27.49 against
Restormer 28.78; radius 14, 24.74 against 25.03; radius 20,
22.91 against 23.61. It was also about 3x slower per image on
the test CPU and its FP32 weights are 154 MB. Its small DPDD
benchmark edge does not transfer to large uniform defocus on
a real photo. Not shipped; do not re-test without new
evidence. Full log: ~/workspace/lakd-test/RESULTS.md.

Defocus MAX cascade (v0.10.0): at the user's insistence that
Restormer alone is not enough, the one remaining stronger
class was measured: Restormer followed by RealESRGAN x4plus
(RRDBNet, BSD-3-Clause; FP32 ONNX export sha256 4ed6a45a...,
converted locally to FP16, 33.7 MB, sha256 d213c132..., and
verified identical to FP32 on the test metric). At disk
radius 14 on the standard test photo: blurred edge energy
(Laplacian variance) 0.000002, Restormer 0.000124, cascade
0.002633 tiled at full size and 0.001901 via the 50 percent
route, that is 15 to 21 times Restormer's edge energy, while
PSNR eased from 25.03 to 24.16 and 24.62. This is the GAN
signature: synthesised texture that reads as sharpness, not
recovered detail, and the app labels it that way. Shipped as
the opt-in AI defocus MAX method (Restormer at up to 1024 px,
x4plus fed at up to 768 px, result resized back). The plain
Restormer lane stays the faithful option.

Criterion status for the chosen model: (a) licence permits private
local use, with the weights licence caveat recorded above; (b)
weights are downloadable from the official repo links, although
this sandbox could not fetch them (Google Drive returned its virus
scan warning page instead of the file, see BENCHMARK.md); (c) the
checkpoint runs in our engine through the standalone NAFNet
implementation in unblur/ai_lane.py and exports to ONNX; (d) size
is sane: 68 MB FP32 desktop, about 34 MB FP16 for the phone slot.
