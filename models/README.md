# AI model slot (heavy blur lane)

The heavy blur lane runs **NAFNet** (Chen et al., Simple Baselines
for Image Restoration, ECCV 2022) fully locally. No weights are
bundled in this repo and nothing is downloaded automatically.

## Expected files

Place ONE of these in this `models/` folder:

| File | Runtime | Notes |
| --- | --- | --- |
| `nafnet_gopro_width32.onnx` | onnxruntime | Preferred. FP32 about 68 MB, FP16 about 34 MB, INT8 about 17 MB |
| `nafnet_gopro_width32.pth` | torch (CPU build is fine) | Official GoPro width32 checkpoint, about 68 MB |
| `nafnet_gopro_width64.pth` | torch | Desktop quality option, about 272 MB, too big for the phone build |

Model contract: input NCHW float32, RGB in 0..1, any spatial size
(the engine pads to a multiple of 16 and tiles at 256 px with 32 px
overlap). Output: same size, RGB in 0..1, scale 1 (restoration, not
upscaling).

## Where the weights come from

Official repo: https://github.com/megvii-research/NAFNet
Its readme table links the GoPro checkpoints on Google Drive and
Baidu. The width32 GoPro file id on Google Drive is
`1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj`
(file name `NAFNet-GoPro-width32.pth`, reported GoPro PSNR 32.87,
SSIM 0.9606).

## Licence check (do this before bundling or redistributing)

The NAFNet repo code is MIT licensed, and the repo ships one LICENSE
file covering the project; no separate weights licence was found in
the repo during the review recorded in RESEARCH.md. Private local
use is the intended mode here. Before you bundle weights into an
app you distribute, or push them to any repo others can read,
re-check the repo LICENSE and the checkpoint source yourself.

## Converting the checkpoint to ONNX

With torch installed and the checkpoint in place, load it through
`unblur.ai_lane._run_torch` once to confirm it matches, then export
the built network with `torch.onnx.export` at a 1x3x256x256 dummy
input, opset 17, dynamic axes for height and width. For the phone
build, convert to FP16 (for example with onnxruntime's
float16 converter) to land near 34 MB.

## NAFNetLocal checkpoints

The official test options use `NAFNetLocal` (test time local
converter). Its converted state dict does not load into the plain
architecture. Use the plain training checkpoint (the file linked
above loads with `strict_load_g: true` in the official test options
and is the file this engine expects), or convert a Local checkpoint
back by reloading it in the official repo with the plain `NAFNet`
test options first.

## Android

Since v0.3.0 the model is bundled and working in the app. The
release workflow downloads an FP16 conversion of the official
GoPro width32 checkpoint (Hugging Face repo
`bihanikeshav/selects-onnx`, file `nafnet.onnx`, 36,041,772
bytes, sha256
`05b455663115b19de4577d7d092bcd52f34b51517a83c1679cf28a31f4078204`)
into `android/app/src/main/assets/nafnet_gopro_width32_fp16.onnx`
at build time and verifies the hash before building. The weights
are never stored in git. The app runs the model on device with
ONNX Runtime (tiled 384 px, NNAPI attempted, CPU fallback).
Verified before adoption on a real photo with motion blur 15:
PSNR 23.65 before, 30.01 after. Gaussian and defocus blur are
outside the GoPro training domain and gain little. A local build
without the asset keeps the classical method and reports that
the AI model failed to load.
