# Restormer fine-tune on heavy defocus (Colab)

Goal: take the published DPDD Restormer defocus model (the one the
app ships) and fine-tune it on the distribution it is weak on:
heavy defocus. The published model was trained on DPDD's mild to
moderate real defocus; this run adds synthetic disk blur at radius
4 to 24 (half of it spatially varying, as a depth-varying stand-in),
JPEG recompression at quality 60 to 95, and keeps the real DPDD
pairs in the mix so real bokeh behaviour is not forgotten.

Same architecture, same 26M parameters, same ONNX format at the
end. If it wins, the app model file is swapped and nothing else
changes.

## What you do

1. Download `Unblur_Restormer_Finetune.ipynb` from this folder.
2. Open https://colab.research.google.com, sign in with your
   Google account, choose File, Upload notebook, pick the file.
3. Runtime menu, Change runtime type, Hardware accelerator: T4
   GPU (free tier is fine).
4. Runtime menu, Run all. Approve the Google Drive mount prompt
   (checkpoints and data live in your Drive under
   `unblur-finetune/`, which is what makes the run resumable).
5. Leave the tab open while it works. The first session is mostly
   downloads (about 4 GB: pretrained weights plus the DPDD
   dataset), then training starts.
6. When Colab disconnects (free sessions end, this is normal),
   reopen the notebook and Run all again. Training resumes from
   the last checkpoint in Drive. Repeat across days as needed;
   the target is 60,000 iterations total.
7. When training is done (or far enough: the log prints a
   validation PSNR every 2,000 iterations and it has flattened),
   the Export cell produces `restormer_finetuned_fp16.onnx` in
   Drive under `unblur-finetune/export/`. Download it and send
   it back.

## What happens then

The returned model is measured on the standard protocol (real
test photo, disk radius 6, 14, 20, PSNR and edge energy) against
the current model (28.78 / 25.03 / 23.61). It ships in the app
only if it beats the current model at radius 14 and 20. A tie or
a loss is reported as one, with the numbers.

## Files

- `Unblur_Restormer_Finetune.ipynb`: the notebook, self-contained
  (the two scripts below are embedded in it verbatim).
- `finetune_restormer.py`: the training script. Architecture is
  loaded from the official Restormer repo with its basicsr
  imports stubbed, so the network is exactly the published one.
- `export_onnx.py`: checkpoint to ONNX FP32 + FP16, with a load
  and run sanity check in onnxruntime.
- `build_notebook.py`: regenerates the notebook from the two
  scripts so they cannot drift apart.

## Honest expectations

Free Colab gives a T4 and sessions that end without warning;
that is why everything checkpoints to Drive every 1,000
iterations and resumes. 60,000 iterations at patch 256, batch 4
is several sessions of work, not one sitting. The expected gain,
from the RealDefocus benchmark's data-scaling results, is a few
tenths of a dB on real defocus and hopefully more at the heavy
synthetic radii this run targets. It is the best lever available;
it is not a guarantee.
