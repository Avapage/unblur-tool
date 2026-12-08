# Benchmark

Synthetic images only. Two scenes (photo like, checkerboard),
four known blur kernels. v1 is the original pipeline (analytic
Gaussian Wiener plus unsharp mask, all channels). v2 is the new
pipeline (denoise, PSF deconvolution per channel, multi scale
detail), run with `--method both --denoise --strength 1.5` and the
true kernel parameters. Higher PSNR and SSIM are better.

| Scene | Blur | Method | PSNR | SSIM | Laplacian var |
| --- | --- | --- | --- | --- | --- |
| photo | Gaussian sigma 2.0 | blurred | 23.76 | 0.8566 | 9 |
| photo | Gaussian sigma 2.0 | v1 | 24.42 | 0.8114 | 139 |
| photo | Gaussian sigma 2.0 | v2 | 25.37 | 0.8938 | 31 |
| photo | Gaussian sigma 3.5 (heavy) | blurred | 21.94 | 0.7898 | 2 |
| photo | Gaussian sigma 3.5 (heavy) | v1 | 21.75 | 0.6853 | 10 |
| photo | Gaussian sigma 3.5 (heavy) | v2 | 22.51 | 0.8042 | 3 |
| photo | Motion length 9, angle 30 | blurred | 23.70 | 0.8589 | 59 |
| photo | Motion length 9, angle 30 | v1 | 20.85 | 0.7111 | 633 |
| photo | Motion length 9, angle 30 | v2 | 25.60 | 0.8805 | 164 |
| photo | Motion length 15, angle 0 | blurred | 21.84 | 0.8171 | 152 |
| photo | Motion length 15, angle 0 | v1 | 18.61 | 0.5968 | 816 |
| photo | Motion length 15, angle 0 | v2 | 23.98 | 0.8598 | 195 |
| checker | Gaussian sigma 2.0 | blurred | 19.74 | 0.8475 | 175 |
| checker | Gaussian sigma 2.0 | v1 | 21.18 | 0.7951 | 390 |
| checker | Gaussian sigma 2.0 | v2 | 21.91 | 0.8823 | 239 |
| checker | Gaussian sigma 3.5 (heavy) | blurred | 17.22 | 0.7644 | 152 |
| checker | Gaussian sigma 3.5 (heavy) | v1 | 18.87 | 0.7145 | 102 |
| checker | Gaussian sigma 3.5 (heavy) | v2 | 19.09 | 0.8113 | 182 |
| checker | Motion length 9, angle 30 | blurred | 19.71 | 0.8528 | 221 |
| checker | Motion length 9, angle 30 | v1 | 17.81 | 0.7341 | 1036 |
| checker | Motion length 9, angle 30 | v2 | 22.87 | 0.8557 | 401 |
| checker | Motion length 15, angle 0 | blurred | 18.48 | 0.8056 | 407 |
| checker | Motion length 15, angle 0 | v1 | 17.14 | 0.7057 | 1356 |
| checker | Motion length 15, angle 0 | v2 | 22.09 | 0.8507 | 708 |

## Heavy blur AI lane

Not benchmarked. The chosen model is NAFNet (see RESEARCH.md).
Its official width32 GoPro weights are distributed only through
a Google Drive link, and the download attempt from this sandbox
returned the Google Drive virus scan warning HTML page instead
of the checkpoint file (URL tried:
https://drive.google.com/uc?export=download&id=1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj&confirm=t ,
file id 1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj from the official repo readme).
No AI PSNR or SSIM is claimed anywhere in this repo until the
weights are supplied and the lane is run for real.
