"""Benchmark: v1 pipeline vs v2 pipeline on SYNTHETIC images only.

Two synthetic scenes (a photo like scene with correlated colour
channels, shared texture and coloured shapes, and the checkerboard
scene from the self check), blurred with known Gaussian and motion
kernels. PSNR, SSIM and Laplacian variance are reported for the
blurred input, the v1 method and the v2 pipeline.

Usage: python tests/benchmark.py
Writes BENCHMARK.md at the repo root and prints the table.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unblur.engine import (deblur, gaussian_blur, laplacian_variance,  # noqa: E402
                           motion_psf, psf_fft, psnr, ssim,
                           unsharp_mask, wiener_deconvolve)
from tests.self_check import make_sharp_image  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def make_photo_scene(size: int = 256, seed: int = 7) -> np.ndarray:
    """Photo like synthetic scene: smooth colour background, shared
    multi scale texture (so channels stay correlated, as in real
    photos), coloured shapes, thin lines and a fine pattern patch."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    img = np.zeros((size, size, 3))
    img[:, :, 0] = 90 + 60 * xx / size
    img[:, :, 1] = 110 + 40 * yy / size
    img[:, :, 2] = 130 - 50 * xx / size
    tex = np.zeros((size, size))
    for sigma, amp in [(1.0, 14.0), (3.0, 22.0), (8.0, 30.0)]:
        noise = rng.normal(0, 1, (size, size, 1))
        tex += amp * gaussian_blur(noise, sigma)[:, :, 0] / 3.0
    img += tex[:, :, None]
    shapes = [((40, 40, 90, 120), (200, 80, 60)),
              ((150, 30, 210, 110), (60, 170, 90)),
              ((60, 160, 130, 230), (70, 90, 200)),
              ((170, 170, 235, 235), (210, 180, 70))]
    for (y0, x0, y1, x1), col in shapes:
        img[y0:y1, x0:x1] = col
    for cy, cx, r, col in [(200, 70, 26, (240, 240, 235)),
                           (80, 200, 18, (30, 30, 40))]:
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
        img[mask] = col
    # Thin lines and a fine checker patch for high frequency content.
    img[140:142, 20:236] = (20, 20, 20)
    img[20:236, 140:142] = (235, 235, 235)
    cell = 6
    patch = ((xx // cell) + (yy // cell)) % 2
    region = (slice(185, 235), slice(150, 220))
    img[region] = np.where(patch[region][:, :, None] > 0,
                           (225.0, 200.0, 160.0), (60.0, 70.0, 90.0))
    return np.clip(img, 0, 255)


def convolve_psf(img: np.ndarray, psf: np.ndarray) -> np.ndarray:
    out = np.empty_like(img)
    pad = max(psf.shape)
    for c in range(img.shape[2]):
        padded = np.pad(img[:, :, c], pad, mode="reflect")
        spectrum = np.fft.fft2(padded) * psf_fft(psf, padded.shape)
        full = np.real(np.fft.ifft2(spectrum))
        out[:, :, c] = full[pad:-pad, pad:-pad]
    return np.clip(out, 0, 255)


def v1_deblur(img: np.ndarray, sigma: float, strength: float = 1.5) -> np.ndarray:
    """The v1 pipeline, rebuilt from the preserved v1 primitives."""
    k_noise = max(0.001, 0.05 / (1.0 + strength))
    result = wiener_deconvolve(img, sigma=sigma, k_noise=k_noise)
    return unsharp_mask(result, sigma=sigma, amount=0.8 * strength)


def metrics(ref: np.ndarray, img: np.ndarray):
    return psnr(ref, img), ssim(ref, img), laplacian_variance(img.mean(axis=2))


def main() -> int:
    scenes = {"photo": make_photo_scene(), "checker": make_sharp_image()}
    cases = [
        ("Gaussian sigma 2.0", lambda im: gaussian_blur(im, 2.0),
         dict(sigma=2.0), dict(psf="gaussian", sigma=2.0)),
        ("Gaussian sigma 3.5 (heavy)", lambda im: gaussian_blur(im, 3.5),
         dict(sigma=3.5), dict(psf="gaussian", sigma=3.5)),
        ("Motion length 9, angle 30", lambda im: convolve_psf(im, motion_psf(9, 30)),
         dict(sigma=1.5), dict(psf="motion", motion_length=9, motion_angle=30)),
        ("Motion length 15, angle 0", lambda im: convolve_psf(im, motion_psf(15, 0)),
         dict(sigma=1.5), dict(psf="motion", motion_length=15, motion_angle=0)),
    ]
    lines = []
    lines.append("# Benchmark")
    lines.append("")
    lines.append("Synthetic images only. Two scenes (photo like, checkerboard),")
    lines.append("four known blur kernels. v1 is the original pipeline (analytic")
    lines.append("Gaussian Wiener plus unsharp mask, all channels). v2 is the new")
    lines.append("pipeline (denoise, PSF deconvolution per channel, multi scale")
    lines.append("detail), run with `--method both --denoise --strength 1.5` and the")
    lines.append("true kernel parameters. Higher PSNR and SSIM are better.")
    lines.append("")
    lines.append("| Scene | Blur | Method | PSNR | SSIM | Laplacian var |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    ok = True
    for scene_name, sharp in scenes.items():
        for case_name, blur_fn, v1_kw, v2_kw in cases:
            blurred = blur_fn(sharp)
            rows = [("blurred", blurred),
                    ("v1", v1_deblur(blurred, **v1_kw)),
                    ("v2", deblur(blurred, strength=1.5, method="both",
                                  denoise=True, iterations=20, **v2_kw))]
            vals = {}
            for label, out in rows:
                p, s, lv = metrics(sharp, out)
                vals[label] = (p, s)
                lines.append(f"| {scene_name} | {case_name} | {label} | "
                             f"{p:.2f} | {s:.4f} | {lv:.0f} |")
            if not (vals["v2"][0] > vals["blurred"][0]
                    and vals["v2"][1] > vals["blurred"][1]):
                ok = False
                lines.append(f"NOTE: v2 did not beat blurred on {scene_name} / {case_name}")
            if vals["v2"][0] < vals["v1"][0] or vals["v2"][1] < vals["v1"][1]:
                lines.append(f"NOTE: v2 below v1 on {scene_name} / {case_name} "
                             f"(v1 PSNR {vals['v1'][0]:.2f} SSIM {vals['v1'][1]:.4f}, "
                             f"v2 PSNR {vals['v2'][0]:.2f} SSIM {vals['v2'][1]:.4f})")
    lines.append("")
    lines.append("## Heavy blur AI lane")
    lines.append("")
    lines.append("Not benchmarked. The chosen model is NAFNet (see RESEARCH.md).")
    lines.append("Its official width32 GoPro weights are distributed only through")
    lines.append("a Google Drive link, and the download attempt from this sandbox")
    lines.append("returned the Google Drive virus scan warning HTML page instead")
    lines.append("of the checkpoint file (URL tried:")
    lines.append("https://drive.google.com/uc?export=download&id=1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj&confirm=t ,")
    lines.append("file id 1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj from the official repo readme).")
    lines.append("No AI PSNR or SSIM is claimed anywhere in this repo until the")
    lines.append("weights are supplied and the lane is run for real.")
    lines.append("")
    text = "\n".join(lines)
    (ROOT / "BENCHMARK.md").write_text(text)
    print(text)
    print("v2 beats blurred on PSNR and SSIM everywhere:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
