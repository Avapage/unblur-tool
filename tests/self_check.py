"""Self check on a SYNTHETIC image only.

Generates a sharp checkerboard plus gradient test image, blurs it,
runs the CLI on the blurred copy, and asserts the deblurred output
has a higher Laplacian variance (is sharper) than the blurred input.

Usage: python tests/self_check.py
Exit code 0 on pass, 1 on fail.
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from unblur.engine import gaussian_blur, laplacian_variance  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "tests" / "out"
WORK.mkdir(parents=True, exist_ok=True)


def make_sharp_image(size: int = 256) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.float64)
    cell = 16
    yy, xx = np.mgrid[0:size, 0:size]
    checker = ((xx // cell) + (yy // cell)) % 2
    img[:, :, 0] = checker * 200 + 30
    img[:, :, 1] = (xx / size) * 255.0
    img[:, :, 2] = (yy / size) * 255.0
    # A few sharp circles for edge content.
    for cy, cx, r in [(64, 64, 20), (180, 150, 30), (120, 210, 12)]:
        mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
        img[mask] = [240, 240, 240]
    return img


def main() -> int:
    sharp = make_sharp_image()
    blurred = gaussian_blur(sharp, sigma=2.0)

    blurred_path = WORK / "synthetic_blurred.png"
    output_path = WORK / "synthetic_deblurred.png"
    Image.fromarray(blurred.astype(np.uint8)).save(blurred_path)

    cmd = [sys.executable, "-m", "unblur", str(blurred_path),
           "-o", str(output_path), "--strength", "1.5", "--method", "both"]
    print("running:", " ".join(cmd))
    run = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    print(run.stdout.strip())
    if run.returncode != 0:
        print(run.stderr)
        print("FAIL: CLI exited non zero")
        return 1
    if not output_path.exists() or output_path.stat().st_size == 0:
        print("FAIL: output missing or empty")
        return 1

    deblurred = np.asarray(Image.open(output_path).convert("L"), dtype=np.float64)
    blurred_gray = blurred.mean(axis=2)
    sharp_gray = sharp.mean(axis=2)

    v_sharp = laplacian_variance(sharp_gray)
    v_blur = laplacian_variance(blurred_gray)
    v_out = laplacian_variance(deblurred)
    print(f"laplacian variance: sharp={v_sharp:.1f} blurred={v_blur:.1f} deblurred={v_out:.1f}")
    if not (v_out > v_blur):
        print("FAIL: deblurred output is not sharper than blurred input")
        return 1
    print("PASS: output exists and is sharper than the blurred input")
    return 0


if __name__ == "__main__":
    sys.exit(main())
