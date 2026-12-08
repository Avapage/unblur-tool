"""CLI: python -m unblur input.jpg -o output.jpg --strength 1.5

Options:
  --strength FLOAT   0 to 4, default 1.0
  --sigma FLOAT      assumed blur radius in pixels, default 1.5
  --method CHOICE    unsharp, wiener, or both (default both)
  --autocontrast     apply percentile auto contrast after deblur
"""
import argparse
import sys

import numpy as np
from PIL import Image

from .engine import deblur


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="unblur", description="Classical deblur and sharpening tool. No generative AI.")
    p.add_argument("input", help="input image (jpg, png, webp, bmp)")
    p.add_argument("-o", "--output", required=True, help="output image path")
    p.add_argument("--strength", type=float, default=1.0, help="deblur strength 0 to 4 (default 1.0)")
    p.add_argument("--sigma", type=float, default=1.5, help="assumed blur sigma in pixels (default 1.5)")
    p.add_argument("--method", choices=["unsharp", "wiener", "both"], default="both")
    p.add_argument("--autocontrast", action="store_true", help="apply auto contrast")
    args = p.parse_args(argv)

    if not (0.0 <= args.strength <= 4.0):
        p.error("--strength must be between 0 and 4")

    with Image.open(args.input) as im:
        mode = im.mode
        rgb = im.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float64)

    out = deblur(arr, strength=args.strength, sigma=args.sigma,
                 method=args.method, do_auto_contrast=args.autocontrast)

    result = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
    if mode == "L":
        result = result.convert("L")
    result.save(args.output)
    print(f"wrote {args.output} ({result.size[0]}x{result.size[1]}, method={args.method}, strength={args.strength})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
