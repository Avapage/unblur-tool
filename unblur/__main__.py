"""CLI: python -m unblur input.jpg -o output.jpg --strength 1.5

Classical pipeline options:
  --strength FLOAT     0 to 4, default 1.0
  --sigma FLOAT        assumed Gaussian blur radius, default 1.5
  --method CHOICE      unsharp, wiener, lucy, both (default), ai
  --psf CHOICE         given, gaussian, motion, auto (blind sigma)
  --denoise            bilateral pre denoise before deconvolution
  --iterations INT     Richardson-Lucy iterations, default 20
  --clahe              CLAHE local contrast on luminance
  --autocontrast       percentile auto contrast (v1 behaviour)
  --motion-length INT  motion PSF length in pixels, default 9
  --motion-angle FLOAT motion PSF angle in degrees, default 0

Heavy blur AI lane:
  --method ai          local NAFNet inference, needs a model file
  --model PATH         model file (default: first match in models/)
"""
import argparse
import sys

import numpy as np
from PIL import Image

from .engine import deblur


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="unblur",
        description="Classical deblur pipeline plus a local AI heavy blur lane. No cloud, no generative APIs.")
    p.add_argument("input", help="input image (jpg, png, webp, bmp)")
    p.add_argument("-o", "--output", required=True, help="output image path")
    p.add_argument("--strength", type=float, default=1.0, help="deblur strength 0 to 4 (default 1.0)")
    p.add_argument("--sigma", type=float, default=1.5, help="assumed blur sigma in pixels (default 1.5)")
    p.add_argument("--method", choices=["unsharp", "wiener", "lucy", "both", "ai"], default="both")
    p.add_argument("--psf", choices=["given", "gaussian", "motion", "auto"], default="given")
    p.add_argument("--denoise", action="store_true", help="bilateral pre denoise")
    p.add_argument("--iterations", type=int, default=20, help="Richardson-Lucy iterations (default 20)")
    p.add_argument("--clahe", action="store_true", help="CLAHE local contrast on luminance")
    p.add_argument("--autocontrast", action="store_true", help="apply percentile auto contrast")
    p.add_argument("--motion-length", type=int, default=9, help="motion PSF length in pixels (default 9)")
    p.add_argument("--motion-angle", type=float, default=0.0, help="motion PSF angle in degrees (default 0)")
    p.add_argument("--model", default=None, help="AI model path for --method ai")
    args = p.parse_args(argv)

    if not (0.0 <= args.strength <= 4.0):
        p.error("--strength must be between 0 and 4")
    if args.iterations < 1:
        p.error("--iterations must be >= 1")

    with Image.open(args.input) as im:
        mode = im.mode
        rgb = im.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float64)

    if args.method == "ai":
        from .ai_lane import AiLaneError, run_ai
        try:
            out = run_ai(arr, model_path=args.model)
        except AiLaneError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    else:
        out = deblur(arr, strength=args.strength, sigma=args.sigma,
                     method=args.method, do_auto_contrast=args.autocontrast,
                     psf=args.psf, denoise=args.denoise,
                     iterations=args.iterations, do_clahe=args.clahe,
                     motion_length=args.motion_length,
                     motion_angle=args.motion_angle)

    result = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
    if mode == "L":
        result = result.convert("L")
    result.save(args.output)
    print(f"wrote {args.output} ({result.size[0]}x{result.size[1]}, method={args.method}, strength={args.strength})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
