"""unblur: classical image deblur pipeline plus a local AI heavy
blur lane (NAFNet, weights not bundled). No cloud, no generative APIs."""
from .engine import (auto_contrast, clahe, deblur, estimate_blur_sigma,
                     estimate_noise_sigma, gaussian_blur, richardson_lucy,
                     unsharp_mask, wiener_deconvolve)

__version__ = "0.2.0"
__all__ = ["deblur", "gaussian_blur", "unsharp_mask", "wiener_deconvolve",
           "auto_contrast", "richardson_lucy", "clahe",
           "estimate_noise_sigma", "estimate_blur_sigma"]
