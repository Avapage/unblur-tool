"""Classical image deblur and sharpening engine.

No generative AI, no network calls, no external models.
Methods:
  - Gaussian blur estimation with a separable kernel (numpy only)
  - Unsharp masking
  - Wiener deconvolution approximation in the frequency domain,
    assuming a Gaussian point spread function
  - Contrast-limited sharpening: the per-pixel correction is clamped
    so highlights and shadows do not blow out
  - Optional percentile auto contrast

All functions take and return float arrays in range 0..255 with
shape (height, width, channels).
"""
import numpy as np


def gaussian_kernel1d(sigma: float, radius: int = None) -> np.ndarray:
    if sigma <= 0:
        return np.array([1.0])
    if radius is None:
        radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x ** 2) / (2.0 * sigma ** 2))
    return k / k.sum()


def blur_axis(img: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    radius = len(kernel) // 2
    pad = [(0, 0)] * img.ndim
    pad[axis] = (radius, radius)
    padded = np.pad(img, pad, mode="edge")
    out = np.zeros_like(img, dtype=np.float64)
    # Separable convolution by shifting and adding, simple and dependency free.
    slices_base = [slice(None)] * img.ndim
    for i, w in enumerate(kernel):
        sl = list(slices_base)
        start = i
        end = start + img.shape[axis]
        sl[axis] = slice(start, end)
        out += w * padded[tuple(sl)]
    return out


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    k = gaussian_kernel1d(sigma)
    out = blur_axis(img.astype(np.float64), k, axis=1)
    out = blur_axis(out, k, axis=0)
    return out


def unsharp_mask(img: np.ndarray, sigma: float = 1.5, amount: float = 1.0,
                 limit: float = 60.0) -> np.ndarray:
    """Unsharp mask with contrast limiting (the correction is clamped)."""
    blurred = gaussian_blur(img, sigma)
    correction = np.clip(img - blurred, -limit, limit)
    return np.clip(img + amount * correction, 0, 255)


def wiener_deconvolve(img: np.ndarray, sigma: float = 1.5,
                      k_noise: float = 0.01) -> np.ndarray:
    """Wiener deconvolution approximation assuming a Gaussian PSF.

    Per channel FFT, H is the Fourier transform of a Gaussian,
    estimate = conj(H) / (|H|^2 + K) * spectrum.
    K is the noise to signal ratio, larger K means gentler deblur.
    """
    out = np.empty_like(img, dtype=np.float64)
    h, w = img.shape[0], img.shape[1]
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    # Fourier transform of a Gaussian is a Gaussian.
    H = np.exp(-2.0 * (np.pi ** 2) * (sigma ** 2) * (fx ** 2 + fy ** 2))
    denom = (np.abs(H) ** 2) + k_noise
    filt = np.conj(H) / denom
    for c in range(img.shape[2]):
        spectrum = np.fft.fft2(img[:, :, c])
        out[:, :, c] = np.real(np.fft.ifft2(spectrum * filt))
    return np.clip(out, 0, 255)


def auto_contrast(img: np.ndarray, low_pct: float = 1.0,
                  high_pct: float = 99.0) -> np.ndarray:
    out = np.empty_like(img, dtype=np.float64)
    for c in range(img.shape[2]):
        channel = img[:, :, c]
        lo = np.percentile(channel, low_pct)
        hi = np.percentile(channel, high_pct)
        if hi - lo < 1e-6:
            out[:, :, c] = channel
        else:
            out[:, :, c] = np.clip((channel - lo) * 255.0 / (hi - lo), 0, 255)
    return out


def deblur(img: np.ndarray, strength: float = 1.0, sigma: float = 1.5,
           method: str = "both", do_auto_contrast: bool = False) -> np.ndarray:
    """Main entry point. strength 0 means no change, 1 is moderate, 3 is strong."""
    if strength < 0:
        raise ValueError("strength must be >= 0")
    result = img.astype(np.float64)
    if method in ("wiener", "both") and strength > 0:
        # Stronger request means lower noise floor, so more recovery.
        k_noise = max(0.001, 0.05 / (1.0 + strength))
        result = wiener_deconvolve(result, sigma=sigma, k_noise=k_noise)
    if method in ("unsharp", "both") and strength > 0:
        result = unsharp_mask(result, sigma=sigma, amount=0.8 * strength)
    if do_auto_contrast:
        result = auto_contrast(result)
    return result


def laplacian_variance(gray: np.ndarray) -> float:
    """Sharpness metric used by the self check. Higher is sharper."""
    g = gray.astype(np.float64)
    lap = (-4.0 * g
           + np.roll(g, 1, axis=0) + np.roll(g, -1, axis=0)
           + np.roll(g, 1, axis=1) + np.roll(g, -1, axis=1))
    return float(lap.var())
