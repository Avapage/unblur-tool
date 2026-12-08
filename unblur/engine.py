"""Classical image deblur and sharpening engine, version 2.

No generative AI, no network calls, no external models in this module.
Multi stage pipeline (deconvolution per channel with a shared PSF,
detail and contrast stages on luminance only, colour is preserved):

  1. Noise estimation (Immerkaer Laplacian method) for an automatic
     Wiener noise to signal ratio.
  2. Optional edge preserving pre denoise (bilateral filter) so the
     deconvolution does not amplify noise into ringing.
  3. Blind PSF estimation option: Gaussian sigma estimated from the
     gradient falloff of strong edges, or a parametric motion kernel
     (length and angle).
  4. Deconvolution on a reflection padded image (edge handling that
     replaces FFT edge tapering and avoids border ringing):
     Wiener in the FFT domain, or Richardson-Lucy iterations with a
     damped update that suppresses halos.
  5. Multi scale detail enhancement: base plus detail layers at three
     scales, fine detail amplified more than coarse detail, every
     detail layer clamped so corrections cannot blow out.
  6. Optional CLAHE local contrast, or the v1 percentile auto contrast.

The v1 functions (unsharp_mask, wiener_deconvolve, auto_contrast) are
kept unchanged so old results stay reproducible and the benchmark can
compare v1 against v2.

All functions take and return float arrays in range 0..255 with
shape (height, width, channels), except helpers marked 2d which take
a single channel (height, width).
"""
import numpy as np


# ---------------------------------------------------------------- v1 core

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
    slices_base = [slice(None)] * img.ndim
    for i, w in enumerate(kernel):
        sl = list(slices_base)
        sl[axis] = slice(i, i + img.shape[axis])
        out += w * padded[tuple(sl)]
    return out


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    k = gaussian_kernel1d(sigma)
    out = blur_axis(img.astype(np.float64), k, axis=1)
    out = blur_axis(out, k, axis=0)
    return out


def unsharp_mask(img: np.ndarray, sigma: float = 1.5, amount: float = 1.0,
                 limit: float = 60.0) -> np.ndarray:
    blurred = gaussian_blur(img, sigma)
    correction = np.clip(img - blurred, -limit, limit)
    return np.clip(img + amount * correction, 0, 255)


def wiener_deconvolve(img: np.ndarray, sigma: float = 1.5,
                      k_noise: float = 0.01) -> np.ndarray:
    """v1 Wiener approximation: analytic Gaussian transfer function."""
    out = np.empty_like(img, dtype=np.float64)
    h, w = img.shape[0], img.shape[1]
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    H = np.exp(-2.0 * (np.pi ** 2) * (sigma ** 2) * (fx ** 2 + fy ** 2))
    filt = np.conj(H) / ((np.abs(H) ** 2) + k_noise)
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


def laplacian_variance(gray: np.ndarray) -> float:
    g = gray.astype(np.float64)
    lap = (-4.0 * g
           + np.roll(g, 1, axis=0) + np.roll(g, -1, axis=0)
           + np.roll(g, 1, axis=1) + np.roll(g, -1, axis=1))
    return float(lap.var())


# ------------------------------------------------------- colour handling

def rgb_to_ycbcr(img: np.ndarray) -> np.ndarray:
    """BT.601, float 0..255 in and out. Y is channel 0."""
    r, g, b = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return np.stack([y, cb, cr], axis=2)


def ycbcr_to_rgb(img: np.ndarray) -> np.ndarray:
    y, cb, cr = img[:, :, 0], img[:, :, 1] - 128.0, img[:, :, 2] - 128.0
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return np.clip(np.stack([r, g, b], axis=2), 0, 255)


# ------------------------------------------------------------ stage 1, 2

def estimate_noise_sigma(gray2d: np.ndarray) -> float:
    """Immerkaer noise estimate from the Laplacian response.

    Uses the mask [[1,-2,1],[-2,4,-2],[1,-2,1]] which cancels smooth
    image content to second order, so what remains is mostly noise.
    Returns sigma in the same 0..255 units as the input.
    """
    g = gray2d.astype(np.float64)
    lap = (g[:-2, :-2] - 2 * g[:-2, 1:-1] + g[:-2, 2:]
           - 2 * g[1:-1, :-2] + 4 * g[1:-1, 1:-1] - 2 * g[1:-1, 2:]
           + g[2:, :-2] - 2 * g[2:, 1:-1] + g[2:, 2:])
    h, w = lap.shape
    sigma = np.sqrt(np.pi / 2.0) * np.abs(lap).sum() / (6.0 * h * w)
    return float(sigma)


def bilateral_denoise(gray2d: np.ndarray, sigma_space: float = 2.0,
                      sigma_range: float = 25.0, radius: int = 2) -> np.ndarray:
    """Edge preserving bilateral filter, vectorised over shifts (2d)."""
    img = gray2d.astype(np.float64)
    padded = np.pad(img, radius, mode="edge")
    acc = np.zeros_like(img)
    wsum = np.zeros_like(img)
    h, w = img.shape
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            shifted = padded[radius + dy: radius + dy + h,
                             radius + dx: radius + dx + w]
            ws = np.exp(-(dx * dx + dy * dy) / (2.0 * sigma_space ** 2))
            wr = np.exp(-((shifted - img) ** 2) / (2.0 * sigma_range ** 2))
            weight = ws * wr
            acc += weight * shifted
            wsum += weight
    return acc / np.maximum(wsum, 1e-12)


# ------------------------------------------------------------ stage 3 PSF

def estimate_blur_sigma(gray2d: np.ndarray) -> float:
    """Blind Gaussian blur sigma from gradient falloff.

    A step edge blurred by a Gaussian of sigma s has a gradient peak
    proportional to 1/s. Blurring again with sigma 1 widens it to
    sqrt(s^2 + 1), so the ratio r of mean gradient magnitudes obeys
    r = s / sqrt(s^2 + 1), which inverts to s = r / sqrt(1 - r^2).
    Mean gradient magnitude over the whole image is used as a robust
    stand in for the edge peak ratio.
    """
    g = gray2d.astype(np.float64)

    def grad_map(x):
        gx = np.zeros_like(x)
        gy = np.zeros_like(x)
        gx[:, :-1] = np.abs(np.diff(x, axis=1))
        gy[:-1, :] = np.abs(np.diff(x, axis=0))
        return gx + gy

    g0 = grad_map(g)
    if g0.max() < 1e-9:
        return 0.8
    # Only strong edge pixels are used: smooth ramps and flat areas
    # are almost unchanged by blur and would bias the ratio to 1.
    mask = g0 >= np.percentile(g0, 90)
    g1 = grad_map(gaussian_blur(g[:, :, None], 1.0)[:, :, 0])
    r = float(g1[mask].mean() / max(g0[mask].mean(), 1e-12))
    r = float(np.clip(r, 0.30, 0.97))
    return float(np.clip(r / np.sqrt(1.0 - r * r), 0.8, 3.2))


def gaussian_psf(sigma: float) -> np.ndarray:
    k = gaussian_kernel1d(sigma)
    return np.outer(k, k)


def motion_psf(length: int = 9, angle_deg: float = 0.0) -> np.ndarray:
    """Line PSF for camera shake: length in pixels, angle in degrees."""
    length = max(1, int(length))
    size = length if length % 2 == 1 else length + 1
    psf = np.zeros((size, size), dtype=np.float64)
    c = size // 2
    theta = np.deg2rad(angle_deg)
    for t in np.linspace(-(length - 1) / 2.0, (length - 1) / 2.0, length * 4):
        x = c + t * np.cos(theta)
        y = c + t * np.sin(theta)
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        for yy, wy in ((y0, 1 - fy), (y0 + 1, fy)):
            for xx, wx in ((x0, 1 - fx), (x0 + 1, fx)):
                if 0 <= yy < size and 0 <= xx < size:
                    psf[yy, xx] += wy * wx
    s = psf.sum()
    return psf / s if s > 0 else psf


def psf_fft(psf: np.ndarray, shape) -> np.ndarray:
    """FFT of a PSF centred at the origin, for circular convolution."""
    canvas = np.zeros(shape, dtype=np.float64)
    kh, kw = psf.shape
    canvas[:kh, :kw] = psf
    canvas = np.roll(canvas, (-(kh // 2), -(kw // 2)), axis=(0, 1))
    return np.fft.fft2(canvas)


# ------------------------------------------------------- stage 4 deconv

def wiener_psf(gray2d: np.ndarray, psf: np.ndarray,
               k_noise: float = None) -> np.ndarray:
    """Wiener deconvolution of one channel with an explicit PSF (2d).

    The image is reflection padded before the FFT and cropped after,
    which is the edge handling: no circular wrap ringing at borders.
    k_noise None means automatic from the estimated noise sigma.
    """
    img = gray2d.astype(np.float64)
    pad = max(psf.shape) * 2
    padded = np.pad(img, pad, mode="reflect")
    if k_noise is None:
        noise_var = estimate_noise_sigma(img) ** 2
        signal_var = max(float(img.var()), 1.0)
        k_noise = float(np.clip(noise_var / signal_var, 1e-4, 0.05))
    H = psf_fft(psf, padded.shape)
    filt = np.conj(H) / ((np.abs(H) ** 2) + k_noise)
    # Gain cap: where the PSF transfer is near zero the Wiener gain
    # would otherwise amplify quantisation and ringing without bound.
    gain = np.abs(filt)
    filt = filt * np.minimum(1.0, 10.0 / np.maximum(gain, 1e-12))
    out = np.real(np.fft.ifft2(np.fft.fft2(padded) * filt))
    return out[pad:-pad, pad:-pad]


def richardson_lucy(gray2d: np.ndarray, psf: np.ndarray,
                    iterations: int = 20, damping: float = 0.7) -> np.ndarray:
    """Richardson-Lucy deconvolution of one channel (2d), FFT based.

    The multiplicative update is damped and clamped each iteration:
    the correction factor is limited to [0.4, 2.5] and blended by the
    damping factor, which suppresses the halo and ringing blow up
    that plain RL develops after many iterations. Reflection padding
    handles the borders, same as wiener_psf.
    """
    img = np.clip(gray2d.astype(np.float64), 0, 255)
    pad = max(psf.shape) * 2
    padded = np.pad(img, pad, mode="reflect")
    H = psf_fft(psf, padded.shape)
    H_adj = np.conj(H)
    est = np.clip(padded, 1.0, 255.0)
    for _ in range(max(1, int(iterations))):
        blurred = np.real(np.fft.ifft2(np.fft.fft2(est) * H))
        ratio = padded / np.maximum(blurred, 1e-3)
        correction = np.real(np.fft.ifft2(np.fft.fft2(ratio) * H_adj))
        correction = np.clip(correction, 0.4, 2.5)
        est = est * (1.0 + damping * (correction - 1.0))
        est = np.clip(est, 0.0, 255.0)
    return est[pad:-pad, pad:-pad]


# ------------------------------------------------- stage 5, 6 contrast

def multiscale_detail(gray2d: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Multi scale detail boost on one channel (2d).

    Detail layers at sigma 0.8, 2.0 and 4.0. Fine detail gets the
    largest gain, coarse detail the smallest, and every layer is
    clamped so a strong edge cannot produce a wide halo.
    """
    img = gray2d.astype(np.float64)[:, :, None]
    b1 = gaussian_blur(img, 0.8)[:, :, 0]
    b2 = gaussian_blur(img, 2.0)[:, :, 0]
    b3 = gaussian_blur(img, 4.0)[:, :, 0]
    y = gray2d.astype(np.float64)
    d1 = np.clip(y - b1, -40, 40)
    d2 = np.clip(b1 - b2, -60, 60)
    d3 = np.clip(b2 - b3, -80, 80)
    out = y + strength * (1.2 * d1 + 0.7 * d2 + 0.4 * d3)
    return np.clip(out, 0, 255)


def clahe(gray2d: np.ndarray, clip_limit: float = 2.0,
          tiles: int = 8) -> np.ndarray:
    """Contrast limited adaptive histogram equalisation (2d).

    Histograms are clipped at clip_limit times the mean bin count,
    equalised per tile, and blended bilinearly between tiles so no
    tile seams appear.
    """
    img = np.clip(gray2d, 0, 255).astype(np.uint8)
    h, w = img.shape
    th, tw = max(1, h // tiles), max(1, w // tiles)
    gy_n, gx_n = int(np.ceil(h / th)), int(np.ceil(w / tw))
    maps = np.zeros((gy_n, gx_n, 256), dtype=np.float64)
    for gy in range(gy_n):
        for gx in range(gx_n):
            tile = img[gy * th:(gy + 1) * th, gx * tw:(gx + 1) * tw]
            hist = np.bincount(tile.ravel(), minlength=256).astype(np.float64)
            limit = clip_limit * max(hist.mean(), 1.0)
            excess = np.clip(hist - limit, 0, None).sum()
            hist = np.minimum(hist, limit) + excess / 256.0
            cdf = np.cumsum(hist)
            maps[gy, gx] = cdf / max(cdf[-1], 1.0) * 255.0
    ys = (np.arange(h) + 0.5) / th - 0.5
    xs = (np.arange(w) + 0.5) / tw - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, gy_n - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, gx_n - 1)
    y1 = np.clip(y0 + 1, 0, gy_n - 1)
    x1 = np.clip(x0 + 1, 0, gx_n - 1)
    wy = np.clip(ys - np.floor(ys), 0, 1)[:, None]
    wx = np.clip(xs - np.floor(xs), 0, 1)[None, :]
    v = img.astype(int)
    m00 = maps[y0[:, None], x0[None, :], v]
    m01 = maps[y0[:, None], x1[None, :], v]
    m10 = maps[y1[:, None], x0[None, :], v]
    m11 = maps[y1[:, None], x1[None, :], v]
    out = ((1 - wy) * (1 - wx) * m00 + (1 - wy) * wx * m01
           + wy * (1 - wx) * m10 + wy * wx * m11)
    return out


# ------------------------------------------------------------- pipeline

def deblur(img: np.ndarray, strength: float = 1.0, sigma: float = 1.5,
           method: str = "both", do_auto_contrast: bool = False,
           psf: str = "given", denoise: bool = False,
           iterations: int = 20, do_clahe: bool = False,
           motion_length: int = 9, motion_angle: float = 0.0) -> np.ndarray:
    """Main entry point, v2 pipeline.

    method: unsharp (multi scale detail only), wiener, lucy
    (Richardson-Lucy), both (Wiener and Lucy averaged, then multi
    scale detail on luminance).
    psf: given (use sigma / motion params), gaussian (same as given
    with a Gaussian kernel), motion (line kernel), auto (blind sigma
    estimate, Gaussian kernel).
    strength 0 returns the input unchanged.
    """
    if strength < 0:
        raise ValueError("strength must be >= 0")
    if method == "ai":
        raise ValueError("method ai is handled by unblur.ai_lane, not the classical engine")
    result = img.astype(np.float64)
    if strength == 0:
        return result

    # Deconvolution runs per channel with one shared PSF and one
    # shared filter per channel pair: using the identical filter on
    # every channel is what keeps the deconv stage colour neutral.
    # The detail and contrast stages below run on luminance only.
    if psf == "motion":
        kernel = motion_psf(motion_length, motion_angle)
    elif psf == "auto":
        kernel = gaussian_psf(estimate_blur_sigma(result.mean(axis=2)))
    else:
        kernel = gaussian_psf(sigma)

    def auto_k(channel):
        noise_var = estimate_noise_sigma(channel) ** 2
        raw = float(np.clip(noise_var / max(float(channel.var()), 1.0),
                            0.015, 0.06))
        return max(0.008, raw / (1.0 + 0.3 * strength))

    out = np.empty_like(result)
    for c in range(result.shape[2]):
        ch = result[:, :, c]
        if denoise:
            ch = bilateral_denoise(
                ch, sigma_range=max(15.0, 8.0 * estimate_noise_sigma(ch)))
        if method == "wiener":
            ch = wiener_psf(ch, kernel, k_noise=auto_k(ch))
        elif method == "lucy":
            ch = richardson_lucy(ch, kernel, iterations=iterations)
        elif method == "both":
            # Wiener and Lucy run from the same denoised input and
            # are averaged: Wiener alone rings where the PSF transfer
            # is small, Lucy alone overshoots with many iterations,
            # and the average scores better than either sequential
            # combination on the synthetic benchmark (see BENCHMARK).
            ch = (0.35 * wiener_psf(ch, kernel, k_noise=auto_k(ch))
                  + 0.65 * richardson_lucy(ch, kernel,
                                           iterations=max(5, iterations // 2)))
        out[:, :, c] = ch
    result = np.clip(out, 0, 255)

    # Multi scale detail on luminance only, applied as a per pixel
    # gain ratio so each colour channel keeps its share of the pixel
    # (colour ratios preserved, no colour halos).
    ycc = rgb_to_ycbcr(result)
    y = ycc[:, :, 0]
    y_new = multiscale_detail(y, strength=0.08 * strength)
    gain = np.clip(y_new / np.maximum(y, 1.0), 0.7, 1.4)
    result = np.clip(result * gain[:, :, None], 0, 255)

    if do_clahe:
        ycc = rgb_to_ycbcr(result)
        ycc[:, :, 0] = clahe(ycc[:, :, 0])
        result = ycbcr_to_rgb(ycc)

    if do_auto_contrast:
        result = auto_contrast(result)
    return result


# ---------------------------------------------------------------- metrics

def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM over channels, Gaussian window, standard constants."""
    x = a.astype(np.float64)
    y = b.astype(np.float64)
    if x.ndim == 2:
        x, y = x[:, :, None], y[:, :, None]
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    vals = []
    for c in range(x.ndim if False else x.shape[2]):
        xc, yc = x[:, :, c:c + 1], y[:, :, c:c + 1]
        mux = gaussian_blur(xc, 1.5)[:, :, 0]
        muy = gaussian_blur(yc, 1.5)[:, :, 0]
        sigx = gaussian_blur(xc ** 2, 1.5)[:, :, 0] - mux ** 2
        sigy = gaussian_blur(yc ** 2, 1.5)[:, :, 0] - muy ** 2
        sigxy = gaussian_blur(xc * yc, 1.5)[:, :, 0] - mux * muy
        num = (2 * mux * muy + c1) * (2 * sigxy + c2)
        den = (mux ** 2 + muy ** 2 + c1) * (sigx + sigy + c2)
        vals.append(float(np.mean(num / np.maximum(den, 1e-12))))
    return float(np.mean(vals))
