"""Richardson-Lucy deconvolution: plain, hard-masked, and soft locally adaptive mask.

All functions take/return sRGB float images in [0,1] and deconvolve in linear
radiance (where the blur model actually holds), unless linearize=False.

Proposal Sec. 4.2, soft mask:
    Y(x)   normalized luminance of the observation y
    tau(x) high local percentile of Y, clamped to [tau_lo, tau_hi] = [0.85, 0.98]
    s(x)   = clip((Y - tau) / (1 - tau), 0, 1)                     saturation score
    s_d    = smooth(dilate(s))                                       ringing spreads outward
    M      = 1 - s_d
    r(t)   = M * y / (k * x(t) + eps)
    x(t+1) = x(t) * (k~ * r(t) + eps) / (k~ * M + eps)

Implementation note: the proposal writes the update as (k~ r) / (k~ M + eps).
Where M == 0 over a whole kernel footprint both terms vanish and that form would
drive x to 0; adding eps to the numerator makes the multiplicative update 1
there (x keeps its previous value), which is the standard fix used for
saturation-aware RL (Whyte et al., IJCV 2014). Elsewhere the two are identical
to within eps.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from .degrade import linear_to_srgb, srgb_to_linear
from .kernels import conv, corr

EPS = 1e-6


def luminance(img: np.ndarray) -> np.ndarray:
    return (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]).astype(np.float32)


def _local_percentile(Y: np.ndarray, q: float, tile: int) -> np.ndarray:
    """Percentile of Y over non-overlapping tiles, bilinearly upsampled to full size."""
    h, w = Y.shape
    gh, gw = max(1, int(np.ceil(h / tile))), max(1, int(np.ceil(w / tile)))
    pad = np.pad(Y, ((0, gh * tile - h), (0, gw * tile - w)), mode="edge")
    blocks = pad.reshape(gh, tile, gw, tile).transpose(0, 2, 1, 3).reshape(gh, gw, -1)
    grid = np.percentile(blocks, q, axis=2).astype(np.float32)
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_LINEAR)


def _spread(s: np.ndarray, k: np.ndarray, extra: int, smooth_sigma: float,
            kernel_sized: bool = True) -> np.ndarray:
    ks = (max(k.shape) if kernel_sized else 1) + 2 * extra
    ks |= 1
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    s = cv2.dilate(s.astype(np.float32), se)
    if smooth_sigma > 0:
        s = cv2.GaussianBlur(s, (0, 0), smooth_sigma)
    return np.clip(s, 0, 1)


def hard_mask(y_srgb: np.ndarray, k: np.ndarray, thresh: float = 0.98, extra: int = 2,
              kernel_sized: bool = True) -> np.ndarray:
    """Binary mask: drop pixels at/near clipping (kernel-sized neighborhood, or `extra` px)."""
    sat = (y_srgb.max(axis=2) >= thresh).astype(np.float32)
    return 1.0 - _spread(sat, k, extra, smooth_sigma=0, kernel_sized=kernel_sized)


def soft_mask(y_srgb: np.ndarray, k: np.ndarray, q: float = 99.0, tau_lo: float = 0.85,
              tau_hi: float = 0.98, tile: int = 64, extra: int = 2,
              smooth_sigma: float = 2.0, kernel_sized: bool = True) -> np.ndarray:
    """Soft, locally adaptive saturation mask M = 1 - s_d (proposal Sec. 4.2).

    kernel_sized=True dilates s by the kernel support (+extra) as in the proposal;
    False dilates by `extra` px only (ablation).
    """
    Y = luminance(y_srgb)
    tau = np.clip(_local_percentile(Y, q, tile), tau_lo, tau_hi)
    s = np.clip((Y - tau) / (1.0 - tau), 0, 1)
    return 1.0 - _spread(s, k, extra, smooth_sigma, kernel_sized)


def richardson_lucy(y: np.ndarray, k: np.ndarray, iters: int = 30,
                    mask: np.ndarray | None = None, linearize: bool = True,
                    return_history: bool = False, history_every: int = 1):
    """(Masked) Richardson-Lucy. y: HxWx3 sRGB float [0,1]; mask: HxW in [0,1] or None."""
    yl = srgb_to_linear(y) if linearize else y.astype(np.float32)
    yl = np.clip(yl, 0, None)
    x = yl.copy()
    hist = []
    if mask is None:
        for t in range(iters):
            r = yl / (conv(x, k) + EPS)
            x = x * corr(r, k)
            if return_history and (t + 1) % history_every == 0:
                hist.append((t + 1, x.copy()))
    else:
        M = mask.astype(np.float32)[..., None]
        norm = corr(np.repeat(M, 3, axis=2), k)
        My = M * yl
        for t in range(iters):
            r = My / (conv(x, k) + EPS)
            x = x * (corr(r, k) + EPS) / (norm + EPS)
            if return_history and (t + 1) % history_every == 0:
                hist.append((t + 1, x.copy()))
    to_out = (lambda a: linear_to_srgb(a)) if linearize else (lambda a: np.clip(a, 0, 1))
    if return_history:
        return to_out(x), [(t, to_out(h)) for t, h in hist]
    return to_out(x)


@dataclass
class Timed:
    out: np.ndarray
    ms: float


def timed(fn, *a, **kw) -> Timed:
    t0 = time.perf_counter()
    out = fn(*a, **kw)
    return Timed(out, 1e3 * (time.perf_counter() - t0))
