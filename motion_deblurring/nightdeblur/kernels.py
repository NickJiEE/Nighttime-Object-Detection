"""Motion-blur kernels and convolution helpers.

Convention: the blur model is y = k * x + n (proposal Sec. 2.2), where * is 2-D
convolution. cv2.filter2D computes *correlation*, so convolving with k means
correlating with the flipped kernel k~ = k[::-1, ::-1].
"""
from __future__ import annotations

import cv2
import numpy as np


def linear_motion_kernel(length: float, angle_deg: float, size: int | None = None,
                         supersample: int = 8) -> np.ndarray:
    """Anti-aliased linear motion kernel of a given length (px) and angle (deg).

    Drawn at `supersample`x resolution then box-downsampled, so non-integer
    lengths and arbitrary angles give smooth, energy-preserving kernels.
    """
    if size is None:
        size = int(np.ceil(length)) | 1  # odd
        size = max(size, 3)
    S = size * supersample
    canvas = np.zeros((S, S), np.float32)
    c = (S - 1) / 2.0
    half = 0.5 * length * supersample
    th = np.deg2rad(angle_deg)
    dx, dy = half * np.cos(th), -half * np.sin(th)  # image y axis points down
    p0 = (int(round(c - dx)), int(round(c - dy)))
    p1 = (int(round(c + dx)), int(round(c + dy)))
    cv2.line(canvas, p0, p1, 1.0, thickness=max(1, supersample // 2), lineType=cv2.LINE_AA)
    k = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)
    k = np.clip(k, 0, None)
    return (k / k.sum()).astype(np.float32)


def flip(k: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(k[::-1, ::-1])


def conv(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    """2-D convolution of an HxW or HxWxC float image with kernel k (reflect border)."""
    return cv2.filter2D(img, -1, flip(k), borderType=cv2.BORDER_REFLECT)


def corr(img: np.ndarray, k: np.ndarray) -> np.ndarray:
    """2-D correlation (= convolution with the flipped kernel k~)."""
    return cv2.filter2D(img, -1, k, borderType=cv2.BORDER_REFLECT)


def perturb_kernel(length: float, angle_deg: float, dlen_frac: float = 0.2,
                   dangle_deg: float = 5.0, size: int | None = None) -> np.ndarray:
    """A deliberately wrong kernel, emulating blind-estimation error."""
    if size is None:
        size = (int(np.ceil(length * (1 + abs(dlen_frac)))) | 1)
    return linear_motion_kernel(length * (1 + dlen_frac), angle_deg + dangle_deg, size=size)
