from __future__ import annotations

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(ref: np.ndarray, est: np.ndarray, mask: np.ndarray | None = None) -> float:
    ref, est = np.clip(ref, 0, 1), np.clip(est, 0, 1)
    if mask is None:
        return float(peak_signal_noise_ratio(ref, est, data_range=1.0))
    m = mask.astype(bool)
    mse = float(np.mean((ref[m] - est[m]) ** 2))
    return float(10 * np.log10(1.0 / max(mse, 1e-12)))


def ssim(ref: np.ndarray, est: np.ndarray) -> float:
    return float(structural_similarity(np.clip(ref, 0, 1), np.clip(est, 0, 1),
                                       channel_axis=2, data_range=1.0))
