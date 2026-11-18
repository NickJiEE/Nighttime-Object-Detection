"""Synthetic nighttime motion-blur degradation with exact ground truth.

Blur is physically linear in *scene radiance*, not in sRGB pixel values, and
point lights are far brighter than the sensor's clipping level. So we:

  1. linearize the sharp sRGB reference,
  2. darken it (night exposure) and add HDR point lights (values >> 1),
  3. convolve with a known motion kernel in linear radiance,
  4. add Poisson-Gaussian sensor noise,
  5. clip at 1.0 (sensor saturation) -> this is what makes streaks violate y = k*x,
  6. re-encode to sRGB.

The ground truth is the sharp scene through the same exposure + clipping, i.e.
what an ideal camera with no motion would record.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kernels import conv, linear_motion_kernel


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


@dataclass
class NightBlurConfig:
    exposure: float = 0.35          # global darkening of the linear scene
    n_lights: int = 6               # number of HDR point lights (0 = no saturation)
    light_peak: tuple = (6.0, 25.0)  # peak radiance range, relative to clip level 1.0
    light_sigma: tuple = (1.5, 4.0)  # light blob radius (px)
    blur_length: float = 15.0
    blur_angle: float = 20.0
    read_noise: float = 0.004       # Gaussian std (linear units)
    shot_gain: float = 0.002        # Poisson: var = gain * signal
    seed: int = 0
    light_rgb: tuple = field(default=((1.0, 0.85, 0.6), (1.0, 1.0, 1.0), (1.0, 0.4, 0.3)))


@dataclass
class NightBlurSample:
    blurred: np.ndarray      # sRGB float [0,1], what the camera recorded
    sharp: np.ndarray        # sRGB float [0,1], ground truth (same exposure, no blur)
    kernel: np.ndarray       # true blur kernel
    light_mask: np.ndarray   # bool HxW, where the sharp scene is saturated
    cfg: NightBlurConfig


def _add_lights(lin: np.ndarray, cfg: NightBlurConfig, rng: np.random.Generator) -> np.ndarray:
    h, w = lin.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    out = lin.copy()
    for _ in range(cfg.n_lights):
        cy, cx = rng.uniform(0.1, 0.9) * h, rng.uniform(0.1, 0.9) * w
        s = rng.uniform(*cfg.light_sigma)
        peak = rng.uniform(*cfg.light_peak)
        col = np.array(cfg.light_rgb[rng.integers(len(cfg.light_rgb))], np.float32)
        blob = peak * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))
        out += blob[..., None] * col
    return out


def synth_night_blur(sharp_srgb: np.ndarray, cfg: NightBlurConfig = NightBlurConfig()) -> NightBlurSample:
    rng = np.random.default_rng(cfg.seed)
    scene = srgb_to_linear(sharp_srgb.astype(np.float32)) * cfg.exposure
    if cfg.n_lights:
        scene = _add_lights(scene, cfg, rng)

    k = linear_motion_kernel(cfg.blur_length, cfg.blur_angle)
    blurred = conv(scene, k)
    noisy = blurred + rng.normal(0, 1, blurred.shape).astype(np.float32) * np.sqrt(
        cfg.read_noise ** 2 + cfg.shot_gain * np.clip(blurred, 0, None))

    gt_lin = np.clip(scene, 0, 1)
    return NightBlurSample(
        blurred=linear_to_srgb(noisy),
        sharp=linear_to_srgb(gt_lin),
        kernel=k,
        light_mask=(scene.max(axis=2) >= 1.0),
        cfg=cfg,
    )
