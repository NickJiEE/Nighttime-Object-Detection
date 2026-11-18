"""Preliminary motion-deblur experiment on synthetic nighttime blur with exact ground truth.

Methods (proposal Sec. 4.2): blurred input, RL, hard-mask RL, soft-mask RL, and
DeblurGAN-v2 if --gan-weights is given. RL variants are run with the true kernel
(upper bound) and with a perturbed kernel (+20% length, +5 deg) that stands in
for blind-estimation error until Pan et al. kernel estimation is wired in.

Metrics: PSNR/SSIM on the whole image, PSNR in the band around lights (where
ringing lives), PSNR away from lights, and runtime.

    python scripts/run_synthetic.py --out results
    python scripts/run_synthetic.py --out results --gan-weights fpn_inception.h5
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import skimage.data as skd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nightdeblur import (NightBlurConfig, hard_mask, perturb_kernel, psnr,  # noqa: E402
                         richardson_lucy, soft_mask, ssim, synth_night_blur)

SCENES = {
    "astronaut": lambda: skd.astronaut(),
    "coffee": lambda: skd.coffee(),
    "chelsea": lambda: skd.chelsea(),
    "rocket": lambda: skd.rocket(),
}
BLURS = [(11, 0.0), (17, 30.0), (25, 60.0)]

# "wide" = mask dilated by the kernel support (as written in the proposal);
# "narrow" = dilated by 2 px only (revision after the spread ablation).
METHODS = [
    ("RL", None),
    ("Hard-mask RL (wide)", lambda y, k: hard_mask(y, k, kernel_sized=True)),
    ("Soft-mask RL (wide)", lambda y, k: soft_mask(y, k, kernel_sized=True)),
    ("Hard-mask RL (narrow)", lambda y, k: hard_mask(y, k, kernel_sized=False)),
    ("Soft-mask RL (narrow)", lambda y, k: soft_mask(y, k, kernel_sized=False)),
]


def region_masks(light_mask: np.ndarray, k: np.ndarray):
    """core: saturated light pixels (+2 px); band: where streak/ringing reaches; far: rest."""
    se = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    core = cv2.dilate(light_mask.astype(np.uint8), se(2)).astype(bool)
    reach = max(k.shape) + 8
    band = cv2.dilate(core.astype(np.uint8), se(reach)).astype(bool) & ~core
    far = ~(core | band)
    return core, band, far


def to_u8(x):
    return cv2.cvtColor((np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--exposure", type=float, default=0.2)
    ap.add_argument("--gan-weights", default=None)
    ap.add_argument("--gan-backbone", default="fpn_inception")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)

    gan = None
    if args.gan_weights:
        from nightdeblur.deblurgan import DeblurGANv2
        gan = DeblurGANv2(args.gan_weights, args.gan_backbone)

    rows, curves = [], []
    for si, (scene, load) in enumerate(SCENES.items()):
        img = load().astype(np.float32) / 255.0
        for bi, (L, ang) in enumerate(BLURS):
            cfg = NightBlurConfig(exposure=args.exposure, blur_length=L, blur_angle=ang,
                                  n_lights=8, seed=100 * si + bi)
            s = synth_night_blur(img, cfg)
            core, band, far = region_masks(s.light_mask, s.kernel)
            kernels = {"true": s.kernel, "perturbed": perturb_kernel(L, ang)}

            def score(method, kcond, est, ms):
                rows.append(dict(scene=scene, blur_len=L, angle=ang, kernel=kcond, method=method,
                                 psnr=psnr(s.sharp, est), ssim=ssim(s.sharp, est),
                                 psnr_band=psnr(s.sharp, est, band), psnr_far=psnr(s.sharp, est, far),
                                 psnr_core=psnr(s.sharp, est, core), ms=ms))

            score("Blurred input", "-", s.blurred, 0.0)
            tag = f"{scene}_L{L}"
            cv2.imwrite(str(out / "images" / f"{tag}_blurred.png"), to_u8(s.blurred))
            cv2.imwrite(str(out / "images" / f"{tag}_sharp.png"), to_u8(s.sharp))

            for kcond, k in kernels.items():
                for method, mfn in METHODS:
                    t0 = time.perf_counter()
                    m = None if mfn is None else mfn(s.blurred, k)
                    est, hist = richardson_lucy(s.blurred, k, iters=60, mask=m,
                                                return_history=True, history_every=5)
                    # runtime for exactly args.iters iterations (+ mask), measured separately
                    t0 = time.perf_counter()
                    m2 = None if mfn is None else mfn(s.blurred, k)
                    est = richardson_lucy(s.blurred, k, iters=args.iters, mask=m2)
                    ms = 1e3 * (time.perf_counter() - t0)
                    score(method, kcond, est, ms)
                    for t, h in hist:
                        curves.append(dict(scene=scene, blur_len=L, kernel=kcond, method=method, iters=t,
                                           psnr=psnr(s.sharp, h), psnr_band=psnr(s.sharp, h, band)))
                    slug = method.lower().replace(" ", "_").replace("-", "").replace(",", "").replace("(", "").replace(")", "")
                    cv2.imwrite(str(out / "images" / f"{tag}_{kcond}_{slug}.png"), to_u8(est))

            if gan is not None:
                est, ms = gan.timed(s.blurred)
                score("DeblurGAN-v2", "-", est, ms)
                cv2.imwrite(str(out / "images" / f"{tag}_deblurgan.png"), to_u8(est))
            print(f"done {tag}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_image.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "iter_curves.csv", index=False)
    summary = (df.groupby(["kernel", "method"], sort=False)
                 [["psnr", "ssim", "psnr_band", "psnr_far", "psnr_core", "ms"]].mean().round(3))
    summary.to_csv(out / "summary.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
