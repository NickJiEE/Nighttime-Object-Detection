# nightdeblur — motion deblurring for nighttime detection (ECE 253, FA26)

Motion-blur module of *Reliable Nighttime Object Detection Through Joint Image Artifact Restoration*
(Ji, Neuman, Alramadhan). Implements proposal Sec. 4.2: Richardson–Lucy (RL), DeblurGAN-v2, and a
saturation-masked RL that keeps clipped lights from causing ringing.

## Layout

```
nightdeblur/
  kernels.py    linear motion kernels, conv/corr helpers, perturbed kernels (estimation error)
  degrade.py    synthetic night blur with exact ground truth (linear radiance, HDR lights, noise, clipping)
  rl.py         RL, hard-mask RL, soft locally adaptive mask RL (proposal Sec. 4.2 equations)
  metrics.py    PSNR (whole image or masked region), SSIM
  deblurgan.py  DeblurGAN-v2 inference wrapper (CPU or GPU, no ImageNet download)
scripts/
  run_synthetic.py  experiment -> results/summary.csv, per_image.csv, iter_curves.csv, images/
  make_figures.py   visual comparison, PSNR-vs-iterations, pipeline diagram, equation
third_party/DeblurGANv2   vendored from github.com/VITA-Group/DeblurGANv2 (see its LICENSE)
```

All functions take and return float sRGB images in [0, 1], so the module can sit anywhere in the
shared pipeline. RL works internally in linear radiance, where the blur model actually holds.

## Run

```bash
pip install -r requirements.txt
python scripts/run_synthetic.py --out results          # ~3 min on 2 CPU cores
python scripts/make_figures.py --results results

# with DeblurGAN-v2 (weights from the DeblurGAN-v2 README, Google Drive):
python scripts/run_synthetic.py --out results --gan-weights fpn_inception.h5
python scripts/run_synthetic.py --out results --gan-weights fpn_mobilenet.h5 --gan-backbone fpn_mobilenet
```

Use on any image:

```python
import cv2, numpy as np
from nightdeblur import richardson_lucy, soft_mask, linear_motion_kernel
y = cv2.cvtColor(cv2.imread("blurred.png"), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
k = linear_motion_kernel(length=17, angle_deg=30)            # or an estimated kernel
x = richardson_lucy(y, k, iters=10, mask=soft_mask(y, k, kernel_sized=False))
```

## Preliminary results (synthetic, true kernel, 10 iterations)

12 scenes = 4 images × 3 kernels (11/17/25 px). "Near-light" = band around clipped lights where
ringing lives. "Wrong k" = kernel +20 % longer, +5° rotated.

| Method | PSNR | Near-light PSNR | SSIM | PSNR, wrong k | ms |
|---|---|---|---|---|---|
| Blurred input | 24.00 | 19.07 | 0.433 | — | — |
| RL | 25.83 | 23.64 | 0.421 | 25.80 | 164 |
| Hard mask, wide | 24.03 | 19.00 | 0.413 | 23.88 | 192 |
| Soft mask, wide (as proposed) | 26.02 | 24.46 | 0.419 | 25.24 | 185 |
| Hard mask, narrow | 26.35 | 25.83 | 0.424 | 25.59 | 199 |
| Soft mask, narrow (revised) | 26.30 | 25.68 | 0.424 | 25.81 | 190 |

Findings:
- **Mask width matters more than mask shape.** Dilating the mask by the kernel size (as in the
  proposal) throws away valid data along the whole streak, so those pixels are never deblurred.
  Dilating by 2 px removes ringing and gains ~2 dB over RL near lights.
- **RL is noise-limited at night.** PSNR peaks around 10 iterations; past that, noise amplification
  wins (see `results/figures/psnr_vs_iterations.png`). SSIM barely changes for any RL variant.
- **Robustness:** with a wrong kernel, the narrow soft mask matches plain RL overall and keeps most
  of its near-light gain; the hard mask degrades more.

## Not done yet
- DeblurGAN-v2 numbers: the wrapper is tested with a forward pass, but the pretrained weights live on
  Google Drive and must be downloaded manually.
- Blind kernel estimation (Pan et al., dark channel prior). RL currently uses the true kernel
  (upper bound) or a deliberately perturbed one.
- Real data: GoPro, RealBlur, and the team's smartphone captures.

Implementation note: the masked update uses `(k̃*r + ε)/(k̃*M + ε)` rather than `(k̃*r)/(k̃*M + ε)`,
so pixels whose entire kernel footprint is masked keep their value instead of collapsing to 0.
