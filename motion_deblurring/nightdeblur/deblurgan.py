"""DeblurGAN-v2 inference wrapper (CPU or GPU).

Wraps the generator from https://github.com/VITA-Group/DeblurGANv2 (vendored in
third_party/DeblurGANv2). Differences from the repo's predict.py:
  * runs on CPU when CUDA is absent (map_location, no hard-coded .cuda()),
  * does not download ImageNet backbone weights (they are overwritten by the
    checkpoint anyway),
  * takes/returns float sRGB in [0,1] like the rest of this package,
  * strips the 'module.' prefix so the checkpoint loads without DataParallel.

Weights (Google Drive links in the DeblurGAN-v2 README):
  fpn_inception.h5  - InceptionResNet-v2 backbone, GoPro, 29.55 dB / 0.934
  fpn_mobilenet.h5  - MobileNet-v2 backbone,       GoPro, 28.17 dB / 0.925
RealBlur-trained weights from the RealBlur authors load the same way.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1] / "third_party" / "DeblurGANv2"


def _import_repo():
    if str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
    import pretrainedmodels  # noqa: F401  (needed by fpn_inception)
    import models.fpn_inception as fpn_inc
    from models.fpn_mobilenet import FPNMobileNet
    from models.networks import get_norm_layer

    # Avoid downloading ImageNet weights: the checkpoint supplies all parameters.
    orig = fpn_inc.inceptionresnetv2
    fpn_inc.inceptionresnetv2 = lambda num_classes=1000, pretrained=None: orig(num_classes=num_classes, pretrained=None)
    return fpn_inc.FPNInception, FPNMobileNet, get_norm_layer


class DeblurGANv2:
    def __init__(self, weights_path: str | None, backbone: str = "fpn_inception",
                 device: str | None = None):
        import torch

        FPNInception, FPNMobileNet, get_norm_layer = _import_repo()
        norm = get_norm_layer("instance")
        if backbone == "fpn_inception":
            net = FPNInception(norm_layer=norm)
        elif backbone == "fpn_mobilenet":
            net = FPNMobileNet(norm_layer=norm, pretrained=False)
        else:
            raise ValueError(backbone)

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if weights_path is not None:
            ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
            sd = ckpt.get("model", ckpt)
            sd = {k.removeprefix("module."): v for k, v in sd.items()}
            net.load_state_dict(sd)
        self.net = net.to(self.device)
        # The authors run inference in train mode so instance-norm uses per-image
        # statistics (see predict.py). Gradients are still disabled below.
        self.net.train(True)
        self._torch = torch

    def __call__(self, img: np.ndarray) -> np.ndarray:
        """img: HxWx3 float sRGB [0,1] -> deblurred HxWx3 float sRGB [0,1]."""
        torch = self._torch
        h, w, _ = img.shape
        x = img.astype(np.float32) * 2 - 1  # repo normalizes to [-1, 1]
        H, W = (h + 31) // 32 * 32, (w + 31) // 32 * 32
        x = np.pad(x, ((0, H - h), (0, W - w), (0, 0)), mode="reflect")
        t = torch.from_numpy(x.transpose(2, 0, 1)[None]).to(self.device)
        with torch.no_grad():
            y = self.net(t)
        y = y[0].cpu().numpy().transpose(1, 2, 0)[:h, :w]
        return np.clip((y + 1) / 2, 0, 1)

    def timed(self, img: np.ndarray):
        t0 = time.perf_counter()
        out = self(img)
        return out, 1e3 * (time.perf_counter() - t0)
