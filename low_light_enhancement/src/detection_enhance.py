"""Configurable Zero-DCE inference preserving native image geometry.
This experimental module leaves the original E5 implementation unchanged.
"""
from pathlib import Path
import importlib.util
import numpy as np
import torch
from denoise import denoise, adaptive_blend

class LowLightEnhancer:
    def __init__(self, device='cpu'):
        root = Path(__file__).resolve().parents[1]
        self.checkpoint = root/'third_party/Zero-DCE/Zero-DCE_code/snapshots/Epoch99.pth'
        spec = importlib.util.spec_from_file_location('zero_dce_inference', self.checkpoint.parents[1]/'model.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.device = device
        self.net = module.enhance_net_nopool().to(device).eval()
        self.net.load_state_dict(torch.load(self.checkpoint, map_location='cpu', weights_only=True))

    def enhance(self, image, *, strength=0.25, denoise_strength=0.0, tau=0.5, denoise_blending=1.0, steps=8):
        """Blend original RGB with Zero-DCE output; no default denoising.

        strength=0 is an exact identity. strength=1 with denoise_strength=5,
        tau=.5, denoise_blending=1 and steps=8 reproduces frozen E5.
        Four steps use the original network's intermediate output.
        Inputs and outputs are float32 RGB in [0,1]. No detector-dependent selection.
        """
        image = np.asarray(image, dtype=np.float32)
        if image.ndim != 3 or image.shape[2] != 3 or not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
            raise ValueError('Expected finite HxWx3 RGB image in [0,1]')
        if not 0 <= strength <= 1 or not np.isfinite(denoise_strength) or denoise_strength < 0 or steps not in (4,8):
            raise ValueError('Invalid enhancement strength, denoising strength or curve steps')
        if not 0 < tau <= 1 or not 0 <= denoise_blending <= 1:
            raise ValueError('Invalid adaptive denoising parameters')
        if strength == 0:
            return image.copy()
        prepared = image
        if denoise_strength > 0:
            prepared = adaptive_blend(image, denoise(image, denoise_strength), tau, denoise_blending)[0]
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(prepared)).permute(2,0,1).unsqueeze(0).to(self.device)
            y = self.net(x)[0 if steps == 4 else 1].squeeze(0).permute(1,2,0).cpu().numpy()
        return np.clip((1-strength)*image + strength*y, 0, 1).astype(np.float32)
