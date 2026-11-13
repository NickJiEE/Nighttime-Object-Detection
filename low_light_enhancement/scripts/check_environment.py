"""Environment smoke check; synthetic inputs are not experimental results."""
from pathlib import Path
import importlib.util
import importlib.metadata
import json
import platform
import sys
import hashlib
import numpy as np
import cv2
import scipy
import skimage
import matplotlib
import pandas
import yaml
import torch
import torchvision
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

ROOT = Path(__file__).resolve().parents[1]
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

assert sys.prefix != sys.base_prefix, 'Run with the project virtual environment'
rng = np.random.default_rng(253)
im = rng.integers(0, 60, (32, 48, 3), dtype=np.uint8)
assert np.array_equal(cv2.cvtColor(cv2.cvtColor(im, cv2.COLOR_RGB2BGR), cv2.COLOR_BGR2RGB), im)
assert structural_similarity(im, im, channel_axis=-1, data_range=255) == 1
assert np.isclose(peak_signal_noise_ratio(np.zeros((8, 8)), np.full((8, 8), 0.1), data_range=1), 20)
cv2.fastNlMeansDenoisingColored(im, None, 3, 3, 7, 21)

zero_dir = ROOT / 'third_party/Zero-DCE/Zero-DCE_code'
checkpoint = zero_dir / 'snapshots/Epoch99.pth'
module = load_module('zero_dce_official', zero_dir / 'model.py')
net = module.enhance_net_nopool()
net.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
net.eval()
x = torch.from_numpy(im.astype(np.float32) / 255).permute(2, 0, 1).unsqueeze(0)
with torch.inference_mode():
    cpu = net(x)[1]
    assert cpu.shape == x.shape and torch.isfinite(cpu).all()
    assert cpu.min() >= 0 and cpu.max() <= 1
    if torch.cuda.is_available():
        gpu = net.to('cuda')(x.to('cuda'))[1].cpu()
        torch.cuda.synchronize()
        torch.testing.assert_close(cpu, gpu, atol=1e-5, rtol=1e-4)

lime_dir = ROOT / 'third_party/LIME-python'
sys.path.insert(0, str(lime_dir))
lime = load_module('lime_independent', lime_dir / 'exposure_enhancement.py')
y = lime.enhance_image_exposure(im, gamma=0.6, lambda_=0.15, dual=False)
assert y.shape == im.shape and y.dtype == np.uint8
report = {
    'purpose': 'Environment verification on synthetic input; no dataset evaluation',
    'python': platform.python_version(), 'platform': platform.platform(),
    'virtual_environment': sys.prefix,
    'packages': {p: importlib.metadata.version(p) for p in ['torch','torchvision','numpy','opencv-python','scipy','scikit-image','matplotlib','pandas','PyYAML','Pillow','pytest','gdown']},
    'cuda_available': torch.cuda.is_available(), 'torch_cuda': torch.version.cuda,
    'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    'checkpoint_sha256': hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    'checks': ['imports', 'RGB round trip', 'PSNR known value', 'SSIM identity', 'OpenCV NLM', 'pretrained Zero-DCE CPU forward', 'LIME refinement forward'],
}
if torch.cuda.is_available():
    report['checks'].append('pretrained Zero-DCE GPU forward and CPU agreement')
output = ROOT / 'results/environment'
output.mkdir(parents=True, exist_ok=True)
(output / 'environment.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
