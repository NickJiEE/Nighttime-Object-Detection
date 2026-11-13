"""RGB uint8 NLM boundary and float32 illumination-guided blending."""
import cv2
import numpy as np

def denoise(image, strength=3.0):
    rgb8 = np.rint(np.clip(image, 0, 1)*255).astype(np.uint8)
    bgr = cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR)
    out = cv2.fastNlMeansDenoisingColored(bgr, None, strength, strength, 7, 21)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB).astype(np.float32)/255

def adaptive_blend(image, candidate, tau=0.3, blending=1.0):
    if not 0 < tau <= 1 or not 0 <= blending <= 1:
        raise ValueError('tau must be in (0,1]; blending must be in [0,1]')
    luminance = image @ np.array([0.299,0.587,0.114], dtype=np.float32)
    weight = blending*np.clip((tau-luminance)/tau,0,1)
    return ((1-weight[...,None])*image + weight[...,None]*candidate).astype(np.float32), weight
