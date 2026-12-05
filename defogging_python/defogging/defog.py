"""DCP + 50/50 local atmospheric light defogging (Python version of Josh's MATLAB code).

Easiest use:
    1. Put foggy images in the  input/  folder next to this file
    2. Run:  python defog.py
    3. Defogged images appear in  output/  (same file names, same size)

Optional:
    python defog.py --input my_folder --output my_results
    python defog.py --blend 1.0      (100% local A, no blend)
    python defog.py --method dcp     (plain DCP, no local A)
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# settings (same as the MATLAB code)
OMEGA = 0.9
T0 = 0.1
PATCH = 15      # dark channel patch
GUIDE = 41      # guided filter window
WIN = 121       # local A window
EPS = 1e-3
# window sizes were tuned on images with a long side of about 553 px,
# so they get scaled up/down to match the input size
REF_LONG_SIDE = 553


def odd(x):
    # round to the nearest odd number (window sizes should be odd)
    return int(2 * (round(x) // 2) + 1)


def erode(img, size):
    # min filter over a size x size square
    return cv2.erode(img, cv2.getStructuringElement(cv2.MORPH_RECT, (size, size)))


def dilate(img, size):
    # max filter over a size x size square
    return cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_RECT, (size, size)))


def guided_filter(guide, src, size, eps):
    # edge-preserving smoothing of src, guided by guide (same as imguidedfilter)
    box = lambda x: cv2.boxFilter(x, -1, (size, size))
    mean_i, mean_p = box(guide), box(src)
    cov = box(guide * src) - mean_i * mean_p
    var = box(guide * guide) - mean_i * mean_i
    a = cov / (var + eps)
    b = mean_p - a * mean_i
    return box(a) * guide + box(b)


def global_A(img, patch):
    # brightest pixel among the top 0.1% of the dark channel
    dark = erode(img.min(axis=2), patch)
    n = max(1, round(0.001 * dark.size))
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    candidates = img.reshape(-1, 3)[idx]
    return candidates[candidates.sum(axis=1).argmax()].reshape(1, 1, 3)


def local_A(img, win, Aglob, blend):
    # brightest nearby value in each color channel
    A = dilate(img, win)
    # smooth it so there are no blocky edges
    A = cv2.GaussianBlur(A, (0, 0), win / 4)
    # don't let A get too dark in unlit areas
    A = np.maximum(A, 0.5 * Aglob)
    # mix local and global A to remove halos
    return blend * A + (1 - blend) * Aglob


def defog(img, method="localA", blend=0.5):
    """img: float32 RGB in [0, 1]. Returns the defogged image, same size."""
    f = max(img.shape[:2]) / REF_LONG_SIDE
    patch, guide, win = odd(PATCH * f), odd(GUIDE * f), odd(WIN * f)

    Aglob = global_A(img, patch)
    A = Aglob if method == "dcp" else local_A(img, win, Aglob, blend)

    # transmission map
    t = 1 - OMEGA * erode((img / A).min(axis=2), patch)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    t = guided_filter(gray, t.astype(np.float32), guide, EPS)

    # recover the fog-free image
    J = (img - A) / np.maximum(t, T0)[..., None] + A
    return np.clip(J, 0, 1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=HERE / "input")
    parser.add_argument("--output", type=Path, default=HERE / "output")
    parser.add_argument("--method", choices=["localA", "dcp"], default="localA")
    parser.add_argument("--blend", type=float, default=0.5, help="share of local A (0.5 = 50/50, 1.0 = 100%%)")
    args = parser.parse_args()

    args.input.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in args.input.iterdir() if p.suffix.lower() in EXTS)
    if not files:
        print(f"No images found. Put foggy images in: {args.input}")
        return

    for p in files:
        bgr = cv2.imread(str(p))
        if bgr is None:
            print(f"skip (can't read): {p.name}")
            continue
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        out = defog(img, args.method, args.blend)
        out = cv2.cvtColor((out * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)
        # same name, saved as PNG so there is no quality loss
        dst = args.output / (p.stem + ".png")
        cv2.imwrite(str(dst), out)
        print(f"done: {p.name} -> {dst.name}")


if __name__ == "__main__":
    main()
