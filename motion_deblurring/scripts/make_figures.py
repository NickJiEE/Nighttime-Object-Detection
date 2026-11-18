"""Figures for the update slides / report from results/ produced by run_synthetic.py.

    python scripts/make_figures.py --results results
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_synthetic import BLURS, SCENES  # noqa: E402

from nightdeblur import NightBlurConfig, synth_night_blur  # noqa: E402

plt.rcParams["font.family"] = ["Roboto", "DejaVu Sans"]
plt.rcParams["mathtext.fontset"] = "cm"
INK = "#1f2d3d"


def best_crop(light_mask, size):
    box = cv2.boxFilter(light_mask.astype(np.float32), -1, (size, size), normalize=False,
                        borderType=cv2.BORDER_CONSTANT)
    h, w = light_mask.shape
    half = size // 2
    box[:half] = box[h - half:] = 0
    box[:, :half] = box[:, w - half:] = 0
    cy, cx = np.unravel_index(np.argmax(box), box.shape)
    return slice(cy - half, cy + half), slice(cx - half, cx + half)


def visual(results: Path, out: Path, cases, gain=1.8, crop=180):
    cols = [("blurred", "Blurred input"), ("true_rl", "RL"), ("true_softmask_rl_wide", "Soft-mask RL\n(wide, as proposed)"),
            ("true_softmask_rl_narrow", "Soft-mask RL\n(narrow, revised)"), ("sharp", "Ground truth")]
    fig, axes = plt.subplots(len(cases), len(cols), figsize=(2.1 * len(cols), 2.25 * len(cases)))
    names = list(SCENES)
    for r, (scene, L) in enumerate(cases):
        si = names.index(scene)
        bi = [b[0] for b in BLURS].index(L)
        img = SCENES[scene]().astype(np.float32) / 255
        s = synth_night_blur(img, NightBlurConfig(exposure=0.2, blur_length=L, blur_angle=BLURS[bi][1],
                                                  n_lights=8, seed=100 * si + bi))
        sy, sx = best_crop(s.light_mask, crop)
        for c, (key, label) in enumerate(cols):
            im = cv2.cvtColor(cv2.imread(str(results / "images" / f"{scene}_L{L}_{key}.png")), cv2.COLOR_BGR2RGB)
            im = np.clip(im[sy, sx].astype(np.float32) / 255 * gain, 0, 1)
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(label, fontsize=10, color=INK)
            if c == 0:
                ax.set_ylabel(f"{scene}, L={L}px", fontsize=9, color=INK)
    fig.tight_layout(pad=0.4)
    fig.savefig(out, dpi=220)
    plt.close(fig)


def iter_curve(results: Path, out: Path):
    c = pd.read_csv(results / "iter_curves.csv")
    c = c[c.kernel == "true"]
    g = c.groupby(["method", "iters"])[["psnr", "psnr_band"]].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    styles = {"RL": ("#5f6b7a", "-"), "Soft-mask RL (wide)": ("#2e86c1", "--"),
              "Soft-mask RL (narrow)": ("#2e86c1", "-"), "Hard-mask RL (narrow)": ("#3a9d5d", "-")}
    for ax, col, title in [(axes[0], "psnr", "Whole image"), (axes[1], "psnr_band", "Near lights (band)")]:
        for m, (color, ls) in styles.items():
            d = g[g.method == m]
            ax.plot(d.iters, d[col], ls, color=color, lw=2, label=m)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("RL iterations"); ax.set_ylabel("PSNR (dB)")
        ax.grid(alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def pipeline(out: Path):
    boxes = [
        ("Blurred night\nimage", None, "#f3f6fa", "#5f6b7a", "-"),
        ("Saturation mask", "Local threshold τ(x);\nclipped lights down-weighted", "#f3f6fa", "#5f6b7a", "--"),
        ("RL / DeblurGAN-v2", "Masked RL with kernel k,\nor pretrained GAN", "#ddeefb", "#2e86c1", "-"),
        ("Deblurred RGB\nimage", None, "#e3f8e9", "#3a9d5d", "-"),
        ("Downstream restoration\n& object detection", "Future integration", "#fafafa", "#9aa3ad", "--"),
    ]
    W, H, gap = 2.0, 1.0, 0.55
    fig, ax = plt.subplots(figsize=(12, 1.6))
    ax.set_xlim(-0.1, len(boxes) * (W + gap) - gap + 0.1); ax.set_ylim(-0.15, H + 0.15); ax.axis("off")
    for i, (title, sub, fc, ec, ls) in enumerate(boxes):
        x = i * (W + gap)
        ax.add_patch(FancyBboxPatch((x, 0), W, H, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=1.6, ls=ls))
        faded = i == len(boxes) - 1
        tcol = "#7c8691" if faded else INK
        if sub:
            ax.text(x + W / 2, H * 0.68, title, ha="center", va="center", fontsize=11.5 if not faded else 9.5, color=tcol)
            ax.text(x + W / 2, H * 0.28, sub, ha="center", va="center", fontsize=8 if not faded else 8, color=tcol)
        else:
            ax.text(x + W / 2, H / 2, title, ha="center", va="center", fontsize=12, color=tcol)
        if i < len(boxes) - 1:
            dashed = i == len(boxes) - 2
            ax.add_patch(FancyArrowPatch((x + W + 0.03, H / 2), (x + W + gap - 0.03, H / 2), arrowstyle="-|>",
                                         mutation_scale=14, lw=1.6, color="#9aa3ad" if dashed else "#2f3b4a",
                                         ls="--" if dashed else "-"))
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.02, transparent=True)
    plt.close(fig)


def equation(out: Path):
    fig = plt.figure(figsize=(6.4, 0.75))
    fig.text(0.0, 0.5,
             r"$s=\mathrm{clip}\!\left(\dfrac{Y-\tau}{1-\tau},0,1\right),\;\; M=1-s_d,\;\;"
             r"x^{t+1}=x^{t}\,\dfrac{\tilde{k}\ast\left(M\odot y\,/\,(k\ast x^{t})\right)}{\tilde{k}\ast M}$",
             fontsize=15, va="center", color="black")
    fig.savefig(out, dpi=220, bbox_inches="tight", pad_inches=0.03, transparent=True)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    res = Path(args.results)
    fig = res / "figures"
    fig.mkdir(exist_ok=True)
    visual(res, fig / "visual_comparison.png", [("astronaut", 17), ("coffee", 25)])
    iter_curve(res, fig / "psnr_vs_iterations.png")
    pipeline(fig / "pipeline.png")
    equation(fig / "soft_mask_rl_equation.png")
    print("wrote", sorted(p.name for p in fig.iterdir()))


if __name__ == "__main__":
    main()
