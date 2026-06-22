# Matthew Bouchard (mattb415@stanford.edu)
# CS231N Final Project

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = "figures"
os.makedirs(OUT, exist_ok=True)

C_INPUT = "#eaeaea"
C_FROZEN = "#c6dbef"
C_ENC = "#9ecae1"
C_PROJ = "#6baed6"
C_HEAD = "#fdae6b"
C_SCORE = "#fdd0a2"


def box(ax, cx, cy, w, h, text, fc, ec="black", fs=9, ls="-", lw=1.2, weight="normal"):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.8",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, zorder=3, weight=weight)


def arrow(ax, x1, y1, x2, y2, color="black", ls="-", lw=1.3, label=None,
          lx=None, ly=None, fs=7.5, lcolor="black"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
        color=color, lw=lw, linestyle=ls, zorder=1, shrinkA=2, shrinkB=2))
    if label:
        ax.text(lx if lx is not None else (x1 + x2) / 2,
                ly if ly is not None else (y1 + y2) / 2,
                label, fontsize=fs, color=lcolor, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
                zorder=4)


# ──────────────────────────────────────────────────────────────
# F9 — Text-only baseline (DistilBERT, no image)
# ──────────────────────────────────────────────────────────────
def text_only():
    fig, ax = plt.subplots(figsize=(8.5, 8))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    L, R, MID = 33, 67, 50

    box(ax, L, 92, 30, 6, "Scene description\n(from_description)", C_INPUT, fs=9)
    box(ax, R, 92, 30, 6, "one candidate caption\n(of 5, looped)", C_INPUT, fs=9)
    box(ax, MID, 80, 46, 6, "concat  [ description  ·  caption ]  tokens", "#f7fbff", fs=9)
    arrow(ax, L, 88.7, L, 83.2); arrow(ax, R, 88.7, R, 83.2)

    box(ax, MID, 67, 40, 7, "DistilBERT  (text encoder)\nbase-uncased", C_ENC, fs=9.5)
    arrow(ax, MID, 76.8, MID, 70.7)
    box(ax, MID, 55, 32, 5.5, "[CLS] hidden  [B, 768]", "#f7fbff", fs=8.5)
    arrow(ax, MID, 63.3, MID, 57.9)
    box(ax, MID, 44, 30, 6, "Linear scorer\n768 → 1", C_HEAD, fs=9, lw=1.6, weight="bold")
    arrow(ax, MID, 52.1, MID, 47.2)
    box(ax, MID, 33, 34, 5.5, "logit for this caption  →  stack to [B, 5]", "#fff5eb", fs=8.5)
    arrow(ax, MID, 41.1, MID, 35.9)
    box(ax, MID, 23, 30, 5.5, "softmax over 5  →  cross-entropy", C_SCORE, fs=9)
    arrow(ax, MID, 30.2, MID, 25.9)

    ax.text(MID, 98.5, "Baseline A — Text-only (DistilBERT, no image)",
            ha="center", va="center", fontsize=13, weight="bold")
    ax.text(MID, 12, "Reads description + caption text only — NO cartoon image.\n"
            "Tests how far pure language (scene words + caption) gets. (~47–48%)",
            ha="center", va="center", fontsize=8.5, color="#555")
    plt.tight_layout()
    p = os.path.join(OUT, "F9_textonly_architecture.png")
    plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"saved {p}"); plt.close(fig)


# ──────────────────────────────────────────────────────────────
# F10 — CLIP-cosine baseline (image vs caption, no description)
# ──────────────────────────────────────────────────────────────
def clip_cosine():
    fig, ax = plt.subplots(figsize=(9.5, 8))
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
    IMG, CAP, MID = 27, 73, 50

    box(ax, IMG, 92, 24, 6, "Cartoon image", C_INPUT, fs=9.5)
    box(ax, CAP, 92, 26, 6, "5 candidate captions", C_INPUT, fs=9.5)

    box(ax, IMG, 79, 24, 6.5, "CLIP vision_model\nViT-L/14", C_ENC, fs=9)
    box(ax, CAP, 79, 26, 6.5, "CLIP text_model", C_ENC, fs=9)
    arrow(ax, IMG, 88.7, IMG, 82.6); arrow(ax, CAP, 88.7, CAP, 82.6)

    box(ax, IMG, 67, 24, 5.5, "pooled CLS  [B, 1024]", "#f7fbff", fs=8.5)
    box(ax, CAP, 67, 26, 5.5, "EOS token  [B·K, 768]", "#f7fbff", fs=8.5)
    arrow(ax, IMG, 75.4, IMG, 70.0); arrow(ax, CAP, 75.4, CAP, 70.0)

    box(ax, IMG, 55, 24, 6, "visual_projection\n1024 → 768", C_PROJ, fs=9)
    box(ax, CAP, 55, 26, 6, "text_projection\n768 → 768", C_PROJ, fs=9)
    arrow(ax, IMG, 64.0, IMG, 58.2); arrow(ax, CAP, 64.0, CAP, 58.2)

    box(ax, IMG, 44, 24, 5.5, "L2 norm → img_emb [B, 768]", "#f7fbff", fs=8.3)
    box(ax, CAP, 44, 26, 5.5, "L2 norm → cap_emb [B, 5, 768]", "#f7fbff", fs=8.3)
    arrow(ax, IMG, 51.8, IMG, 47.0); arrow(ax, CAP, 51.8, CAP, 47.0)

    box(ax, MID, 32, 42, 6,
        "score = cosine(img_emb, cap_emb) · temp   →  [B, 5]", C_SCORE, fs=9)
    arrow(ax, IMG, 41.0, MID - 15, 35.2); arrow(ax, CAP, 41.0, MID + 15, 35.2)
    box(ax, MID, 22, 30, 5.5, "softmax over 5  →  cross-entropy", "#fee6ce", fs=9)
    arrow(ax, MID, 28.8, MID, 24.9)

    ax.text(MID, 98.5, "Baseline B — CLIP cosine (image ↔ caption, no description)",
            ha="center", va="center", fontsize=12.5, weight="bold")
    ax.text(MID, 12, "Plain dual-encoder cosine — NO scene description, no cross-attention.\n"
            "The representation-only reference (zero-shot 48.7% @224 / ~61–62% @336+SquarePad).",
            ha="center", va="center", fontsize=8.3, color="#555")
    plt.tight_layout()
    p = os.path.join(OUT, "F10_clip_cosine_architecture.png")
    plt.savefig(p, dpi=200, bbox_inches="tight"); print(f"saved {p}"); plt.close(fig)


if __name__ == "__main__":
    text_only()
    clip_cosine()
