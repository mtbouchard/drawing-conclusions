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
C_XATTN = "#fdae6b"
C_GATE_ON = "#31a354"
C_GATE_OFF = "#cbe7c9"
C_PROJ = "#6baed6"
C_SCORE = "#fdd0a2"
C_GOOD = "#2c7fb8"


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


fig, ax = plt.subplots(figsize=(11, 9.4))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

IMG, CAP, MID = 24, 76, 50

# inputs
box(ax, IMG, 96, 20, 4.6, "Cartoon image", C_INPUT, fs=9.5)
box(ax, MID, 96, 22, 4.6, "Scene description\n(from_description)", C_INPUT, fs=8.5)
box(ax, CAP, 96, 22, 4.6, "5 candidate captions", C_INPUT, fs=9.5)

# encoders
box(ax, IMG, 88, 22, 5.2, "CLIP vision_model\nViT-L/14  (frozen*)", C_FROZEN, fs=8.5)
box(ax, MID, 88, 22, 5.2, "CLIP text_model\n(shared, frozen*)", C_FROZEN, fs=8.5)
box(ax, CAP, 88, 22, 5.2, "CLIP text_model\n(shared, frozen*)", C_FROZEN, fs=8.5)
arrow(ax, IMG, 93.7, IMG, 90.7)
arrow(ax, MID, 93.7, MID, 90.7)
arrow(ax, CAP, 93.7, CAP, 90.7)

box(ax, MID, 80.5, 21, 4, "desc_hidden  [B, L, 768]\n(native — no up-proj)", "#eafff0",
    ec=C_GOOD, fs=7.6)
box(ax, CAP, 81, 22, 4, "cap_hidden  [B·K, L, 768]", "#f7fbff", fs=8)
arrow(ax, MID, 85.4, MID, 82.6)
arrow(ax, CAP, 85.4, CAP, 83.1)

# IMAGE branch — project FIRST
box(ax, IMG, 81, 22, 4.2, "patches [B,257,1024]\n→ post_layernorm", "#f7fbff", fs=7.6)
arrow(ax, IMG, 85.4, IMG, 83.2)
box(ax, IMG, 73.5, 24, 5.2, "visual_projection  1024 → 768\n(PROJECT FIRST)",
    C_PROJ, fs=8, lw=1.7, weight="bold")
arrow(ax, IMG, 78.9, IMG, 76.2, label="", )
box(ax, IMG, 65.5, 24, 4.4, "patches_proj  [B, 257, 768]\n(joint scoring space)", "#deebf7", fs=7.6)
arrow(ax, IMG, 70.9, IMG, 67.8)

# description native -> both branches
arrow(ax, MID - 9.5, 80.5, IMG + 9, 62.0, color=C_GOOD,
      label="desc (native 768)  K/V", lx=39, ly=70.5, fs=7, lcolor=C_GOOD)
arrow(ax, MID + 9.5, 80.5, CAP - 9, 62.0, color=C_GOOD,
      label="desc (native 768)  K/V", lx=61, ly=70.5, fs=7, lcolor=C_GOOD)

# cross-attention IN joint space (image) / native (caption)
box(ax, IMG, 59, 24, 5.6, "cross-attention ×2  (in 768-d joint space)\npatches_proj (query) ◄ description",
    C_XATTN, fs=7.8)
box(ax, CAP, 59, 24, 5.6, "cross-attention ×2\ncaption (query) ◄ description", C_XATTN, fs=8)
arrow(ax, IMG, 63.3, IMG, 61.8)
arrow(ax, CAP, 79.0, CAP, 61.8)

box(ax, IMG, 51.5, 22, 4.2, "enriched CLS [768]", "#fff5eb", fs=8)
box(ax, CAP, 51.5, 22, 4.2, "enriched EOS [768]", "#fff5eb", fs=8)
arrow(ax, IMG, 56.2, IMG, 53.6)
arrow(ax, CAP, 56.2, CAP, 53.6)

# gates
box(ax, IMG, 43.5, 26, 6, "gate  α = σ(img_gate) = 0.73\n0.73·enriched + 0.27·proj-CLS",
    C_GATE_ON, fs=8, lw=1.8, weight="bold")
box(ax, CAP, 43.5, 26, 6, "gate  α = σ(cap_gate) = 0.50\n0.50·enriched + 0.50·original",
    C_GATE_OFF, fs=8)
arrow(ax, IMG, 49.4, IMG, 46.7)
arrow(ax, CAP, 49.4, CAP, 46.7)
# residuals
arrow(ax, IMG + 12.5, 65.5, IMG + 13.4, 43.5, color="gray", ls=":", lw=1.0,
      label="proj-CLS", lx=IMG + 16.5, ly=55, fs=6.5, lcolor="gray")
arrow(ax, CAP + 12.5, 81, CAP + 13.4, 43.5, color="gray", ls=":", lw=1.0,
      label="orig EOS", lx=CAP + 16.5, ly=62, fs=6.5, lcolor="gray")

# image side: NO projection after gate (already joint); caption: text_projection
box(ax, IMG, 35.5, 24, 4.6, "L2 norm → img_emb [B, 768]\n(no projection after — already joint)",
    "#eafff0", ec=C_GOOD, fs=7.4)
arrow(ax, IMG, 40.5, IMG, 37.8)
box(ax, CAP, 36, 24, 4.6, "text_projection 768→768\n→ L2 norm → cap_emb [B,5,768]", C_PROJ, fs=7.6)
arrow(ax, CAP, 40.5, CAP, 38.3)

# scoring
box(ax, MID, 24, 40, 5.2,
    "score = cosine(img_emb, cap_emb) · temperature   →  [B, 5]", C_SCORE, fs=8.4)
arrow(ax, IMG, 33.2, MID - 14, 26.6)
arrow(ax, CAP, 33.7, MID + 14, 26.6)
box(ax, MID, 16, 30, 4.4, "softmax over 5  →  cross-entropy", "#fee6ce", fs=8.4)
arrow(ax, MID, 21.4, MID, 18.2)

# title + legend
ax.text(MID, 99.6, "v3.3 — Early-Projection Cross-Attention (enrich in the joint scoring space)",
        ha="center", va="center", fontsize=12.5, weight="bold")

legend = [
    (C_FROZEN, "CLIP encoders / projections (pretrained)"),
    (C_XATTN, "cross-attention (trainable, new)"),
    (C_GATE_ON, "learned gate — image branch fires (0.73)"),
    (C_GATE_OFF, "learned gate — caption branch idle (0.50)"),
    ("#eafff0", "v3.3 change: project-first + native-768 desc (no bridge)"),
]
for i, (c, lab) in enumerate(legend):
    yy = 9.0 - i * 2.1
    ec = C_GOOD if "v3.3 change" in lab else "black"
    ax.add_patch(FancyBboxPatch((2, yy - 0.8), 2.2, 1.6,
                 boxstyle="round,pad=0.02", facecolor=c, edgecolor=ec, linewidth=1.4))
    ax.text(5, yy, lab, fontsize=7.2, va="center")

ax.text(98, 2, "* last 4 vision / 2 text layers unfrozen; vs v3.2: project BEFORE "
        "enrich, drop desc_up_proj 768→1024 bridge",
        fontsize=6.5, color="gray", ha="right", va="center")

plt.tight_layout()
path = os.path.join(OUT, "F8_v33_architecture.png")
plt.savefig(path, dpi=200, bbox_inches="tight")
print(f"saved {path}")
