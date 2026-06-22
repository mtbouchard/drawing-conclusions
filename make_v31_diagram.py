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
C_PROJ = "#6baed6"
C_SCORE = "#fdd0a2"
C_BRIDGE = "#de2d26"
C_PLAIN = "#f0f0f0"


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


fig, ax = plt.subplots(figsize=(11, 9))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

IMG, CAP, MID = 24, 76, 50

# ── inputs ──
box(ax, IMG, 95, 20, 5, "Cartoon image", C_INPUT, fs=9.5)
box(ax, MID, 95, 22, 5, "Scene description\n(from_description)", C_INPUT, fs=8.5)
box(ax, CAP, 95, 22, 5, "5 candidate captions", C_INPUT, fs=9.5)

# ── encoders ──
box(ax, IMG, 86, 22, 5.5, "CLIP vision_model\nViT-L/14  (frozen*)", C_FROZEN, fs=8.5)
box(ax, MID, 86, 22, 5.5, "CLIP text_model\n(frozen*)", C_FROZEN, fs=8.5)
box(ax, CAP, 86, 22, 5.5, "CLIP text_model\n(frozen*)", C_FROZEN, fs=8.5)
arrow(ax, IMG, 92.3, IMG, 88.8)
arrow(ax, MID, 92.3, MID, 88.8)
arrow(ax, CAP, 92.3, CAP, 88.8)

# token tensors
box(ax, IMG, 78, 22, 4.5, "patches  [B, 257, 1024]", "#f7fbff", fs=8)
box(ax, MID, 78.5, 20, 4, "desc_hidden  [B, L, 768]", "#f7fbff", fs=8)
box(ax, CAP, 78, 22, 4.5, "EOS token  [B·K, 768]", "#f7fbff", fs=8)
arrow(ax, IMG, 83.2, IMG, 80.3)
arrow(ax, MID, 83.2, MID, 80.6)
arrow(ax, CAP, 83.2, CAP, 80.3)

# ── description routes to the IMAGE branch only ──
box(ax, 36, 70, 17, 5, "desc_up_proj\n768 → 1024", "white", ec=C_BRIDGE, fs=8,
    ls="--", lw=1.8, weight="bold")
arrow(ax, MID - 9, 78.0, 40, 72.2, color=C_BRIDGE, ls="--")
arrow(ax, 36, 67.4, IMG + 9, 64.5, color=C_BRIDGE, ls="--",
      label="K/V", lx=29, ly=65.5, lcolor=C_BRIDGE)
ax.text(MID, 73.5, "description used on the IMAGE side only", fontsize=7.5,
        color="#888", ha="center", style="italic")

# ── image cross-attention + gate ──
box(ax, IMG, 62, 24, 6, "cross-attention ×2\npatches (query) ◄ description", C_XATTN, fs=8.2)
arrow(ax, IMG, 75.7, IMG, 65.2)
box(ax, IMG, 54, 24, 5, "enriched CLS [1024]\n→ post_layernorm", "#fff5eb", fs=8)
arrow(ax, IMG, 58.9, IMG, 56.6)
box(ax, IMG, 45.5, 26, 6, "single gate  α = σ(gate) ≈ 0.73\n0.73·enriched + 0.27·original",
    C_GATE_ON, fs=8.2, lw=1.8, weight="bold")
arrow(ax, IMG, 51.4, IMG, 48.7)
arrow(ax, IMG + 12.5, 78, IMG + 13.6, 45.5, color="gray", ls=":", lw=1.0,
      label="orig pooled", lx=IMG + 17.5, ly=62, fs=6.5, lcolor="gray")

# ── caption side: PLAIN CLIP (no enrichment, no gate) ──
arrow(ax, CAP, 75.7, CAP, 39.6, color="#777", ls=(0, (4, 3)), lw=1.4,
      label="plain CLIP — captions NOT enriched\n(no cross-attn, no gate,\ndescription unused here)",
      lx=CAP, ly=58, fs=7.6, lcolor="#555")

# ── projections ──
box(ax, IMG, 37, 24, 5, "visual_projection\n1024 → 768", C_PROJ, fs=8.2)
box(ax, CAP, 37, 24, 5, "text_projection\n768 → 768", C_PROJ, fs=8.2)
arrow(ax, IMG, 42.4, IMG, 39.6)

# embeddings
box(ax, IMG, 30, 22, 4.5, "L2 norm → img_emb [B, 768]", "#f7fbff", fs=7.8)
box(ax, CAP, 30, 22, 4.5, "L2 norm → cap_emb [B, 5, 768]", "#f7fbff", fs=7.8)
arrow(ax, IMG, 34.5, IMG, 32.3)
arrow(ax, CAP, 34.5, CAP, 32.3)

# ── scoring ──
box(ax, MID, 21, 40, 5.5,
    "score = cosine(img_emb, cap_emb) · temperature   →  [B, 5]", C_SCORE, fs=8.5)
arrow(ax, IMG, 27.7, MID - 14, 23.8)
arrow(ax, CAP, 27.7, MID + 14, 23.8)
box(ax, MID, 13, 30, 4.5, "softmax over 5  →  cross-entropy", "#fee6ce", fs=8.5)
arrow(ax, MID, 18.2, MID, 15.3)

# ── title + legend + footnote ──
ax.text(MID, 99.3, "v3.1 — Image-only Cross-Attention (single enriched branch)",
        ha="center", va="center", fontsize=13, weight="bold")

legend = [
    (C_FROZEN, "CLIP encoders / projections (pretrained)"),
    (C_XATTN, "cross-attention (trainable, new) — image only"),
    (C_GATE_ON, "single learned gate — image branch fires (≈0.73)"),
    (C_PLAIN, "caption side = plain CLIP (no enrichment)"),
    ("white", "untrained desc_up_proj bridge (removed in v3.3)"),
]
for i, (c, lab) in enumerate(legend):
    yy = 8.5 - i * 2.2
    ec = C_BRIDGE if "bridge" in lab else "black"
    ls = "--" if "bridge" in lab else "-"
    ax.add_patch(FancyBboxPatch((2, yy - 0.8), 2.2, 1.6,
                 boxstyle="round,pad=0.02", facecolor=c, edgecolor=ec,
                 linestyle=ls, linewidth=1.4))
    ax.text(5, yy, lab, fontsize=7.3, va="center")

ax.text(98, 2, "* last 2–4 encoder layers unfrozen in the unfrozen run; "
        "v3.2 adds a second (caption) enrichment branch",
        fontsize=6.5, color="gray", ha="right", va="center")

plt.tight_layout()
path = os.path.join(OUT, "F7_v31_architecture.png")
plt.savefig(path, dpi=200, bbox_inches="tight")
print(f"saved {path}")
