"""
Method / experimental-design overview -> figures/F0_method_overview.png

One schematic that frames the whole study: the same input (a cartoon + 5 candidate
captions) is sent down three arms -- a representation arm (encoder + cosine), our
cross-attention arm, and a reasoning arm (LLM fusion / frontier models). Each arm
ends in its measured accuracy, and the bottom strip shows the decomposition:
representation buys ~+12pp (to the ~61% ceiling); the frontier bundle (encoder + reasoning +
scale) closes the remaining ~+32pp and is read as an upper-bound probe, not reasoning alone.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = "figures"
os.makedirs(OUT, exist_ok=True)

C_INPUT = "#e9ecef"
C_REPR = "#6baed6"
C_REPR_CHIP = "#c6dbef"
C_OURS = "#66c2a4"
C_OURS_CHIP = "#ccece6"
C_REAS = "#fd8d3c"
C_REAS_CHIP = "#fdd0a2"
C_HUMAN = "#2c7a3f"
C_INK = "#1a1a1a"


def box(ax, cx, cy, w, h, text, fc, ec="#222", fs=9.5, lw=1.3, weight="normal", tc="#111"):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=1.1",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, zorder=3,
            weight=weight, color=tc)


def chip(ax, cx, cy, w, h, big, small, fc, ec):
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=1.4",
        facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=2))
    ax.text(cx, cy + 1.6, big, ha="center", va="center", fontsize=14.5,
            weight="bold", color="#10243a", zorder=3)
    ax.text(cx, cy - 2.4, small, ha="center", va="center", fontsize=7.8,
            color="#33445a", zorder=3)


def arrow(ax, x1, y1, x2, y2, color="#444", lw=1.6, ls="-"):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
        color=color, lw=lw, linestyle=ls, zorder=1, shrinkA=3, shrinkB=3))


fig, ax = plt.subplots(figsize=(12.2, 7.0))
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

ax.text(50, 96.5, "One task, three ways to solve it: decomposing representation vs. reasoning",
        ha="center", va="center", fontsize=14.5, weight="bold", color=C_INK)

# Input (spans the three lanes on the left)
box(ax, 12, 58, 20, 30,
    "INPUT\n\nCartoon image\n+\n5 candidate captions\n\n(1 real, 4 distractors\nfrom other contests)",
    C_INPUT, fs=9.5, weight="normal")

LANE_R, LANE_O, LANE_A = 80, 58, 36   # y centers: representation / ours / reasoning
MX = 47    # method box center x
CX = 80    # chip center x

# fan-out arrows from input
for y in (LANE_R, LANE_O, LANE_A):
    arrow(ax, 22.2, 58, 31.0, y, color="#888")

# Lane labels (left tags)
ax.text(47, 90.5, "REPRESENTATION ARM", ha="center", fontsize=9.5, weight="bold", color="#2b6ca3")
ax.text(47, 68.5, "OUR ARCHITECTURE", ha="center", fontsize=9.5, weight="bold", color="#2a8f73")
ax.text(47, 46.5, "REASONING ARM", ha="center", fontsize=9.5, weight="bold", color="#c0581a")

# Representation lane
box(ax, MX, LANE_R, 31, 12,
    "embed image & captions  ->  cosine match\n"
    "CLIP (FT / zero-shot) · SigLIP 2 · LAION H/14 · Gemini-Embed",
    C_REPR, fs=8.0)
arrow(ax, MX + 15.7, LANE_R, CX - 9.2, LANE_R, color=C_REPR)
chip(ax, CX, LANE_R, 17, 12, "~61%", "representation ceiling", C_REPR_CHIP, "#3a78a8")

# Our architecture lane
box(ax, MX, LANE_O, 31, 12,
    "CLIP + gated cross-attention (v3.1-v3.3)\n"
    "enrich vs. scene description  ->  cosine",
    C_OURS, fs=8.0)
arrow(ax, MX + 15.7, LANE_O, CX - 9.2, LANE_O, color=C_OURS)
chip(ax, CX, LANE_O, 17, 12, "58-60%", "no gain over plain CLIP", C_OURS_CHIP, "#2a8f73")

# Reasoning lane
box(ax, MX, LANE_A, 31, 13,
    "(a) LLM caption expansion + late fusion (frozen CLIP)\n"
    "(b) frontier model reasons over the 5 options\n"
    "GPT-5 · Gemini 3.5 Flash · Claude",
    C_REAS, fs=8.0)
arrow(ax, MX + 15.7, LANE_A, CX - 9.2, LANE_A, color=C_REAS)
chip(ax, CX, LANE_A, 17, 13, "64.6 -> 93.6%", "reasoning + scale (frontier)", C_REAS_CHIP, "#c0581a")

# Human reference line
ax.plot([71.5, 88.5], [27, 27], color=C_HUMAN, lw=1.6, ls="--", zorder=1)
ax.text(80, 24.8, "human expert 94.3%", ha="center", fontsize=8.2,
        color=C_HUMAN, weight="bold")

# Bottom decomposition strip
y0 = 11
box(ax, 50, y0, 92, 12.5, "", "#fbfcfe", ec="#dbe2ea", lw=1.2)
ax.text(9.5, y0 + 4.6, "Decomposition", fontsize=9.5, weight="bold", color=C_INK, va="center")

def node(ax, x, val, lab, color):
    ax.add_patch(plt.Circle((x, y0 - 1.2), 0.9, color=color, zorder=4))
    ax.text(x, y0 + 2.0, val, ha="center", fontsize=10.5, weight="bold", color="#10243a")
    ax.text(x, y0 - 4.1, lab, ha="center", fontsize=7.6, color="#445")

xs = [24, 46, 68, 88]
node(ax, xs[0], "48.7%", "CLIP cosine", C_REPR)
node(ax, xs[1], "~61%", "ceiling", C_REPR)
node(ax, xs[2], "93.6%", "Gemini (reason)", C_REAS)
node(ax, xs[3], "94.3%", "human", C_HUMAN)

def seg(ax, x1, x2, color, label):
    ax.add_patch(FancyArrowPatch((x1 + 1.2, y0 - 1.2), (x2 - 1.2, y0 - 1.2),
                 arrowstyle="-|>", mutation_scale=12, color=color, lw=2.4, zorder=3))
    ax.text((x1 + x2) / 2, y0 + 0.2, label, ha="center", fontsize=8.2,
            weight="bold", color=color,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))

seg(ax, xs[0], xs[1], "#2b6ca3", "representation  +12pp")
seg(ax, xs[1], xs[2], "#c0581a", "frontier bundle  +32pp")

plt.tight_layout()
path = os.path.join(OUT, "F0_method_overview.png")
plt.savefig(path, dpi=200, bbox_inches="tight")
print(f"saved {path}")
