# Matthew Bouchard (mattb415@stanford.edu)
# CS231N Final Project

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "figures"
os.makedirs(OUT, exist_ok=True)
CHANCE = 20.0
plt.rcParams.update({"font.size": 11})


def f1_decomposition():
    # From-Pixels matching unless noted. (RESEARCH_NOTES §4.7)
    systems = [
        ("CLIP cosine\n(zero-shot)", 48.7, "#9ecae1"),
        ("CLIP fine-tuned\n(Hessel repro)", 61.2, "#6baed6"),
        ("Gemini Embedding 2\n(zero-shot)", 61.17, "#4292c6"),
        ("+ reasoning fusion\n(v3.9+v3.8)", 64.6, "#2171b5"),
        ("GPT-5\n(direct)", 87.88, "#fd8d3c"),
        ("Gemini 3.5 Flash\n(reasoning)", 93.56, "#e6550d"),
        ("Human expert", 94.28, "#31a354"),
    ]
    labels = [s[0] for s in systems]
    vals = [s[1] for s in systems]
    colors = [s[2] for s in systems]

    fig, ax = plt.subplots(figsize=(9, 5))
    y = range(len(systems))
    ax.barh(list(y), vals, color=colors, edgecolor="black", linewidth=0.5)
    for i, v in enumerate(vals):
        ax.text(v + 0.8, i, f"{v:.1f}%", va="center", fontsize=10)
    ax.axvline(CHANCE, color="gray", ls=":", lw=1)
    ax.text(CHANCE + 0.5, -0.6, "chance 20%", color="gray", fontsize=8)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Matching accuracy (%)   ·   n=528")
    ax.set_xlim(0, 105)
    ax.invert_yaxis()
    ax.set_title("Representation saturates near ~61%; frontier systems break it", fontsize=13, pad=12)
    # annotation brackets
    ax.annotate("", xy=(61.2, 1.5), xytext=(48.7, 1.5),
                arrowprops=dict(arrowstyle="<->", color="#08519c"))
    ax.text(54.5, 1.05, "representation\n+12pp", color="#08519c", ha="center", fontsize=9)
    ax.annotate("", xy=(93.56, 5.0), xytext=(61.2, 5.0),
                arrowprops=dict(arrowstyle="<->", color="#a63603"))
    ax.text(77, 4.45, "frontier bundle\n+~32pp", color="#a63603", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/F1_decomposition.png", dpi=150)
    plt.close(fig)


def f2_fusion_sweep():
    # Validation-tuned reasoning arm, frozen CLIP (RESEARCH_NOTES §4.4). Test accs.
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    fp = [49.43, 56.44, 54.17, 49.81, 41.67]
    fd = [35.23, 41.10, 47.35, 49.05, 46.78]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(alphas, fp, "o-", color="#2171b5", label="From-Pixels (image query)")
    ax.plot(alphas, fd, "s-", color="#e6550d", label="From-Description (scene query)")
    # mark optima
    ax.scatter([0.25], [56.44], s=180, facecolors="none", edgecolors="#2171b5", linewidths=2)
    ax.scatter([0.75], [49.05], s=180, facecolors="none", edgecolors="#e6550d", linewidths=2)
    ax.annotate("FP optimum a=0.25", (0.25, 56.44), textcoords="offset points",
                xytext=(10, 8), color="#2171b5", fontsize=9)
    ax.annotate("FD optimum a=0.75", (0.75, 49.05), textcoords="offset points",
                xytext=(-5, 10), color="#e6550d", fontsize=9)
    ax.set_xlabel("fusion weight a   ·   score = (1−a)·cos(caption) + a·cos(expansion)")
    ax.set_ylabel("Matching accuracy (%)   ·   n=528")
    ax.set_title("Reasoning helps — and the optimal weight flips with query modality", fontsize=12)
    ax.text(0.02, 35.5, "a=0: caption only", fontsize=8, color="gray")
    ax.text(0.78, 41.0, "a=1: expansion only", fontsize=8, color="gray")
    ax.legend(loc="lower center")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/F2_fusion_sweep.png", dpi=150)
    plt.close(fig)


def f3_nonreasoning():
    # Representation-only levers, From-Pixels (RESEARCH_NOTES §4.2 / §4.5).
    items = [
        ("SigLIP 2\n(zero-shot)", 47.92),
        ("LAION-2B\nViT-L/14", 50.95),
        ("LAION-2B\nViT-H/14", 54.36),
        ("MaxSim\n(CLIP-L)", 54.92),
        ("CLIP-L\n@224", 60.98),
        ("CLIP-L @336\n(fine-tuned)", 61.17),
        ("Gemini Embed 2\n(zero-shot)", 61.17),
    ]
    labels = [i[0] for i in items]
    vals = [i[1] for i in items]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(range(len(items)), vals, color="#6baed6", edgecolor="black", linewidth=0.5)
    bars[-1].set_color("#2171b5")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.6, f"{v:.1f}", ha="center", fontsize=9)
    ax.axhline(62.3, color="#a63603", ls="--", lw=1.2, label="Hessel fine-tuned CLIP (~62.3%)")
    ax.axhline(CHANCE, color="gray", ls=":", lw=1, label="chance (20%)")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Matching accuracy (%)   ·   n=528")
    ax.set_ylim(0, 75)
    ax.set_title("No representation lever beats ~61% (the ceiling)", fontsize=13)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/F3_nonreasoning.png", dpi=150)
    plt.close(fig)


def f4_sanity():
    # Gemini 3.5 Flash leakage controls (RESEARCH_NOTES Frontier eval).
    conds = ["real image", "shuffle\n(wrong image)", "blank\n(gray image)"]
    vals = [93.56, 19.89, 22.0]
    colors = ["#31a354", "#de2d26", "#de2d26"]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(range(3), vals, color=colors, edgecolor="black", linewidth=0.5)
    for i, v in enumerate(vals):
        ax.text(i, v + 1.2, f"{v:.1f}%", ha="center", fontsize=10)
    ax.axhline(CHANCE, color="gray", ls=":", lw=1)
    ax.text(2.3, CHANCE + 1.0, "chance 20%", color="gray", fontsize=8, ha="right")
    ax.set_xticks(range(3))
    ax.set_xticklabels(conds)
    ax.set_ylabel("Gemini 3.5 Flash accuracy (%)   ·   n=528")
    ax.set_ylim(0, 100)
    ax.set_title("93.6% is genuine visual grounding, not memorization", fontsize=12)
    fig.tight_layout()
    fig.savefig(f"{OUT}/F4_sanity.png", dpi=150)
    plt.close(fig)


def f5_desc_source():
    # v3.3 reasoning-source ablation (PAPER_SYNTHESIS §4.8). Same architecture,
    # retrained varying ONLY the text fed to the cross-attention. Test accuracy.
    items = [
        ("none\n(no reasoning text)", 60.0),
        ("scene only\n(image_description)", 58.7),
        ("reasoning only\n(uncanny)", 59.1),
        ("full\n(from_description)", 60.4),
    ]
    labels = [i[0] for i in items]
    vals = [i[1] for i in items]
    # ±1.3pp single-seed noise band measured from the desc-agnostic cosine baseline
    base, noise = 59.5, 1.3
    fig, ax = plt.subplots(figsize=(7.5, 5))
    bars = ax.bar(range(len(items)), vals, color="#6baed6",
                  edgecolor="black", linewidth=0.5, zorder=3)
    bars[0].set_color("#bdbdbd")  # the "no reasoning" control
    ax.axhspan(base - noise, base + noise, color="#fdd0a2", alpha=0.5, zorder=1,
               label="±1.3pp single-seed noise (baseline)")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.4, f"{v:.1f}", ha="center", fontsize=10, zorder=4)
    ax.axhline(CHANCE, color="gray", ls=":", lw=1, zorder=2)
    ax.text(len(items) - 0.5, CHANCE + 0.8, "chance 20%", color="gray",
            fontsize=8, ha="right")
    ax.set_xticks(range(len(items)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("v3.3 matching accuracy (%)   ·   n=528")
    ax.set_ylim(0, 75)
    ax.set_title("Access \u2260 ability: reasoning text through our cross-attention adds nothing",
                 fontsize=12)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/F5_desc_source.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    f1_decomposition()
    f2_fusion_sweep()
    f3_nonreasoning()
    f4_sanity()
    f5_desc_source()
    print(f"Wrote 5 figures to {OUT}/: "
          "F1_decomposition.png, F2_fusion_sweep.png, F3_nonreasoning.png, "
          "F4_sanity.png, F5_desc_source.png")
