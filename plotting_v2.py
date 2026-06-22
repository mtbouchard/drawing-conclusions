# Matthew Bouchard (mattb415@stanford.edu)
# CS231N Final Project

import json
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "figure.dpi": 150,
})

COLORS = {
    "text_only": "#3498db",
    "clip_style": "#e67e22",
    "concat_fusion": "#95a5a6",
    "cross_attention_v2": "#e74c3c",
}
LABELS = {
    "text_only": "Text-Only (DistilBERT)",
    "clip_style": "CLIP-style (ViT+Text)",
    "concat_fusion": "Concat Fusion (ablation)",
    "cross_attention_v2": "Cross-Attention v2",
}


def load_data(hist_path="training_histories.json", results_path="results.json"):
    with open(hist_path) as f:
        histories = json.load(f)
    with open(results_path) as f:
        results = json.load(f)
    return histories, results


def plot_training_curves(histories, save_path="fig_training_curves.png"):
    """Training and validation accuracy/loss over epochs for all models."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # Train loss
    ax = axes[0]
    for key in histories:
        epochs = range(1, len(histories[key]["train_loss"]) + 1)
        ax.plot(epochs, histories[key]["train_loss"],
                marker="o", color=COLORS[key], label=LABELS[key], markersize=4)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Loss")
    ax.set_title("Training Loss")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Train accuracy
    ax = axes[1]
    for key in histories:
        epochs = range(1, len(histories[key]["train_acc"]) + 1)
        ax.plot(epochs, histories[key]["train_acc"],
                marker="o", color=COLORS[key], label=LABELS[key], markersize=4)
    ax.axhline(y=0.20, color="gray", linestyle="--", label="Random (20%)", alpha=0.7)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Training Accuracy")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Validation accuracy
    ax = axes[2]
    for key in histories:
        epochs = range(1, len(histories[key]["val_acc"]) + 1)
        ax.plot(epochs, histories[key]["val_acc"],
                marker="o", color=COLORS[key], label=LABELS[key], markersize=4)
    ax.axhline(y=0.20, color="gray", linestyle="--", label="Random (20%)", alpha=0.7)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_title("Validation Accuracy")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {save_path}")
    plt.close()


def plot_test_comparison(results, save_path="fig_test_comparison.png"):
    """Bar chart comparing test accuracy across all models."""
    models = ["Random\nBaseline", "Text-Only\n(DistilBERT)", "CLIP-style\n(ViT+Text)",
              "Concat Fusion\n(ablation)", "Cross-Attention\nv2"]
    accs = [
        0.20,
        results["text_only"].get("test_acc", 0),
        results["clip_style"].get("test_acc", 0),
        results["concat_fusion"].get("test_acc", 0),
        results["cross_attention_v2"].get("test_acc", 0),
    ]
    colors = ["#bdc3c7", COLORS["text_only"], COLORS["clip_style"],
              COLORS["concat_fusion"], COLORS["cross_attention_v2"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(models, accs, color=colors, edgecolor="white", linewidth=0.5)

    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{acc:.1%}", ha="center", va="bottom", fontweight="bold", fontsize=11)

    ax.set_ylabel("Test Accuracy")
    ax.set_title("Model Comparison — New Yorker Caption Matching")
    ax.set_ylim(0, max(accs) * 1.25)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.grid(True, axis="y", alpha=0.3)

    # Reference line: Hessel et al. ViT-L/14
    ax.axhline(y=0.62, color="#2ecc71", linestyle="--", alpha=0.7, label="Hessel et al. ViT-L/14 (~62%)")
    ax.legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {save_path}")
    plt.close()


def plot_overfitting_gap(histories, save_path="fig_overfitting_gap.png"):
    """Train–val accuracy gap over epochs (overfitting diagnostic)."""
    fig, ax = plt.subplots(figsize=(8, 5))

    for key in histories:
        h = histories[key]
        n = min(len(h["train_acc"]), len(h["val_acc"]))
        gap = [h["train_acc"][i] - h["val_acc"][i] for i in range(n)]
        epochs = range(1, n + 1)
        ax.plot(epochs, gap, marker="o", color=COLORS[key], label=LABELS[key], markersize=4)

    ax.axhline(y=0, color="gray", linestyle="-", alpha=0.3)
    ax.axhline(y=0.15, color="red", linestyle="--", alpha=0.4, label="Overfitting threshold (15%)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train Acc − Val Acc")
    ax.set_title("Generalization Gap (lower is better)")
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    histories, results = load_data()
    plot_training_curves(histories)
    plot_test_comparison(results)
    plot_overfitting_gap(histories)
    print("All plots generated.")
