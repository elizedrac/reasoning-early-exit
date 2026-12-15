"""
Slide figure for Extension 2 (dark background, GSM8K and MATH-500).

    python results/plot_ext2_slide.py

Writes results/figures/ext2_sae_slide.png: test ROC-AUC of the probe vs. layer, SAE latents
(results/sae/sae_L{n}) vs. raw MLP output with the same L1 logistic trainer (results/sae/mlp_sk_L{n}).
Dotted: the strong baseline on the final hidden state (results/probe_linear).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = [("gsm8k_test", "GSM8K"), ("math500_test", "MATH-500")]
LIME, PURPLE, ORANGE = "#d4f57a", "#b58cff", "#ff9f5a"
LAYERS = [8, 16, 24]


def auc(rel, name):
    with open(os.path.join(HERE, rel, "summary.json")) as f:
        return json.load(f)["test"][name]["probe"]["roc_auc"]


def main():
    plt.style.use("dark_background")
    plt.rcParams.update({"font.size": 15, "axes.facecolor": "black", "figure.facecolor": "black"})
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    # Raw-MLP labels above their points, SAE labels below, so they never overlap.
    series = [("sae/sae_L{}", "SAE features", PURPLE, "P", -12, "top"),
              ("sae/mlp_sk_L{}", "raw MLP output (same trainer)", ORANGE, "X", 10, "bottom")]
    for ax, (name, title) in zip(axes, SETS):
        for pattern, label, color, marker, dy, va in series:
            ys = [auc(pattern.format(n), name) for n in LAYERS]
            ax.plot(LAYERS, ys, marker=marker, color=color, label=label, ms=9, lw=2.2)
            for n, y in zip(LAYERS, ys):
                ax.annotate(f"{y:.3f}", (n, y), fontsize=11, color="#cccccc", ha="center", va=va,
                            textcoords="offset points", xytext=(0, dy))
        base = auc("probe_linear", name)
        ax.axhline(base, color=LIME, ls=":", lw=1.8, label="strong baseline, final hidden state")
        ax.set_xticks(LAYERS)
        ax.set_xlim(6, 25.5)
        ax.set_ylim(0.72, 0.88)
        ax.set_title(title, fontsize=18, pad=10)
        ax.set_xlabel("layer")
        ax.set_ylabel("probe ROC-AUC (test)")
        ax.grid(alpha=0.2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(fontsize=12, loc="lower right", frameon=False)
    fig.tight_layout()
    out = os.path.join(HERE, "figures", "ext2_sae_slide.png")
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
