"""
Slide figures for the Extension 1 diagnostics (dark background, GSM8K and MATH-500).

    python results/plot_ext1_slides.py

Writes to results/figures/:
- ext1_chunkend_slide.png: accuracy vs. tokens saved, chunk probe vs. token probe stopping only at
  chunk ends (results/probe_linear, results/ext1/token_chunkend), with fixed budgets.
- ext1_consecutive_slide.png: tokens saved at the dev-picked tau vs. m (stop after m scores in a row
  >= tau), from results/ext1/token_m{m} (latest written answer) and, when present,
  results/ext1/token_forced_m{m} (forced answers). Dotted lines: chunk probe and chunk-end token probe.
"""
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = [("gsm8k_test", "GSM8K"), ("math500_test", "MATH-500")]
LIME, CYAN, PURPLE, ORANGE, GRAY = "#d4f57a", "#5ad1ff", "#b58cff", "#ff9f5a", "#9a9a9a"
MS = [1, 2, 3, 4, 6, 8]


def load(rel):
    path = os.path.join(HERE, rel, "summary.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def at_best(s, name):
    """(accuracy %, tokens saved %) at the dev-picked tau."""
    row = s["test"][name][str(s["best_tau"])]
    return 100 * row["accuracy"], 100 * row["token_reduction"]


def style():
    plt.style.use("dark_background")
    plt.rcParams.update({"font.size": 15, "axes.facecolor": "black", "figure.facecolor": "black"})


def finish(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=18, pad=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def chunkend():
    style()
    lines = [("probe_linear", "chunk probe", LIME, "o"),
             ("ext1/token_chunkend", "token probe, chunk-end stops", CYAN, "v")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    for ax, (name, title) in zip(axes, SETS):
        for folder, label, color, marker in lines:
            s = load(folder)
            test = s["test"][name]
            taus = sorted((k for k in test if re.fullmatch(r"[0-9.]+", k)), key=float)
            ax.plot([100 * test[t]["token_reduction"] for t in taus], [100 * test[t]["accuracy"] for t in taus],
                    marker=marker, color=color, label=label, ms=7, lw=2.2)
            acc, red = at_best(s, name)
            ax.scatter(red, acc, s=260, facecolors="none", edgecolors=color, linewidths=2.2, zorder=5)
        budgets = []
        for n in (1024, 2048, 4096, 8192):
            path = os.path.join(HERE, "simple", f"budget{n}_{name}.metrics.json")
            if os.path.exists(path):
                with open(path) as f:
                    budgets.append((n, json.load(f)))
        if budgets:
            ax.plot([100 * m["token_reduction"] for _, m in budgets], [100 * m["accuracy"] for _, m in budgets],
                    "--^", color=GRAY, label="token budget N", ms=7, lw=1.8)
            for n, m in budgets:
                ax.annotate(f"{n:,}", (100 * m["token_reduction"], 100 * m["accuracy"]), fontsize=12,
                            textcoords="offset points", xytext=(6, -14), color=GRAY)
        full = os.path.join(HERE, "simple", f"full_{name}.metrics.json")
        if os.path.exists(full):
            with open(full) as f:
                acc = 100 * json.load(f)["accuracy"]
            ax.axhline(acc, color="#666666", ls=":", lw=1.2)
            ax.scatter(0, acc, color="white", marker="*", s=220, zorder=6, label="full reasoning")
        finish(ax, title, "tokens saved (%)", "accuracy (%)")
    axes[0].legend(fontsize=12, loc="lower left", frameon=False)
    fig.tight_layout()
    save(fig, "ext1_chunkend_slide.png")


def consecutive():
    style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    # Latest-answer labels go below their points, forced-answer labels above, so they never overlap.
    series = [("ext1/token_m{}", "stop anywhere, latest answer", PURPLE, "P", -12, "top"),
              ("ext1/token_forced_m{}", "stop anywhere, forced answer", ORANGE, "X", 10, "bottom")]
    for ax, (name, title) in zip(axes, SETS):
        for pattern, label, color, marker, dy, va in series:
            pts = [(m, at_best(s, name)) for m in MS if (s := load(pattern.format(m)))]
            if not pts:
                continue
            ax.plot([m for m, _ in pts], [red for _, (_, red) in pts], marker=marker, color=color, label=label,
                    ms=9, lw=2.2)
            for m, (acc, red) in pts:
                ax.annotate(f"{acc:.1f}%", (m, red), fontsize=11, color="#cccccc", ha="center", va=va,
                            textcoords="offset points", xytext=(0, dy))
        # Chunk probe label below its line, chunk-end token probe above, so they never overlap.
        for folder, label, color, dy, va in [("probe_linear", "chunk probe", LIME, -6, "top"),
                                             ("ext1/token_chunkend", "token probe, chunk-end stops", CYAN, 6,
                                              "bottom")]:
            acc, red = at_best(load(folder), name)
            ax.axhline(red, color=color, ls=":", lw=1.8)
            ax.annotate(f"{label} ({acc:.1f}%)", (MS[-1], red), fontsize=12, color=color, ha="right", va=va,
                        textcoords="offset points", xytext=(0, dy))
        ax.set_xticks(MS)
        ax.set_ylim(0, 65)
        finish(ax, title, "m (scores in a row >= tau)", "tokens saved (%)")
    axes[0].legend(fontsize=12, loc="lower left", frameon=False)
    fig.tight_layout()
    save(fig, "ext1_consecutive_slide.png")


def save(fig, name):
    out = os.path.join(HERE, "figures", name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    chunkend()
    consecutive()
