"""
Print the Extension 1 diagnostics (scripts/run_ext1_diagnostics.sh) as a markdown table:
accuracy / token reduction at the dev-picked tau on each test set.

    python results/ext1_table.py [--dir results/ext1]
"""
import argparse
import json
import os

ROWS = [
    ("chunk_chunkend", "chunk ends", "chunk ends", "1"),
    ("chunk_m1", "chunk ends", "anywhere", "1"),
    ("chunk_m3", "chunk ends", "anywhere", "3"),
    ("token_chunkend", "all positions", "chunk ends", "1"),
    ("token_m1", "all positions", "anywhere", "1"),
    ("token_m2", "all positions", "anywhere", "2"),
    ("token_m3", "all positions", "anywhere", "3"),
    ("token_m4", "all positions", "anywhere", "4"),
    ("token_m6", "all positions", "anywhere", "6"),
    ("token_m8", "all positions", "anywhere", "8"),
]
SETS = [("gsm8k_test", "GSM8K"), ("math500_test", "MATH-500"), ("aime2024_test", "AIME 2024")]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "ext1"))
    args = p.parse_args()
    head = ["trained on", "stops at", "m", "tau", "dev"] + [title for _, title in SETS]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for folder, train_on, stop_at, m in ROWS:
        path = os.path.join(args.dir, folder, "summary.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            s = json.load(f)
        tau = str(s["best_tau"])
        dev = s["dev"][tau]
        cells = [train_on, stop_at, m, tau, f"{100 * dev['accuracy']:.1f}%, {100 * dev['token_reduction']:.0f}%"]
        for name, _ in SETS:
            r = s["test"].get(name, {}).get(tau)
            cells.append(f"{100 * r['accuracy']:.1f}%, {100 * r['token_reduction']:.1f}%" if r else "")
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
