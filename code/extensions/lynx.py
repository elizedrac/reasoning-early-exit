"""
LYNX-style early exit (Akgül et al. 2025, arXiv 2512.05325) on our traces, stage 1.

LYNX reads the hidden state at reflection cues ("hmm", "wait", "alternatively"), trains an MLP to
predict whether an answer forced at that cue is correct, and exits at the first cue whose score
passes a split-conformal threshold. What this script keeps and changes:

- Positions: our chunk ends. Our chunks are split at the same cues (plus "Let me check/verify/
  double-check"), and a chunk end is the token just before the cue that starts the next piece.
  Only cues right after a stated answer are chunk ends (about 30% to 50% of cues); LYNX also
  exits at cues with no answer written yet. That needs new hidden states and labels (stage 2).
- Labels: the chunk's own answer (our written-answer label), not an answer forced at the cue.
- Features: our last layer only (LYNX concatenates two middle layers and the last).
- Probe: LYNX's MLP (hidden sizes 256 and 64, GELU, Adam lr 1e-3, weight decay 1e-4, class-
  balanced BCE), early-stopped on 10% of train questions, trained on chunk-end rows. Our own probes
  can be added with --our-probes (probe.pt files from scripts/run_ext1_diagnostics.sh).
- Threshold, two versions (delta = 1 - c, dev as the calibration set, finite-sample rank
  ceil((n + 1)(1 - delta)) as in the LYNX code's conformal_quantile):
  * "paper": Eq. 10-12 as printed. q_pos is the (1 - delta) quantile of 1 - p over correct cues;
    exit iff 1 - p <= q_pos. This guarantees a correct cue passes with probability >= c, so a
    higher c gives a LOWER threshold and more exits, the opposite of the paper's text and Table 2.
  * "code": lynx/calibrate_conformal.py + utils.predictive_set_binary in the LYNX repo. Exit iff
    the conformal set is {1}: 1 - p <= q_pos AND p > q_neg, q_neg the (1 - delta) quantile of p
    over incorrect cues. The q_neg term usually binds, so higher c is stricter (Table 2's
    direction): an incorrect cue passes with probability <= delta.
  Neither bounds how often an exit is wrong, so we report that on test as well.
- Exit: the strong baseline's simulate_early_exit (first chunk end with p >= tau; that chunk's
  answer; tokens = its end_token). We report our dev-accuracy rule for the same probe beside it.

    python extensions/lynx.py --data <cis530 folder> --out results/lynx/summary.json \
        [--our-probes results/ext1/token_m1/probe.pt results/ext1/chunk_chunkend/probe.pt]
"""
import argparse
import importlib.util
import json
import math
import os
import sys

import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("token_probe", os.path.join(ROOT, "extensions", "token-probe.py"))
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)
strong = tp.strong
sys.path.insert(0, os.path.join(ROOT, "eval"))
from score import probe_metrics  # noqa: E402

CONFIDENCES = [0.97, 0.95, 0.9, 0.8, 0.7]  # LYNX Table 2
GRID = np.round(np.arange(0.3, 0.996, 0.025), 3)  # test curve


def lynx_probe(dim):
    """Appendix B: two-layer MLP, hidden sizes [256, 64], GELU."""
    return nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))


def conformal_quantile(scores, delta):
    """LYNX's utils.conformal_quantile: the ceil((n+1)(1-delta))-th smallest score."""
    s = np.sort(np.asarray(scores))
    n = len(s)
    k = max(1, min(math.ceil((n + 1) * (1 - delta)), n))
    return float(s[k - 1])


def conformal_tau(p_cal, y_cal, confidence, rule):
    """Probability threshold tau (exit iff p >= tau) for confidence c, delta = 1 - c."""
    p_cal, y_cal = np.asarray(p_cal), np.asarray(y_cal)
    delta = 1 - confidence
    tau_pos = 1 - conformal_quantile(1 - p_cal[y_cal == 1], delta)  # 1 - p <= q_pos
    if rule == "paper":
        return tau_pos
    q_neg = conformal_quantile(p_cal[y_cal == 0], delta)  # label 0 excluded iff p > q_neg
    return float(max(tau_pos, np.nextafter(q_neg, 1.0)))


def chunk_scores(probe, X, keys):
    return {(i, k): float(p) for (i, k, _), p in zip(keys, strong.predict(probe, X))}


def evaluate(traces, scores, tau, golds):
    return tp.score(strong.simulate_early_exit(traces, scores, tau), golds)


def exit_stats(traces, scores, tau):
    """On test: share of correct chunks that pass tau (what LYNX guarantees), and share of exits
    whose answer is correct (what a user cares about)."""
    passed_pos = n_pos = exits = good_exits = 0
    for t in traces:
        stopped = False
        for c in t["chunks"]:
            s = scores.get((t["id"], c["k"]))
            if s is None:
                continue
            if c["correct"] is True:
                n_pos += 1
                passed_pos += s >= tau
            if not stopped and s >= tau:
                stopped = True
                exits += 1
                good_exits += c["correct"] is True
    return {"recall_of_correct_chunks": passed_pos / max(n_pos, 1),
            "exit_precision": good_exits / exits if exits else None, "exit_rate": exits / len(traces)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True)
    p.add_argument("--train", nargs="+", default=["gsm8k_train", "math_train"])
    p.add_argument("--dev", nargs="+", default=["gsm8k_dev", "math_dev"])
    p.add_argument("--test", nargs="+", default=["gsm8k_test", "math500_test", "aime2024_test"])
    p.add_argument("--confidence", type=float, nargs="+", default=CONFIDENCES)
    p.add_argument("--our-probes", nargs="*", default=[], help="probe.pt files saved by token-probe.py")
    p.add_argument("--max-drop", type=float, default=0.01, help="for our dev-accuracy rule")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    # LYNX probe: chunk-end rows of train, standardized with their own mean and std.
    X_tr, y_tr, keys_tr, _, mean, std = tp.load_split(args.data, args.train, only_ends=True)
    ids = sorted({k[0] for k in keys_tr})
    rng = np.random.default_rng(args.seed)
    val_ids = set(rng.choice(ids, size=len(ids) // 10, replace=False).tolist())
    val = torch.tensor([k[0] in val_ids for k in keys_tr])
    print(f"LYNX probe: {int((~val).sum())} train / {int(val.sum())} validation chunk ends "
          f"({y_tr.mean():.1%} correct)", flush=True)
    lynx = lynx_probe(X_tr.shape[1])
    # alpha = 1 is LYNX's class balancing: w1 / w0 = n0 / n1.
    lynx, hist = strong.train_probe(lynx, X_tr[~val], y_tr[~val], X_tr[val], y_tr[val], alpha=1.0, lr=1e-3,
                                    weight_decay=1e-4, seed=args.seed)
    print(f"trained {len(hist)} epochs, best validation loss {min(hist):.4f}", flush=True)
    del X_tr, y_tr

    probes = {"LYNX MLP (chunk ends)": (lynx, mean, std)}
    for path in args.our_probes:
        saved = torch.load(path, weights_only=False)
        pr = (strong.linear_probe(len(saved["mean"])) if saved["probe"] == "linear"
              else strong.mlp_probe(len(saved["mean"]), saved["config"]["hidden"]))
        pr.load_state_dict(saved["state_dict"])
        probes[f"ours {saved['probe']} (trained on {saved['train_on']})"] = (pr, saved["mean"], saved["std"])

    def load_ends(names):
        """Raw chunk-end rows (unstandardized), so each probe can apply its own mean and std."""
        X, y, keys, ends, _, _ = tp.load_split(args.data, names, torch.zeros(1), torch.ones(1), only_ends=True)
        traces = sum((strong.load_labeled(os.path.join(args.data, "labeled", f"{n}.jsonl")) for n in names), [])
        return X, y, keys, traces

    X_dev, y_dev, keys_dev, dev_traces = load_ends(args.dev)
    dev_golds = tp.gold_answers(dev_traces)
    dev_full = strong.full_accuracy(dev_traces, dev_golds)
    tests = {n: load_ends([n]) for n in args.test}

    summary = {"args": vars(args), "lynx_epochs": len(hist), "dev_full_accuracy": dev_full, "probes": {}}
    for name, (pr, mu, sd) in probes.items():
        p_dev = strong.predict(pr, (X_dev - mu) / sd)
        dev_scores = {(i, k): float(s) for (i, k, _), s in zip(keys_dev, p_dev)}
        rules = {f"{rule} c={c}": conformal_tau(p_dev, y_dev.numpy(), c, rule)
                 for rule in ("code", "paper") for c in args.confidence}
        dev_rows = {tau: evaluate(dev_traces, dev_scores, tau, dev_golds) for tau in strong.TAUS}
        rules["our dev rule"] = tp.pick_tau(dev_rows, dev_full, args.max_drop)
        print(f"\n{name}: dev AUC {probe_metrics(p_dev, y_dev.numpy())['roc_auc']:.3f}")
        out = {"rules": {}}
        test_scores = {}
        for tname, (X, y, keys, traces) in tests.items():
            test_scores[tname] = ({(i, k): float(s) for (i, k, _), s in zip(keys, strong.predict(pr, (X - mu) / sd))},
                                  traces, tp.gold_answers(traces))
        for rule, tau in rules.items():
            row = {"tau": tau, "dev": {k: evaluate(dev_traces, dev_scores, tau, dev_golds)[k]
                                       for k in ("accuracy", "token_reduction")}, "test": {}}
            cells = []
            for tname, (scores, traces, golds) in test_scores.items():
                m = evaluate(traces, scores, tau, golds)
                row["test"][tname] = {"accuracy": m["accuracy"], "token_reduction": m["token_reduction"],
                                      "full_accuracy": strong.full_accuracy(traces, golds),
                                      **exit_stats(traces, scores, tau)}
                cells.append(f"{tname.split('_')[0]} {100 * m['accuracy']:.1f}%/{100 * m['token_reduction']:.0f}%")
            out["rules"][rule] = row
            print(f"  {rule:<16} tau {tau:.3f}  " + "  ".join(cells), flush=True)
        # Whole test curve, to compare probes apart from how tau is chosen. "Oracle" = the largest
        # test saving within 1 point of full reasoning: descriptive only, tau is picked on test.
        out["curve"] = {}
        for tname, (scores, traces, golds) in test_scores.items():
            full = strong.full_accuracy(traces, golds)
            curve = [{"tau": float(tau), **{k: v for k, v in evaluate(traces, scores, float(tau), golds).items()
                                            if k in ("accuracy", "token_reduction")}} for tau in GRID]
            ok = [r for r in curve if r["accuracy"] >= full - 0.01]
            best = max(ok, key=lambda r: r["token_reduction"]) if ok else None
            out["curve"][tname] = {"points": curve, "oracle_within_1pt": best}
            if best:
                print(f"  oracle {tname:<14} tau {best['tau']:.3f}  {100 * best['accuracy']:.1f}% / "
                      f"{100 * best['token_reduction']:.1f}%", flush=True)
        summary["probes"][name] = out
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
