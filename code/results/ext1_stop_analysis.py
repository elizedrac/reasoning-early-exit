"""
Error analysis for Extension 1: where does the token probe stop, and why are its stops wrong?

Loads the token probe trained by scripts/run_ext1_diagnostics.sh (results/ext1/token_m1/probe.pt)
and, at each given tau, sorts every test trace's stop (stop anywhere, m = 1, no --force) into:
  - none: the probe never fires, full reasoning
  - chunk end: the answer is that chunk's own answer
  - mid-chunk, answered: a stop after an earlier chunk's answer, which is returned
  - mid-chunk, no answer: a stop before any answer is written, scored as wrong
It prints how often each happens, the accuracy of each, and the number of scored positions per
trace (positions where the probe can fire) under each stopping rule.

    python results/ext1_stop_analysis.py --data <cis530 folder> [--tau 0.7 0.95] [--out results/ext1/stop_analysis.json]
"""
import argparse
import importlib.util
import json
import os
import statistics

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("token_probe", os.path.join(ROOT, "extensions", "token-probe.py"))
tp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tp)
strong = tp.strong
from score import is_correct  # noqa: E402  (eval/ is on sys.path once token-probe.py is loaded)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--probe", default=os.path.join(ROOT, "results", "ext1", "token_m1", "probe.pt"))
    p.add_argument("--test", nargs="+", default=["gsm8k_test", "math500_test"])
    p.add_argument("--tau", type=float, nargs="+", default=[0.7, 0.95])
    p.add_argument("--out", default=os.path.join(ROOT, "results", "ext1", "stop_analysis.json"))
    args = p.parse_args()

    import torch
    saved = torch.load(args.probe, weights_only=False)
    probe = strong.linear_probe(len(saved["mean"]))
    probe.load_state_dict(saved["state_dict"])

    out = {}
    for name in args.test:
        X, _, keys, ends, _, _ = tp.load_split(args.data, [name], saved["mean"], saved["std"])
        scores = {key: float(s) for key, s in zip(keys, strong.predict(probe, X))}
        del X
        traces = strong.load_labeled(os.path.join(args.data, "labeled", f"{name}.jsonl"))
        golds = tp.gold_answers(traces)
        per_trace = {}
        for key in keys:
            per_trace.setdefault(key[0], [0, 0])
            per_trace[key[0]][0] += 1
            per_trace[key[0]][1] += key in ends
        n_any = [v[0] for v in per_trace.values()]
        n_end = [v[1] for v in per_trace.values()]
        out[name] = {"positions_per_trace": {"anywhere_median": statistics.median(n_any),
                                             "chunk_ends_median": statistics.median(n_end)}, "by_tau": {}}
        print(f"\n{name}: median scored positions per trace: anywhere {statistics.median(n_any)}, "
              f"chunk ends {statistics.median(n_end)}")
        for tau in args.tau:
            stops = tp.stop_positions(traces, scores, tau, 1, ends)
            preds = {x["id"]: x for x in tp.answers_at_stops(traces, stops, scores, tau)}
            groups = {}
            for t in traces:
                stop = stops[t["id"]]
                pred = preds[t["id"]]
                if stop is None:
                    kind = "none"
                elif stop[2]:
                    kind = "chunk end"
                elif pred["answer"] is None:
                    kind = "mid-chunk, no answer"
                else:
                    kind = "mid-chunk, answered"
                ok = float(pred["answer"] is not None and is_correct(str(pred["answer"]), golds[t["id"]]) is True)
                groups.setdefault(kind, []).append((ok, pred["tokens_used"], t["num_tokens"]))
            rows = {}
            print(f"  tau {tau}")
            for kind in ["none", "chunk end", "mid-chunk, answered", "mid-chunk, no answer"]:
                g = groups.get(kind, [])
                if not g:
                    continue
                acc = sum(o for o, _, _ in g) / len(g)
                saved_frac = 1 - sum(u for _, u, _ in g) / sum(f for _, _, f in g)
                rows[kind] = {"share": len(g) / len(traces), "accuracy": acc, "token_reduction": saved_frac}
                print(f"    {kind:<22} {len(g) / len(traces):6.1%} of traces, acc {acc:6.1%}, "
                      f"reduction {saved_frac:6.1%}")
            out[name]["by_tau"][str(tau)] = rows
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
