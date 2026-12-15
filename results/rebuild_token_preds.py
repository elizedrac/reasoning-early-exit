"""
Rebuild per-question test predictions for two Extension 1 runs that only have summary.json here
(they were run on another machine; no probe.pt and no per-question files):

    results/ext1/token_chunkend  token probe, stop only at chunk ends (--stop-at chunk-ends), tau 0.7
    results/ext1/token_m1        token probe, stop anywhere, unforced, --consecutive 1, tau 0.95

Both are rebuilt from the per-position scores saved in results/ext1/token_forced_m1/ (a probe
trained with the same config and data, but a different training run: dev loss 0.48626 vs
0.48684, so not bit-identical). Per-position scores do not depend on tau or on forcing, so any
token_forced_m1 file gives them; the script checks that the tau 0.7 and tau 0.95 files agree.

The (id, k, token) key of each score comes from the hidden_tokens/ shard metadata (read on CPU;
no model is run and nothing is trained). Scores are matched to keys in token order, as
token-probe.py's answers_at_stops writes them, and the file's chunk_labels are checked against
token-probe.py's written_answer_labels. Then the stopping rules are token-probe.py's own:
    chunk-end: strong.simulate_early_exit on the chunk-end scores (first chunk end >= tau)
    m1:        stop_positions (first position >= tau) + answers_at_stops without --force
               (mid-chunk stop -> latest answer from a chunk with end_token <= stop, else None)

Writes, next to each summary.json (new files only, summary.json is not touched):
    token_probe_<set>_tau<tau>.jsonl          one row per question, plus a "gold" field
    token_probe_<set>_tau<tau>.jsonl.metrics.json   eval/score.py's metrics for that file

Run (from the repo root, CPU only):
    .venv/bin/python results/rebuild_token_preds.py
"""
import glob
import importlib.util
import json
import os
import sys

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "eval"))
from score import gold_answers, score  # noqa: E402

DATA = os.path.expanduser("~/Library/CloudStorage/GoogleDrive-elizedrac@gmail.com/My Drive/cis530")
SETS = ["gsm8k_test", "math500_test", "aime2024_test"]
SRC = os.path.join(ROOT, "results/ext1/token_forced_m1")
CHUNKEND_DIR, CHUNKEND_TAU = os.path.join(ROOT, "results/ext1/token_chunkend"), 0.7
M1_DIR, M1_TAU = os.path.join(ROOT, "results/ext1/token_m1"), 0.95


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


tp = load_module("token_probe", "extensions/token-probe.py")
strong = tp.strong


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def shard_keys(name):
    """(id, k, token) keys and chunk-end set of one hidden_tokens split (same rule as load_hidden_tokens)."""
    keys = []
    for path in sorted(glob.glob(os.path.join(DATA, "hidden_tokens", name, "shard_*.pt"))):
        d = torch.load(path, weights_only=False, mmap=True)
        if len(d["X"]) == 0:
            continue
        keys += list(zip(d["meta"]["id"], d["meta"]["k"], d["meta"]["token"]))
    max_token = {}
    for tid, k, token in keys:
        max_token[(tid, k)] = max(token, max_token.get((tid, k), token))
    ends = {key for key in keys if key[2] == max_token[(key[0], key[1])]}
    return keys, ends


def saved_scores(name, keys):
    """{(id, k, token): score} from token_forced_m1's per-position probe_scores."""
    a = {r["id"]: r for r in load_jsonl(os.path.join(SRC, f"token_probe_{name}_tau0.7.jsonl"))}
    b = {r["id"]: r for r in load_jsonl(os.path.join(SRC, f"token_probe_{name}_tau0.95.jsonl"))}
    by_id = {}
    for key in keys:
        by_id.setdefault(key[0], []).append(key)
    scores, file_labels = {}, {}
    for tid, ks in by_id.items():
        ks.sort(key=lambda x: (x[2], x[1]))
        r = a[tid]
        assert r["probe_scores"] == b[tid]["probe_scores"], tid
        assert len(ks) == len(r["probe_scores"]), (tid, len(ks), len(r["probe_scores"]))
        for key, s, y in zip(ks, r["probe_scores"], r["chunk_labels"]):
            scores[key], file_labels[key] = s, y
    return scores, file_labels


def write(out_dir, name, tau, preds, golds):
    path = os.path.join(out_dir, f"token_probe_{name}_tau{tau}.jsonl")
    assert not os.path.exists(path), f"{path} exists; not overwriting"
    with open(path, "w") as f:
        f.writelines(json.dumps({**p, "gold": golds[p["id"]]}) + "\n" for p in preds)
    m = score(preds, golds)
    with open(path + ".metrics.json", "w") as f:
        json.dump(m, f, indent=2)
    return path, m


def main():
    ref_ce = json.load(open(os.path.join(CHUNKEND_DIR, "summary.json")))["test"]
    ref_m1 = json.load(open(os.path.join(M1_DIR, "summary.json")))["test"]
    for name in SETS:
        traces = strong.load_labeled(os.path.join(DATA, "labeled", f"{name}.jsonl"))
        golds = gold_answers(traces)
        keys, ends = shard_keys(name)
        scores, file_labels = saved_scores(name, keys)
        labels = dict(zip(keys, tp.written_answer_labels(traces, keys, ends)))
        assert all(labels[k] == file_labels[k] for k in keys), f"{name}: chunk_labels differ"

        ce = strong.simulate_early_exit(traces, tp.chunk_end_scores(scores, ends), CHUNKEND_TAU)
        path, m = write(CHUNKEND_DIR, name, CHUNKEND_TAU, ce, golds)
        r = ref_ce[name][str(CHUNKEND_TAU)]
        print(f"{path}\n  rebuilt acc {m['accuracy']:.4f} red {m['token_reduction']:.4f} | "
              f"reported acc {r['accuracy']:.4f} red {r['token_reduction']:.4f}")

        stops = tp.stop_positions(traces, scores, M1_TAU, 1, ends)
        m1 = tp.answers_at_stops(traces, stops, scores, M1_TAU, None, labels)
        path, m = write(M1_DIR, name, M1_TAU, m1, golds)
        r = ref_m1[name][str(M1_TAU)]
        print(f"{path}\n  rebuilt acc {m['accuracy']:.4f} red {m['token_reduction']:.4f} | "
              f"reported acc {r['accuracy']:.4f} red {r['token_reduction']:.4f}")


if __name__ == "__main__":
    main()
