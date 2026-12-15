"""
Early exit using a probe on hidden states saved every 8 tokens.

Trains the linear or MLP probe from baselines/strong-baseline.py on the rows written by
scripts/extract_hidden.py --every 8. Each row is labeled by the answer already written at that
position (see written_answer_labels), not by its chunk's future answer. For each
trace, stop at the first saved position with score >= tau. --consecutive m means the last m
saved positions (8 tokens apart) are all >= tau. If none are, use the full trace.

The answer is the chunk's extracted answer when the stop is a chunk end. A mid-chunk stop has
no extracted answer: --force decodes one there (MLX or vLLM); without it, the answer is the
latest one whose chunk already ended, or None. tau is picked on dev as the value with the
largest token reduction whose accuracy is within --max-drop of full reasoning. Writes one
predictions file per tau for eval/score.py, plus summary.json and probe.pt.

Diagnostics: --train-on chunk-ends trains on chunk-end rows only (the strong baseline's data);
--stop-at chunk-ends stops only at chunk ends, with the strong baseline's simulate_early_exit;
--load-probe reuses a probe.pt so several stopping rules share one trained probe.

    python extensions/token-probe.py --data <cis530 folder> --probe linear --out-dir results/token_probe
    python extensions/token-probe.py --data <cis530 folder> --probe linear --force --backend mlx \
        --out-dir results/token_probe_forced
"""
import argparse
import glob
import importlib.util
import itertools
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "eval"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from score import gold_answers, probe_metrics, score  # noqa: E402


def load_module(name, path):
    """The baseline files have hyphens in their names, so they can't be imported normally."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Reused as-is: linear_probe, mlp_probe, train_probe, predict, load_labeled, GRID, TAUS.
strong = load_module("strong_baseline", "baselines/strong-baseline.py")
# Reused as-is: load_backend, force_answers.
simple = load_module("simple_baseline", "baselines/simple-baseline.py")


def load_hidden_tokens(shard_dir, layer=-1):
    """Load one hidden_tokens directory.

    Returns X [n, dim] float32 at `layer`, labels y, keys (id, k, token), and the set of those
    keys that are chunk ends. The chunk end is the last saved token for that (id, k). On the
    last chunk this can be earlier than meta["end_token"].
    """
    xs, labels, keys = [], [], []
    for path in sorted(glob.glob(os.path.join(shard_dir, "shard_*.pt"))):
        d = torch.load(path, weights_only=False)
        if len(d["X"]) == 0:
            continue
        if "token" not in d["meta"]:
            raise SystemExit(f"{path} has no meta['token']; it is a chunk-end shard, not hidden_tokens/")
        xs.append(d["X"][:, layer].float())
        labels += list(d["meta"]["label"])
        keys += list(zip(d["meta"]["id"], d["meta"]["k"], d["meta"]["token"]))
        if len(keys) != sum(x.shape[0] for x in xs) or len(labels) != len(keys):
            raise SystemExit(f"{path} meta length does not match X")
    assert xs, f"no hidden states in {shard_dir}"
    max_token = {}
    for tid, k, token in keys:
        prev = max_token.get((tid, k))
        if prev is None or token > prev:
            max_token[(tid, k)] = token
    ends = {key for key in keys if key[2] == max_token[(key[0], key[1])]}
    return torch.cat(xs), torch.tensor(labels, dtype=torch.float32), keys, ends


def written_answer_labels(traces, keys, ends):
    """Label each position by whether the answer already written there is correct.

    The shards store each row's chunk label, but mid-chunk that chunk's answer has not been
    written yet, so a probe trained on it learns to fire before any answer exists. Instead:
    - chunk end: that chunk's own answer (correct -> 1, else 0)
    - mid-chunk: the latest answer whose chunk ended by that token, i.e. what answers_at_stops
      returns without --force (correct -> 1, else 0)
    - no answer written yet, or an unjudged one (correct is None): 0, since it is scored as wrong.
    """
    chunks_by_id = {t["id"]: sorted(t["chunks"], key=lambda c: c["k"]) for t in traces}
    labels = []
    for key in keys:
        tid, k, token = key
        chunks = chunks_by_id[tid]
        if key in ends:
            c = next(c for c in chunks if c["k"] == k)
            labels.append(int(c["correct"] is True))
            continue
        written = None
        for c in chunks:
            if c.get("answer") is not None and c.get("end_token") and c["end_token"] <= token:
                written = c
        labels.append(int(written is not None and written["correct"] is True))
    return labels


def load_split(data, names, mean=None, std=None, only_ends=False):
    """Same as strong.load_split, reading hidden_tokens/ through load_hidden_tokens.

    Labels come from written_answer_labels (the labeled/ files), not the shards' chunk labels.
    only_ends keeps only chunk-end rows (--train-on chunk-ends). Returns standardized X, y, keys,
    the chunk-end key set, and the train mean and std. Standardizes in place and frees each
    split's tensor once concatenated, so peak memory is about twice the train set, not three times.
    """
    Xs, keys, ends = [], [], set()
    for n in names:
        X, _, part_keys, part_ends = load_hidden_tokens(os.path.join(data, "hidden_tokens", n))
        if only_ends:
            idx = [i for i, key in enumerate(part_keys) if key in part_ends]
            X, part_keys = X[idx], [part_keys[i] for i in idx]
        Xs.append(X)
        keys.extend(part_keys)
        ends |= part_ends
        del X
    X = torch.cat(Xs) if len(Xs) > 1 else Xs[0]
    del Xs
    traces = sum((strong.load_labeled(os.path.join(data, "labeled", f"{n}.jsonl")) for n in names), [])
    y = torch.tensor(written_answer_labels(traces, keys, ends), dtype=torch.float32)
    # Train mean and std, computed once and reused for dev and test. Same rule as the chunk probe.
    if mean is None:
        mean, std = X.mean(0), X.std(0) + 1e-6
    X.sub_(mean).div_(std)
    return X, y, keys, ends, mean, std


def chunk_end_scores(scores, ends):
    """{(id, k): score} at chunk ends only, the input strong.simulate_early_exit expects."""
    return {(i, k): s for (i, k, tok), s in scores.items() if (i, k, tok) in ends}


def stop_positions(traces, scores, tau, consecutive=1, chunk_ends=None):
    """First stop in each trace.

    `scores` maps (id, k, token) to a probability. Positions are read in token order. The stop is
    the first position where the last `consecutive` scores are all >= tau. `consecutive` counts
    saved rows, which are 8 tokens apart. `chunk_ends` is the set from load_hidden_tokens.
    Returns {id: (token, k, is_chunk_end)}, or None when no position qualifies.
    """
    if consecutive < 1:
        raise ValueError("consecutive must be >= 1")
    chunk_ends = chunk_ends or set()
    by_id = {}
    for (tid, k, token), prob in scores.items():
        by_id.setdefault(tid, []).append((token, k, float(prob)))
    for rows in by_id.values():
        rows.sort()
    out = {}
    for t in traces:
        rows = by_id.get(t["id"], [])
        stop = None
        for i in range(len(rows)):
            if i + 1 < consecutive:
                continue
            window = rows[i + 1 - consecutive:i + 1]
            if all(prob >= tau for _, _, prob in window):
                token, k, _ = rows[i]
                stop = (token, k, (t["id"], k, token) in chunk_ends)
                break
        out[t["id"]] = stop
    return out


def answers_at_stops(traces, stops, scores, tau, forced=None, labels=None):
    """Answer and tokens_used for each trace.

    - no stop: full reasoning (strong.simulate_early_exit's fallback)
    - stop at a chunk end: that chunk's answer
    - stop mid-chunk: forced[(id, token)] when forced is a dict, else the latest answer whose
      chunk ends by that token (simple.fixed_budget without --force). None if none, scored as wrong.

    tokens_used is the stop token. A forced decode (at most 32 tokens) is not added, matching
    fixed_budget. probe_scores / chunk_labels cover every saved position, in token order;
    chunk_labels are the training labels (labels: {(id, k, token): label}), so score.py's probe
    metrics match what the probe was trained on.
    """
    by_id = {}
    for (tid, k, token), prob in scores.items():
        by_id.setdefault(tid, []).append((token, k, float(prob)))
    for rows in by_id.values():
        rows.sort()
    rule = f"token_tau{tau}" + ("_forced" if forced is not None else "")
    preds = []
    for t in traces:
        chunks = {c["k"]: c for c in t["chunks"]}
        rows = by_id.get(t["id"], [])
        probe_scores = [prob for _, _, prob in rows]
        chunk_labels = [labels.get((t["id"], k, token)) if labels else None for token, k, _ in rows]
        stop = stops.get(t["id"])
        if stop is None:
            answer = t["forced_answer"] if t["truncated"] else t["final_answer"]
            used = t["num_tokens"]
        else:
            token, k, is_end = stop
            used = token
            if is_end:
                answer = chunks[k]["answer"] if k in chunks else None
            elif forced is not None:
                answer = forced.get((t["id"], token))
            else:
                # Latest chunk that has already ended by this token. The current chunk's own
                # answer is not included: its end_token is still ahead of the stop.
                answer = None
                for c in t["chunks"]:
                    if c.get("answer") is not None and c.get("end_token") and c["end_token"] <= token:
                        answer = c["answer"]
        preds.append({"id": t["id"], "dataset": t["dataset"], "rule": rule, "answer": answer,
                      "tokens_used": used, "full_tokens": t["num_tokens"],
                      "probe_scores": probe_scores, "chunk_labels": chunk_labels})
    return preds


def _load_answer_cache(path):
    if not path or not os.path.exists(path):
        return {}
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for key, ans in raw.items():
        tid, token = key.rsplit(":", 1)
        out[(tid, int(token))] = ans
    return out


def _save_answer_cache(path, answers):
    payload = {f"{tid}:{token}": ans for (tid, token), ans in sorted(answers.items())}
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def force_at_stops(backend, traces, stops, cache_path):
    """Pass 2 (needs the model). Force an answer at every mid-chunk stop.

    `stops` is one {id: (token, k, is_chunk_end)} dict, or a list of them (one per tau).
    Cuts differ per trace and per tau, so this passes a list of cut points to
    simple.force_answers and batches them together. Chunk-end stops are skipped.
    Answers are cached in cache_path as {"<id>:<token>": answer} and reused across taus
    and reruns. Returns {(id, token): answer} for every mid-chunk stop it was given.
    """
    cached = _load_answer_cache(cache_path)
    by_id = {t["id"]: t for t in traces}
    stop_dicts = stops if isinstance(stops, list) else [stops]
    wanted, jobs, seen = set(), [], set()
    for stop_dict in stop_dicts:
        for tid, stop in stop_dict.items():
            if not stop or stop[2]:
                continue
            pair = (tid, stop[0])
            wanted.add(pair)
            if pair in cached or pair in seen:
                continue
            if tid not in by_id:
                raise KeyError(f"no trace for stop {tid}")
            seen.add(pair)
            jobs.append((by_id[tid], stop[0]))
    if jobs:
        if backend is None:
            raise RuntimeError("mid-chunk stops have no cached answer; load a backend before force_at_stops")
        missing = [t["id"] for t, _ in jobs if not t.get("token_ids")]
        if missing:
            raise RuntimeError(f"{len(missing)} traces have no token_ids, e.g. {missing[:3]}")
        print(f"forcing {len(jobs)} mid-chunk answers", flush=True)
        generated = simple.force_answers(backend, [t for t, _ in jobs], [n for _, n in jobs])
        cached.update(generated)
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        _save_answer_cache(cache_path, cached)
    return {pair: cached.get(pair) for pair in wanted}


def pick_tau(dev_results, full_acc, max_drop):
    """Largest dev token reduction with accuracy >= full_acc - max_drop.

    Same rule as strong-baseline.py, including its fallback: if no tau qualifies, use the
    largest tau.
    """
    ok = [tau for tau, m in dev_results.items() if m["accuracy"] >= full_acc - max_drop]
    if not ok:
        return max(dev_results)
    return max(ok, key=lambda tau: dev_results[tau]["token_reduction"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="folder with hidden_tokens/ and labeled/ (the shared cis530 folder)")
    p.add_argument("--train", nargs="+", default=["gsm8k_train", "math_train"])
    p.add_argument("--dev", nargs="+", default=["gsm8k_dev", "math_dev"])
    p.add_argument("--test", nargs="+", default=["gsm8k_test", "math500_test", "aime2024_test"])
    p.add_argument("--probe", choices=["linear", "mlp"], default="linear")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=256, help="MLP hidden size")
    p.add_argument("--tune", action="store_true", help="grid-search the probe on dev (strong.GRID)")
    p.add_argument("--tau", type=float, nargs="+", default=strong.TAUS)
    p.add_argument("--consecutive", type=int, default=1, help="stop only after m positions in a row >= tau")
    p.add_argument("--train-on", choices=["all", "chunk-ends"], default="all",
                   help="train on every saved position, or only chunk ends (the strong baseline's rows)")
    p.add_argument("--stop-at", choices=["anywhere", "chunk-ends"], default="anywhere",
                   help="stop at any saved position, or only at chunk ends (strong.simulate_early_exit)")
    p.add_argument("--load-probe", help="reuse a probe.pt from an earlier run instead of training")
    p.add_argument("--max-drop", type=float, default=0.01, help="max dev accuracy drop when picking tau")
    p.add_argument("--force", action="store_true", help="force answers at mid-chunk stops (needs the model)")
    p.add_argument("--backend", choices=["vllm", "mlx"], default="mlx", help="for --force")
    p.add_argument("--dtype", default="half", choices=["half", "float16", "bfloat16"],
                   help="for --force, vLLM only: half for a T4")
    p.add_argument("--seed", type=int, default=0, help="for --force")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    if args.consecutive < 1:
        p.error("--consecutive must be >= 1")
    if args.stop_at == "chunk-ends" and (args.force or args.consecutive != 1):
        p.error("--stop-at chunk-ends has no mid-chunk stops: drop --force and --consecutive")
    if args.load_probe and args.tune:
        p.error("--load-probe reuses a trained probe; drop --tune")

    def make_probe(kind, dim, hidden):
        return strong.linear_probe(dim) if kind == "linear" else strong.mlp_probe(dim, hidden)

    cfg = {"lr": args.lr, "weight_decay": args.weight_decay, "alpha": args.alpha, "hidden": args.hidden}
    grid_results = []
    if args.load_probe:
        # Same probe for several stopping rules (--consecutive, --stop-at) without retraining.
        saved = torch.load(args.load_probe, weights_only=False)
        args.probe, args.train_on, cfg = saved["probe"], saved["train_on"], saved["config"]
        mean, std, history = saved["mean"], saved["std"], saved["history"]
        probe = make_probe(args.probe, len(mean), cfg["hidden"])
        probe.load_state_dict(saved["state_dict"])
        X_dev, y_dev, keys_dev, ends_dev, _, _ = load_split(args.data, args.dev, mean, std)
        print(f"loaded {args.probe} probe from {args.load_probe} (trained on {args.train_on}, config {cfg})")
    else:
        # Train on train positions, standardize dev and test with the train mean and std.
        # Test is loaded one split at a time after training so the full hidden_tokens set is not
        # resident at once (float32 is 4 bytes x 1536 per row).
        X_tr, y_tr, _, _, mean, std = load_split(args.data, args.train, only_ends=args.train_on == "chunk-ends")
        X_dev, y_dev, keys_dev, ends_dev, _, _ = load_split(args.data, args.dev, mean, std)
        # Early stopping and --tune use the same kind of rows as training; tau is picked on all of dev.
        if args.train_on == "chunk-ends":
            idx = [i for i, key in enumerate(keys_dev) if key in ends_dev]
            X_fit, y_fit = X_dev[idx], y_dev[idx]
        else:
            X_fit, y_fit = X_dev, y_dev
        print(f"train {len(X_tr)} {args.train_on} rows ({y_tr.mean():.1%} correct), "
              f"dev {len(X_fit)} ({y_fit.mean():.1%})")
    dev_labels = dict(zip(keys_dev, y_dev.int().tolist()))

    def fit(cfg):
        probe = make_probe(args.probe, X_tr.shape[1], cfg["hidden"])
        probe, history = strong.train_probe(probe, X_tr, y_tr, X_fit, y_fit, alpha=cfg["alpha"], lr=cfg["lr"],
                                            weight_decay=cfg["weight_decay"])
        return probe, history, probe_metrics(strong.predict(probe, X_fit), y_fit.numpy())

    if args.tune:
        hiddens = strong.GRID["hidden"] if args.probe == "mlp" else [args.hidden]
        grid = [dict(lr=lr, weight_decay=wd, alpha=a, hidden=h)
                for lr, wd, a, h in itertools.product(
                    strong.GRID["lr"], strong.GRID["weight_decay"], strong.GRID["alpha"], hiddens)]
        best_brier = float("inf")
        for i, c in enumerate(grid):
            probe_c, history_c, m = fit(c)
            grid_results.append({**c, "epochs": len(history_c), **{f"dev_{k}": v for k, v in m.items()}})
            print(f"  [{i + 1}/{len(grid)}] {c} epochs {len(history_c)} dev AUC {m['roc_auc']:.4f} "
                  f"ECE {m['ece']:.4f} Brier {m['brier']:.4f}", flush=True)
            if m["brier"] < best_brier:
                best_brier, cfg, probe, history = m["brier"], c, probe_c, history_c
        print(f"best config {cfg} (dev Brier {best_brier:.4f})")
    elif not args.load_probe:
        probe, history, _ = fit(cfg)
    os.makedirs(args.out_dir, exist_ok=True)
    if not args.load_probe:
        del X_tr, y_tr, X_fit, y_fit
        probe_path = os.path.join(args.out_dir, "probe.pt")
        torch.save({"probe": args.probe, "train_on": args.train_on, "config": cfg, "state_dict": probe.state_dict(),
                    "mean": mean, "std": std, "history": history}, probe_path)
        print(f"trained {len(history)} epochs, best dev loss {min(history):.4f}; saved {probe_path}")

    def stops_for(traces, scores, ends):
        if args.stop_at == "chunk-ends":
            return {}  # simulate_early_exit finds its own stops
        return {tau: stop_positions(traces, scores, tau, args.consecutive, ends) for tau in args.tau}

    def predictions(traces, scores, ends, stops, labels, tau):
        if args.stop_at == "chunk-ends":
            # Exactly the strong baseline's rule: first chunk end >= tau, tokens = that chunk's end_token.
            return strong.simulate_early_exit(traces, chunk_end_scores(scores, ends), tau)
        return answers_at_stops(traces, stops[tau], scores, tau, forced, labels)

    dev_scores = {(i, k, tok): float(s) for (i, k, tok), s in zip(keys_dev, strong.predict(probe, X_dev))}
    del X_dev, y_dev
    dev_traces = sum((strong.load_labeled(os.path.join(args.data, "labeled", f"{n}.jsonl")) for n in args.dev), [])
    dev_stops = stops_for(dev_traces, dev_scores, ends_dev)

    test_pack = {}
    for name in args.test:
        X, y, keys, ends, _, _ = load_split(args.data, [name], mean, std)
        scores = {(i, k, tok): float(s) for (i, k, tok), s in zip(keys, strong.predict(probe, X))}
        del X
        traces = strong.load_labeled(os.path.join(args.data, "labeled", f"{name}.jsonl"))
        stops = stops_for(traces, scores, ends)
        test_pack[name] = {"scores": scores, "ends": ends, "traces": traces, "stops": stops,
                           "labels": dict(zip(keys, y.int().tolist()))}

    forced = None
    if args.force:
        os.makedirs(args.out_dir, exist_ok=True)
        cache_path = os.path.join(args.out_dir, "forced_cache.json")
        all_stops = [dev_stops[tau] for tau in args.tau]
        all_traces = list(dev_traces)
        for pack in test_pack.values():
            all_stops.extend(pack["stops"][tau] for tau in args.tau)
            all_traces.extend(pack["traces"])
        cached = _load_answer_cache(cache_path)
        pending, seen = [], set()
        for stop_dict in all_stops:
            for tid, stop in stop_dict.items():
                pair = None if not stop else (tid, stop[0])
                if stop and not stop[2] and pair not in cached and pair not in seen:
                    seen.add(pair)
                    pending.append(stop[0])
        backend = None
        if pending:
            # vLLM's context is max_tokens + 2048, so size it for the longest cut.
            print(f"{len(pending)} uncached mid-chunk stops; loading {args.backend}", flush=True)
            backend = simple.load_backend(args.backend, max(pending), args.dtype, args.seed)
        forced = force_at_stops(backend, all_traces, all_stops, cache_path)

    dev_golds = gold_answers(dev_traces)
    dev_full = strong.full_accuracy(dev_traces, dev_golds)
    dev_rows = {tau: score(predictions(dev_traces, dev_scores, ends_dev, dev_stops, dev_labels, tau), dev_golds)
                for tau in args.tau}
    best_tau = pick_tau(dev_rows, dev_full, args.max_drop)
    print(f"dev full accuracy {dev_full:.4f}; picked tau = {best_tau} "
          f"(dev acc {dev_rows[best_tau]['accuracy']:.4f}, reduction {dev_rows[best_tau]['token_reduction']:.3f})")

    summary = {"args": vars(args), "config": cfg, "grid": grid_results,
               "epochs": len(history), "best_dev_loss": min(history),
               "dev_full_accuracy": dev_full, "best_tau": best_tau,
               "dev": {str(tau): m for tau, m in dev_rows.items()}, "test": {}}
    for name, pack in test_pack.items():
        traces, golds = pack["traces"], gold_answers(pack["traces"])
        # Probe metrics against the same written-answer labels the probe was trained on.
        probs = list(pack["scores"].values())
        labels = [pack["labels"][key] for key in pack["scores"]]
        rows = {"full_accuracy": strong.full_accuracy(traces, golds)}
        if probs and len(set(labels)) == 2:
            rows["probe"] = probe_metrics(probs, labels)
            print(f"\n{name}: full accuracy {rows['full_accuracy']:.4f}, probe AUC {rows['probe']['roc_auc']:.3f} "
                  f"ECE {rows['probe']['ece']:.3f} Brier {rows['probe']['brier']:.3f}")
        else:
            print(f"\n{name}: full accuracy {rows['full_accuracy']:.4f}")
        for tau in args.tau:
            preds = predictions(traces, pack["scores"], pack["ends"], pack["stops"], pack["labels"], tau)
            m = score(preds, golds)
            rows[str(tau)] = {k: m[k] for k in ("accuracy", "avg_tokens", "token_reduction")}
            out_path = os.path.join(args.out_dir, f"token_probe_{name}_tau{tau}.jsonl")
            with open(out_path, "w") as f:
                f.writelines(json.dumps(x) + "\n" for x in preds)
            mark = "  <- dev-picked" if tau == best_tau else ""
            print(f"  tau {tau:<5}  acc {m['accuracy']:.4f}  tokens {m['avg_tokens']:8.1f}  "
                  f"reduction {m['token_reduction']:.3f}{mark}")
        summary["test"][name] = rows
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {args.out_dir}/summary.json")


if __name__ == "__main__":
    main()
