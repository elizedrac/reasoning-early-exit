"""
Early exit with a probe on SAE features of MLP outputs (Extension 2).

The SAEs are EleutherAI/sae-DeepSeek-R1-Distill-Qwen-1.5B-65k: one TopK SAE (65,536 latents,
k = 32) per decoder layer, trained on the output of that layer's MLP block (hookpoint
"layers.N.mlp"). The MLP outputs come from scripts/extract_hidden.py --mlp-layers, at the same
chunk ends as the strong baseline. The SAE only builds the probe's inputs: the stopping rule
(simulate_early_exit), the tau rule and the metrics are the strong baseline's.

Subcommands:
    check   reconstruct saved MLP outputs with the SAE and report the fraction of variance
            unexplained (FVU); a high FVU means the wrong signal was hooked.
    encode  encode every MLP-output vector, keeping only the k nonzero latents (indices + values),
            into <data>/sae/L<N>/<name>.pt.
    train   train a probe and run chunk-level early exit:
              --features sae  L1 logistic regression (scikit-learn, liblinear) on SAE latents
              --features mlp  the strong baseline's linear probe on the raw MLP output, or with
                              --trainer sklearn the SAE probe's L1 setup on it
            --alphas widens the alpha grid.
    baseline  the strong baseline's --tune run with another alpha grid (--alphas).
            Both are tuned on dev Brier, then tau is picked on dev as in the strong baseline.
            With --features sae, also writes the top latents by weight with the chunk endings
            where each fires most.

    python extensions/sae-probe.py check  --data <cis530 folder> --layers 8 16 24 --names gsm8k_dev math_dev
    python extensions/sae-probe.py encode --data <cis530 folder> --layers 8 16 24
    python extensions/sae-probe.py train  --data <cis530 folder> --layer 16 --features sae --tune \
        --out-dir results/sae/sae_L16
"""
import argparse
import glob
import importlib.util
import itertools
import json
import os
import sys
import time
import warnings

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "eval"))
from score import gold_answers, probe_metrics, score  # noqa: E402

SAE_REPO = "EleutherAI/sae-DeepSeek-R1-Distill-Qwen-1.5B-65k"
ALL_NAMES = ["gsm8k_train", "math_train", "gsm8k_dev", "math_dev", "gsm8k_test", "math500_test", "aime2024_test"]
# L1 logistic regression grid: inverse regularization C and the class weight alpha (positive
# class weighted alpha * #neg / #pos, as in the strong baseline's weighted BCE).
L1_GRID = {"C": [0.003, 0.01, 0.03, 0.1, 0.3], "alpha": [0.5, 1.0, 2.0]}


def load_module(name, path):
    """The baseline files have hyphens in their names, so they can't be imported normally."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# Reused as-is: linear_probe, train_probe, predict, simulate_early_exit, full_accuracy, load_labeled, GRID, TAUS.
strong = load_module("strong_baseline", "baselines/strong-baseline.py")


# ---------------------------------------------------------------- SAE (same math as sparsify)

def load_sae(layer, device="cpu"):
    """Weights of the layers.<layer>.mlp SAE. Encoder: relu(W_enc (x - b_dec) + b_enc), keep the
    top k; decoder: sum of kept latents times W_dec rows, plus b_dec (sparsify.SparseCoder)."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    cfg = json.load(open(hf_hub_download(SAE_REPO, f"layers.{layer}.mlp/cfg.json")))
    assert not cfg.get("transcode") and not cfg.get("skip_connection"), cfg
    w = load_file(hf_hub_download(SAE_REPO, f"layers.{layer}.mlp/sae.safetensors"))
    return {"W_enc": w["encoder.weight"].float().to(device), "b_enc": w["encoder.bias"].float().to(device),
            "W_dec": w["W_dec"].float().to(device), "b_dec": w["b_dec"].float().to(device), "k": cfg["k"],
            "num_latents": cfg["num_latents"]}


def sae_encode(sae, x, batch=1024):
    """x [n, 1536] -> (values [n, k], indices [n, k]) of the top-k latents."""
    vals, idxs = [], []
    for xb in x.split(batch):
        pre = torch.relu((xb.to(sae["W_enc"].device) - sae["b_dec"]) @ sae["W_enc"].T + sae["b_enc"])
        v, i = pre.topk(sae["k"], dim=-1)
        vals.append(v.cpu())
        idxs.append(i.cpu())
    return torch.cat(vals), torch.cat(idxs)


def sae_decode(sae, vals, idxs):
    W = sae["W_dec"].cpu()
    return torch.einsum("nk,nkd->nd", vals, W[idxs]) + sae["b_dec"].cpu()


# ---------------------------------------------------------------- data

def load_mlp(data, name, layer):
    """MLP outputs of one decoder layer from <data>/mlp/<name>/: X [n, 1536] float32, y, keys (id, k)."""
    X, y, keys = [], [], []
    for path in sorted(glob.glob(os.path.join(data, "mlp", name, "shard_*.pt"))):
        d = torch.load(path, weights_only=False)
        assert d.get("signal") == "mlp", f"{path} is not an --mlp-layers shard"
        if len(d["X"]) == 0:
            continue
        X.append(d["X"][:, d["layers"].index(layer)].float())
        y += d["meta"]["label"]
        keys += list(zip(d["meta"]["id"], d["meta"]["k"]))
    assert X, f"no MLP outputs in {data}/mlp/{name}"
    return torch.cat(X), torch.tensor(y, dtype=torch.float32), keys


def sae_path(data, layer, name):
    return os.path.join(data, "sae", f"L{layer}", f"{name}.pt")


def load_sae_csr(data, names, layer, num_latents=65536):
    """Sparse SAE latents for the given names: scipy CSR [n, num_latents], y, keys."""
    import scipy.sparse as sp
    mats, y, keys = [], [], []
    for n in names:
        d = torch.load(sae_path(data, layer, n), weights_only=False)
        vals, idxs = d["values"].float().numpy(), d["indices"].long().numpy()
        rows = np.repeat(np.arange(len(vals)), vals.shape[1])
        mats.append(sp.csr_matrix((vals.ravel(), (rows, idxs.ravel())), shape=(len(vals), num_latents)))
        y += d["labels"]
        keys += [tuple(k) for k in d["keys"]]
    return sp.vstack(mats).tocsr(), np.array(y, dtype=np.float32), keys


# ---------------------------------------------------------------- subcommands

def cmd_check(args):
    out = {}
    for layer in args.layers:
        sae = load_sae(layer, args.device)
        X = torch.cat([load_mlp(args.data, n, layer)[0] for n in args.names])
        if args.n:
            X = X[:args.n]
        vals, idxs = sae_encode(sae, X)
        Xh = sae_decode(sae, vals, idxs)
        err = (X - Xh).pow(2).sum()
        fvu = (err / (X - X.mean(0)).pow(2).sum()).item()
        rel = (err / X.pow(2).sum()).item()
        cos = torch.nn.functional.cosine_similarity(X, Xh, dim=1).mean().item()
        out[layer] = {"n": len(X), "fvu": fvu, "relative_mse": rel, "mean_cosine": cos,
                      "mean_norm": X.norm(dim=1).mean().item(), "mean_top_act": vals.mean().item()}
        print(f"layer {layer}: n {len(X)}  FVU {fvu:.4f}  ||x - x_hat||^2 / ||x||^2 {rel:.4f}  "
              f"cosine {cos:.4f}  mean ||x|| {out[layer]['mean_norm']:.1f}", flush=True)
        del sae
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        json.dump({"names": args.names, "layers": out}, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}")


def cmd_encode(args):
    for layer in args.layers:
        sae = load_sae(layer, args.device)
        os.makedirs(os.path.dirname(sae_path(args.data, layer, "x")), exist_ok=True)
        for name in args.names:
            t0 = time.time()
            X, y, keys = load_mlp(args.data, name, layer)
            vals, idxs = sae_encode(sae, X)
            torch.save({"values": vals.half(), "indices": idxs.int(), "labels": y.int().tolist(),
                        "keys": keys, "layer": layer, "k": sae["k"]}, sae_path(args.data, layer, name) + ".tmp")
            os.replace(sae_path(args.data, layer, name) + ".tmp", sae_path(args.data, layer, name))
            print(f"layer {layer} {name}: {len(X)} rows ({time.time() - t0:.0f}s)", flush=True)
        del sae


def pick_tau(data, dev_names, dev_scores, taus, max_drop):
    """The strong baseline's rule: largest dev token reduction within max_drop of full reasoning."""
    dev_traces = sum((strong.load_labeled(os.path.join(data, "labeled", f"{n}.jsonl")) for n in dev_names), [])
    golds = gold_answers(dev_traces)
    full = strong.full_accuracy(dev_traces, golds)
    rows = {tau: score(strong.simulate_early_exit(dev_traces, dev_scores, tau), golds) for tau in taus}
    ok = [tau for tau, m in rows.items() if m["accuracy"] >= full - max_drop]
    best = max(ok, key=lambda tau: rows[tau]["token_reduction"]) if ok else max(taus)
    return best, full, rows


def top_features(args, clf, mean_scale, names_for_snippets, n_top=10, n_snip=3):
    """Top latents by |weight| (on the scaled inputs), with the chunk endings where each fires most."""
    w = clf.coef_[0]
    top = np.argsort(-np.abs(w))[:n_top]
    X, _, keys = load_sae_csr(args.data, names_for_snippets, args.layer)
    text = {}
    for n in names_for_snippets:
        for t in strong.load_labeled(os.path.join(args.data, "labeled", f"{n}.jsonl")):
            for c in t["chunks"]:
                text[(t["id"], c["k"])] = (c["text"], c["correct"])
    Xc = X.tocsc()
    feats = []
    for j in top:
        col = Xc.getcol(j)
        rows, acts = col.indices, col.data
        order = np.argsort(-acts)[:n_snip]
        fire = len(rows) / X.shape[0]
        lab = [text[keys[r]][1] for r in rows]
        snippets = [{"id": keys[rows[o]][0], "k": int(keys[rows[o]][1]), "act": float(acts[o]),
                     "correct": text[keys[rows[o]]][1], "chunk_end": text[keys[rows[o]]][0][-200:]}
                    for o in order]
        feats.append({"latent": int(j), "weight": float(w[j]), "fire_rate": fire,
                      "frac_correct_when_firing": float(np.mean(lab)) if lab else None,
                      "snippets": snippets})
    return feats


def cmd_train(args):
    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    grid_results = []
    alphas = args.alphas or (strong.GRID["alpha"] if args.trainer == "torch" else L1_GRID["alpha"])
    if args.trainer == "sklearn":
        assert args.features in ("sae", "mlp")
    else:
        assert args.features == "mlp", "--trainer torch is for --features mlp only"
    if args.features == "mlp" and args.trainer == "torch":
        def load(names, mean=None, std=None):
            X, y, keys = zip(*(load_mlp(args.data, n, args.layer) for n in names))
            X, y, keys = torch.cat(X), torch.cat(y), sum(keys, [])
            if mean is None:
                mean, std = X.mean(0), X.std(0) + 1e-6
            return (X - mean) / std, y, keys, mean, std
        X_tr, y_tr, _, mean, std = load(args.train)
        X_dev, y_dev, keys_dev, _, _ = load(args.dev, mean, std)

        def fit(c):
            probe, hist = strong.train_probe(strong.linear_probe(X_tr.shape[1]), X_tr, y_tr, X_dev, y_dev,
                                             alpha=c["alpha"], lr=c["lr"], weight_decay=c["weight_decay"])
            return probe, {"epochs": len(hist)}
        grid = ([dict(lr=lr, weight_decay=wd, alpha=a) for lr, wd, a in
                 itertools.product(strong.GRID["lr"], strong.GRID["weight_decay"], alphas)]
                if args.tune else [dict(lr=args.lr, weight_decay=args.weight_decay, alpha=args.alpha)])
        predict = lambda m, X: strong.predict(m, X)  # noqa: E731

        def load_test(n):
            X, _, keys, _, _ = load([n], mean, std)
            return X, keys
    elif args.features == "mlp":  # --trainer sklearn: the SAE probe's L1 setup on the raw MLP output
        from sklearn.linear_model import LogisticRegression

        def load_np(names):
            X, y, keys = zip(*(load_mlp(args.data, n, args.layer) for n in names))
            return torch.cat(X).numpy(), torch.cat(y).numpy(), sum(keys, [])
        X_tr, y_tr, _ = load_np(args.train)
        mean, std = X_tr.mean(0), X_tr.std(0) + 1e-6  # dense, so standardize as the baseline does

        def prep(X):
            return (X - mean) / std
        X_tr = prep(X_tr)
        X_dev, y_dev, keys_dev = load_np(args.dev)
        X_dev, y_dev = prep(X_dev), torch.tensor(y_dev)

        def load_test(n):
            X, _, keys = load_np([n])
            return prep(X), keys
    else:
        from sklearn.linear_model import LogisticRegression
        X_tr, y_tr, _ = load_sae_csr(args.data, args.train, args.layer)
        # Scale each latent by its train std (no centering, so the inputs stay sparse).
        sq = np.asarray(X_tr.multiply(X_tr).mean(0)).ravel()
        mu = np.asarray(X_tr.mean(0)).ravel()
        scale = np.sqrt(np.maximum(sq - mu ** 2, 0))
        scale = np.where(scale > 1e-6, 1 / np.maximum(scale, 1e-6), 0.0)  # latents never seen on train -> 0

        def prep(X):
            return X.multiply(scale[None, :]).tocsr()
        X_tr = prep(X_tr)
        X_dev, y_dev, keys_dev = load_sae_csr(args.data, args.dev, args.layer)
        X_dev = prep(X_dev)
        y_dev = torch.tensor(y_dev)

        def load_test(n):
            X, _, keys = load_sae_csr(args.data, [n], args.layer)
            return prep(X), keys
    if args.trainer == "sklearn":
        neg_pos = float((y_tr == 0).sum()) / float((y_tr == 1).sum())

        def fit(c):
            # scikit-learn >= 1.8 warns that `penalty` is deprecated; penalty="l1" still means pure L1.
            warnings.filterwarnings("ignore", message=".*penalty.*", module="sklearn")
            clf = LogisticRegression(penalty="l1", C=c["C"], solver="liblinear", max_iter=1000,
                                     class_weight={0: 1.0, 1: c["alpha"] * neg_pos}, random_state=0)
            clf.fit(X_tr, y_tr)
            return clf, {"nonzero": int((clf.coef_ != 0).sum())}
        grid = ([dict(C=C, alpha=a) for C, a in itertools.product(L1_GRID["C"], alphas)]
                if args.tune else [dict(C=args.C, alpha=args.alpha)])
        predict = lambda m, X: m.predict_proba(X)[:, 1]  # noqa: E731

    print(f"train {X_tr.shape[0]} chunks, dev {X_dev.shape[0]}, {X_tr.shape[1]} features "
          f"({time.time() - t0:.0f}s)", flush=True)
    best_brier, model, cfg = float("inf"), None, None
    for i, c in enumerate(grid):
        m_c, info = fit(c)
        met = probe_metrics(predict(m_c, X_dev), y_dev.numpy())
        grid_results.append({**c, **info, **{f"dev_{k}": v for k, v in met.items()}})
        print(f"  [{i + 1}/{len(grid)}] {c} {info} dev AUC {met['roc_auc']:.4f} ECE {met['ece']:.4f} "
              f"Brier {met['brier']:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if met["brier"] < best_brier:
            best_brier, model, cfg = met["brier"], m_c, c
    print(f"best config {cfg} (dev Brier {best_brier:.4f})")

    dev_scores = dict(zip(keys_dev, predict(model, X_dev)))
    best_tau, dev_full, dev_rows = pick_tau(args.data, args.dev, dev_scores, args.tau, args.max_drop)
    print(f"dev full accuracy {dev_full:.4f}; picked tau = {best_tau}")
    summary = {"args": vars(args), "config": cfg, "grid": grid_results, "dev_full_accuracy": dev_full,
               "best_tau": best_tau, "dev_probe": probe_metrics(list(dev_scores.values()), y_dev.numpy().tolist()),
               "dev": {str(t): m for t, m in dev_rows.items()}, "test": {}}
    for name in args.test:
        X, keys = load_test(name)
        traces = strong.load_labeled(os.path.join(args.data, "labeled", f"{name}.jsonl"))
        golds = gold_answers(traces)
        scores = dict(zip(keys, predict(model, X)))
        pairs = [(scores[(t["id"], c["k"])], int(c["correct"])) for t in traces for c in t["chunks"]
                 if (t["id"], c["k"]) in scores]
        rows = {"full_accuracy": strong.full_accuracy(traces, golds),
                "probe": probe_metrics([s for s, _ in pairs], [y for _, y in pairs])}
        print(f"\n{name}: full accuracy {rows['full_accuracy']:.4f}, probe AUC {rows['probe']['roc_auc']:.3f} "
              f"ECE {rows['probe']['ece']:.3f} Brier {rows['probe']['brier']:.3f}")
        for tau in args.tau:
            preds = strong.simulate_early_exit(traces, scores, tau)
            m = score(preds, golds)
            rows[str(tau)] = {k: m[k] for k in ("accuracy", "avg_tokens", "token_reduction")}
            if args.write_preds:
                with open(os.path.join(args.out_dir, f"sae_{name}_tau{tau}.jsonl"), "w") as f:
                    f.writelines(json.dumps(x) + "\n" for x in preds)
            if args.save_preds and tau == best_tau:
                # Dev-picked tau only, with each row's gold answer, plus score.py's metrics next to it.
                base = os.path.join(args.out_dir, f"probe_{name}_tau{tau}.jsonl")
                with open(base, "w") as f:
                    f.writelines(json.dumps({**x, "gold": golds[x["id"]]}) + "\n" for x in preds)
                with open(base + ".metrics.json", "w") as f:
                    json.dump(m, f, indent=2)
            mark = "  <- dev-picked" if tau == best_tau else ""
            print(f"  tau {tau:<5}  acc {m['accuracy']:.4f}  tokens {m['avg_tokens']:8.1f}  "
                  f"reduction {m['token_reduction']:.3f}{mark}")
        summary["test"][name] = rows
    if args.features == "sae":
        summary["top_features"] = top_features(args, model, scale, args.train + args.dev + args.test)
        for f in summary["top_features"]:
            print(f"latent {f['latent']:>5}  weight {f['weight']:+.3f}  fires {f['fire_rate']:.1%}  "
                  f"correct when firing {f['frac_correct_when_firing']}")
    summary["minutes"] = (time.time() - t0) / 60
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {args.out_dir}/summary.json ({summary['minutes']:.1f} min)")


def cmd_baseline(args):
    """The strong baseline (baselines/strong-baseline.py --tune) unchanged except for the alpha grid."""
    strong.GRID["alpha"] = args.alphas
    sys.argv = ["strong-baseline.py", "--data", args.data, "--probe", "linear", "--tune", "--out-dir", args.out_dir]
    strong.main()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ["check", "encode", "train", "baseline"]:
        s = sub.add_parser(name)
        s.add_argument("--data", required=True, help="folder with mlp/, labeled/ (the shared cis530 folder)")
        s.add_argument("--device", default="cpu", help="device for SAE encoding (cpu or mps)")
    sub.choices["check"].add_argument("--layers", type=int, nargs="+", required=True)
    sub.choices["check"].add_argument("--names", nargs="+", default=["gsm8k_dev", "math_dev"])
    sub.choices["check"].add_argument("--n", type=int, default=None, help="only the first N vectors")
    sub.choices["check"].add_argument("--out", default=None, help="optional JSON output")
    sub.choices["encode"].add_argument("--layers", type=int, nargs="+", required=True)
    sub.choices["encode"].add_argument("--names", nargs="+", default=ALL_NAMES)
    t = sub.choices["train"]
    t.add_argument("--layer", type=int, required=True)
    t.add_argument("--features", choices=["sae", "mlp"], required=True)
    t.add_argument("--trainer", choices=["sklearn", "torch"], default=None,
                   help="sklearn: L1 logistic regression (default for sae); torch: the baseline's probe (default for mlp)")
    t.add_argument("--alphas", type=float, nargs="+", default=None,
                   help="alpha values for --tune (default: the grid's own, 0.5 1 2)")
    t.add_argument("--train", nargs="+", default=["gsm8k_train", "math_train"])
    t.add_argument("--dev", nargs="+", default=["gsm8k_dev", "math_dev"])
    t.add_argument("--test", nargs="+", default=["gsm8k_test", "math500_test", "aime2024_test"])
    t.add_argument("--tune", action="store_true", help="grid search (L1_GRID for sae, GRID for mlp) by dev Brier")
    t.add_argument("--C", type=float, default=0.1, help="sae: inverse L1 strength")
    t.add_argument("--alpha", type=float, default=1.0)
    t.add_argument("--lr", type=float, default=1e-3, help="mlp")
    t.add_argument("--weight-decay", type=float, default=1e-4, help="mlp")
    t.add_argument("--tau", type=float, nargs="+", default=strong.TAUS)
    t.add_argument("--max-drop", type=float, default=0.01)
    t.add_argument("--write-preds", action="store_true", help="also write per-tau predictions for eval/score.py")
    t.add_argument("--save-preds", action="store_true",
                   help="also write test predictions (with gold) and score.py metrics at the dev-picked tau only, "
                        "as probe_<set>_tau<tau>.jsonl and .metrics.json")
    t.add_argument("--out-dir", required=True)
    b = sub.choices["baseline"]
    b.add_argument("--alphas", type=float, nargs="+", required=True)
    b.add_argument("--out-dir", required=True)
    args = p.parse_args()
    if args.cmd == "train" and args.trainer is None:
        args.trainer = "sklearn" if args.features == "sae" else "torch"
    {"check": cmd_check, "encode": cmd_encode, "train": cmd_train, "baseline": cmd_baseline}[args.cmd](args)


if __name__ == "__main__":
    main()
