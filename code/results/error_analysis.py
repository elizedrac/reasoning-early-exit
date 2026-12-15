"""
Error analysis of early exit: the strong baseline (chunk probe, results/probe_linear, tau 0.85)
vs the best system (token probe that stops only at chunk ends, results/ext1/token_chunkend, tau 0.7),
with full reasoning as the reference. CPU only; reads saved files, runs no model and trains nothing.

Every test trace is put in one category per system:
    correct_early     probe fired, answer right
    premature         probe fired on a wrong answer, but full reasoning is right
    wrong_full_fired  full reasoning is wrong, probe fired (answer also wrong)
    wrong_full_ran    full reasoning is wrong, probe never fired
    rescued           probe fired on a right answer, full reasoning is wrong
    ran_full_correct  probe never fired, full reasoning right
Then a head-to-head (both / only token / only baseline / neither) with the reason for each
disagreement, examples, a hand-labeled sample of 30 premature stops, and heuristic flags for
answer-extraction or grading problems.

How each system's stops are obtained:
- Baseline: results/probe_linear/probe_<set>_tau0.85.jsonl. probe_scores list one score per scored
  chunk (chunks with a label), so the stop is the first score >= tau; checked against the file's
  answer and tokens_used.
- Token chunk-end: results/ext1/token_chunkend has only summary.json (it was run on another
  machine; no per-trace files and no probe.pt here). It is rebuilt from
  results/ext1/token_forced_m1/token_probe_<set>_tau0.7.jsonl, whose probe_scores cover every
  saved position (8 tokens apart) of a probe trained with the same config and data (dev loss
  0.48626 vs 0.48684, so not bit-identical). Positions are mapped to chunks with
  scripts/extract_hidden.py's token_positions rule, the chunk-end score is the last position of
  each chunk, and strong.simulate_early_exit's rule (first chunk end >= tau) is applied. The
  chunk-end labels in the file are checked against the labeled data. The rebuilt metrics are
  printed next to summary.json's.

Gold answers and per-chunk text/answers come from the labeled data (Drive). Correctness uses
eval/score.py's judge (math-verify is_correct).

Run (from the repo root):
    .venv/bin/python results/error_analysis.py
    .venv/bin/python results/error_analysis.py --dump-sample   # print the 30-trace premature sample
Writes results/error_analysis.json (numbers, examples, suspects, sample labels).
"""
import argparse
import json
import os
import random
import re
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "eval"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from score import gold_answers, score  # noqa: E402
from generate_traces import is_correct  # noqa: E402

DATA = os.path.expanduser("~/Library/CloudStorage/GoogleDrive-elizedrac@gmail.com/My Drive/cis530/labeled")
SETS = ["gsm8k_test", "math500_test", "aime2024_test"]
BASE_DIR, BASE_TAU = os.path.join(ROOT, "results/probe_linear"), 0.85
TOK_DIR, TOK_TAU = os.path.join(ROOT, "results/ext1/token_forced_m1"), 0.7
TOK_SUMMARY = os.path.join(ROOT, "results/ext1/token_chunkend/summary.json")
CATS = ["correct_early", "premature", "wrong_full_fired", "wrong_full_ran", "rescued", "ran_full_correct"]
EVERY = 8

# Hand labels for the 30-trace sample of the token system's premature stops (seed 0, pooled
# GSM8K + MATH-500), read from the stopped chunk's text. See PATTERNS for the meaning.
PATTERNS = {
    "intermediate": "a stated intermediate quantity (not what was asked) taken as the answer",
    "wrong_calc": "a wrong final answer from a calculation or reasoning slip, fixed later",
    "misread": "misread the question or answered a different question, fixed later",
    "format": "right value, wrong form (unit, percent, fraction vs decimal, unsimplified)",
    "extraction": "chunk text supports the gold but the extracted answer is something else",
}
HAND_LABELS = {
    "gsm8k-test-806": "format",  # 0.7 vs 70 (percent asked; text says "0.7, which is 70%")
    "test/counting_and_probability/199.json": "wrong_calc",
    "gsm8k-test-1116": "wrong_calc",
    "gsm8k-test-436": "intermediate",  # weight eaten (5) instead of remaining (15)
    "test/intermediate_algebra/1992.json": "wrong_calc",
    "test/intermediate_algebra/199.json": "extraction",  # text has "... + x + 1", answer drops "+ 1"
    "test/algebra/1937.json": "wrong_calc",
    "gsm8k-test-546": "misread",
    "test/intermediate_algebra/1779.json": "wrong_calc",
    "gsm8k-test-740": "intermediate",  # music count (10) instead of video games (25)
    "gsm8k-test-265": "intermediate",  # transfer fee (42,000)
    "test/precalculus/1300.json": "extraction",  # boxed gold in text, extracted answer cut off
    "gsm8k-test-162": "misread",
    "gsm8k-test-175": "wrong_calc",
    "gsm8k-test-1187": "format",  # 300 minutes vs 5 hours
    "test/precalculus/881.json": "format",  # [-18, -49, 96] vs pmatrix
    "gsm8k-test-1164": "intermediate",
    "test/number_theory/928.json": "misread",
    "test/prealgebra/1113.json": "wrong_calc",
    "test/prealgebra/954.json": "wrong_calc",
    "gsm8k-test-494": "misread",
    "test/number_theory/598.json": "wrong_calc",
    "test/precalculus/625.json": "extraction",  # boxed gold in text, extracted answer cut off
    "test/intermediate_algebra/1232.json": "wrong_calc",
    "test/number_theory/679.json": "intermediate",  # total dollars instead of cents left
    "test/intermediate_algebra/102.json": "wrong_calc",
    "test/precalculus/398.json": "format",  # [1/5; -18/5] vs pmatrix
    "gsm8k-test-19": "wrong_calc",
    "gsm8k-test-386": "wrong_calc",
    "test/intermediate_algebra/117.json": "wrong_calc",
}


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def judge(ans, gold):
    return ans is not None and is_correct(str(ans), gold) is True


def scored_chunks(t):
    return [c for c in t["chunks"] if c["correct"] is not None and c["end_token"] is not None]


def baseline_stops(traces, name):
    """{id: (stop chunk or None, stop score, list of (chunk, score))} for the chunk probe."""
    preds = {r["id"]: r for r in load_jsonl(os.path.join(BASE_DIR, f"probe_{name}_tau{BASE_TAU}.jsonl"))}
    out = {}
    for t in traces:
        r = preds[t["id"]]
        el = [c for c in scored_chunks(t) if c["end_token"] > 0]
        assert len(el) == len(r["probe_scores"]), t["id"]
        pairs = list(zip(el, r["probe_scores"]))
        stop = next(((c, s) for c, s in pairs if s >= BASE_TAU), None)
        if stop:
            assert stop[0]["answer"] == r["answer"] and stop[0]["end_token"] == r["tokens_used"], t["id"]
        out[t["id"]] = (stop[0] if stop else None, stop[1] if stop else None, pairs)
    return out, list(preds.values())


def token_chunkend_stops(traces, name):
    """Rebuild the chunk-end-only token probe from the saved per-position scores (see docstring)."""
    preds = {r["id"]: r for r in load_jsonl(os.path.join(TOK_DIR, f"token_probe_{name}_tau{TOK_TAU}.jsonl"))}
    out, rebuilt = {}, []
    for t in traces:
        r = preds[t["id"]]
        el = scored_chunks(t)
        counts = []
        for c in el:
            first = (c["start_token"] // EVERY + 1) * EVERY
            end = c["end_token"]
            counts.append(len(set(range(first, end + 1, EVERY)) | ({end} if end > c["start_token"] else set())))
        if el:
            # The last chunk can end earlier (answered end); it gets whatever positions remain.
            counts[-1] = len(r["probe_scores"]) - sum(counts[:-1])
            assert 1 <= counts[-1], t["id"]
        pairs, pos = [], -1
        for c, n in zip(el, counts):
            pos += n
            assert r["chunk_labels"][pos] == int(c["correct"] is True), t["id"]
            pairs.append((c, r["probe_scores"][pos]))
        stop = next(((c, s) for c, s in pairs if s >= TOK_TAU), None)
        out[t["id"]] = (stop[0] if stop else None, stop[1] if stop else None, pairs)
        full_ans = t["forced_answer"] if t["truncated"] else t["final_answer"]
        rebuilt.append({"id": t["id"], "answer": stop[0]["answer"] if stop else full_ans,
                        "tokens_used": stop[0]["end_token"] if stop else t["num_tokens"],
                        "full_tokens": t["num_tokens"]})
    return out, rebuilt


def numeric(s):
    s = re.sub(r"\\text\{[^}]*\}|\\%|%|\$|,|\\!|\s|\\,|\^\\circ|\\circ|dollars?|cents?", "", str(s))
    try:
        return float(s)
    except ValueError:
        return None


def last_number(text):
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].rstrip(".").replace(",", "") if nums else None


def flags(chunk, ans, gold):
    """Heuristic flags for a wrong answer: extraction (chunk text points at gold) or grading
    (answer and gold look equal after stripping units/format, or the judge can't parse)."""
    out = []
    txt = chunk["text"] if chunk else ""
    tail = txt[-300:]
    g = str(gold).strip()
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", txt)
    if boxed and is_correct(boxed[-1], g) is True:
        out.append("extraction:boxed_gold_in_chunk")
    elif chunk and last_number(tail) is not None and is_correct(last_number(tail), g) is True:
        out.append("extraction:last_number_is_gold")
    if ans is not None and str(ans).count("{") != str(ans).count("}"):
        out.append("extraction:answer_cut_off")
    if ans is not None:
        a, b = numeric(ans), numeric(g)
        if a is not None and b is not None and abs(a - b) < 1e-9:
            out.append("grading:numeric_equal")
        if is_correct(str(ans), g) is None:
            out.append("grading:unparseable")
    return out


def analyze_system(traces, golds, stops):
    rows = {}
    for t in traces:
        gold = golds[t["id"]]
        full_ans = t["forced_answer"] if t["truncated"] else t["final_answer"]
        full_ok = judge(full_ans, gold)
        stop, s, pairs = stops[t["id"]]
        fired = stop is not None
        ans = stop["answer"] if fired else full_ans
        ok = judge(ans, gold)
        used = stop["end_token"] if fired else t["num_tokens"]
        if fired:
            cat = ("correct_early" if full_ok else "rescued") if ok else ("premature" if full_ok else "wrong_full_fired")
        else:
            cat = "ran_full_correct" if full_ok else "wrong_full_ran"
        idx = [c["k"] for c, _ in pairs].index(stop["k"]) if fired else None
        nxt = None
        if fired and idx + 1 < len(pairs):
            nxt = judge(pairs[idx + 1][0]["answer"], gold)
        rows[t["id"]] = {"cat": cat, "fired": fired, "ok": ok, "full_ok": full_ok, "answer": ans,
                         "full_answer": full_ans, "gold": gold, "used": used, "full": t["num_tokens"],
                         "score": s, "stop_idx": idx, "n_scored": len(pairs),
                         "stop_k": stop["k"] if fired else None, "next_ok": nxt,
                         "is_last": fired and idx == len(pairs) - 1, "truncated": bool(t["truncated"]),
                         "flags": flags(stop, ans, gold) if (fired and not ok) else []}
    return rows


def tables(rows, n):
    out = {}
    for cat in CATS:
        sel = [r for r in rows.values() if r["cat"] == cat]
        full = sum(r["full"] for r in sel)
        out[cat] = {"count": len(sel), "pct": 100 * len(sel) / n,
                    "tokens_saved_pct": 100 * (1 - sum(r["used"] for r in sel) / full) if full else 0.0,
                    "mean_tokens_saved": sum(r["full"] - r["used"] for r in sel) / len(sel) if sel else 0.0}
    pre = [r for r in rows.values() if r["cat"] == "premature"]
    out["premature_split"] = {
        "at_first_scored_chunk": sum(r["stop_idx"] == 0 for r in pre),
        "later_chunk": sum(r["stop_idx"] > 0 for r in pre),
        "next_chunk_already_correct": sum(r["next_ok"] is True for r in pre),
        "next_chunk_still_wrong": sum(r["next_ok"] is False for r in pre),
        "stopped_at_last_scored_chunk": sum(r["next_ok"] is None for r in pre),
        "flag_extraction": sum(any(f.startswith("extraction") for f in r["flags"]) for r in pre),
        "flag_grading": sum(any(f.startswith("grading") for f in r["flags"]) for r in pre),
    }
    res = [r for r in rows.values() if r["cat"] == "rescued"]
    out["rescued_full_trace_truncated"] = sum(r["truncated"] for r in res)
    return out


def h2h(traces, base, tok):
    res = {"both": 0, "only_token": 0, "only_baseline": 0, "neither": 0, "reasons": {}}
    for t in traces:
        b, k = base[t["id"]], tok[t["id"]]
        key = {(True, True): "both", (False, True): "only_token", (True, False): "only_baseline",
               (False, False): "neither"}[(b["ok"], k["ok"])]
        res[key] += 1
        if key in ("only_token", "only_baseline"):
            win, lose = (k, b) if key == "only_token" else (b, k)
            if lose["fired"] and (not win["fired"] or win["used"] > lose["used"]):
                why = "loser stopped earlier on a wrong chunk; winner waited" + (" to the end" if not win["fired"] else "")
            elif win["fired"] and (not lose["fired"] or win["used"] < lose["used"]):
                why = "winner stopped earlier on a right chunk" + ("; loser ran full and ended wrong" if not lose["fired"] else "; loser waited into a wrong chunk")
            else:
                why = "other"
            res["reasons"].setdefault(key, {}).setdefault(why, 0)
            res["reasons"][key][why] += 1
    return res


def example(t, r, sysname):
    chunk = next((c for c in t["chunks"] if c["k"] == r["stop_k"]), None)
    snip = chunk["text"][-220:].replace("\n", " ") if chunk else "(ran full)"
    return {"system": sysname, "id": t["id"], "question": t["problem"][:160].replace("\n", " "),
            "gold": r["gold"], "stop_chunk": r["stop_idx"], "n_chunks": r["n_scored"], "answer": r["answer"],
            "score": round(r["score"], 3) if r["score"] is not None else None,
            "tokens": f"{r['used']}/{r['full']}", "full_answer": r["full_answer"], "snippet": snip,
            "flags": r["flags"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dump-sample", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/error_analysis.json"))
    args = ap.parse_args()
    tok_summary = json.load(open(TOK_SUMMARY))
    result = {"systems": {"baseline": f"probe_linear tau {BASE_TAU}",
                          "token": f"token chunk-end tau {TOK_TAU} (rebuilt)"}, "sets": {}, "examples": {}}
    allt, allb, allk = {}, {}, {}
    for name in SETS:
        path = os.path.join(DATA, f"{name}.jsonl")
        if not os.path.exists(path):
            continue
        traces = load_jsonl(path)
        golds = gold_answers(traces)
        bstops, bpreds = baseline_stops(traces, name)
        kstops, kpreds = token_chunkend_stops(traces, name)
        brows, krows = analyze_system(traces, golds, bstops), analyze_system(traces, golds, kstops)
        rebuilt = score(kpreds, golds)
        ref = tok_summary["test"][name][str(TOK_TAU)]
        print(f"{name}: token rebuilt acc {rebuilt['accuracy']:.4f} red {rebuilt['token_reduction']:.4f} | "
              f"summary acc {ref['accuracy']:.4f} red {ref['token_reduction']:.4f}")
        base_m = score(bpreds, golds)
        n = len(traces)
        result["sets"][name] = {
            "n": n, "full_accuracy": sum(r["full_ok"] for r in brows.values()) / n,
            "baseline": {"accuracy": base_m["accuracy"], "token_reduction": base_m["token_reduction"],
                         "categories": tables(brows, n)},
            "token": {"accuracy": rebuilt["accuracy"], "token_reduction": rebuilt["token_reduction"],
                      "summary_accuracy": ref["accuracy"], "summary_token_reduction": ref["token_reduction"],
                      "categories": tables(krows, n)},
            "head_to_head": h2h(traces, brows, krows),
        }
        for t in traces:
            allt[t["id"]], allb[t["id"]], allk[t["id"]] = t, brows[t["id"]], krows[t["id"]]

    main_ids = [i for i, t in allt.items() if t["dataset"] != "aime2024"]
    # Examples (main sets only), deterministic: highest-score cases first.
    rng = random.Random(0)
    pre = sorted([i for i in main_ids if allk[i]["cat"] == "premature"], key=lambda i: -allk[i]["score"])
    fixes = [i for i in main_ids if allk[i]["ok"] and not allb[i]["ok"]]
    breaks = [i for i in main_ids if allb[i]["ok"] and not allk[i]["ok"]]
    result["examples"]["token_premature_top_score"] = [example(allt[i], allk[i], "token") for i in pre[:4]]
    result["examples"]["token_fixes"] = [{"baseline": example(allt[i], allb[i], "baseline"),
                                          "token": example(allt[i], allk[i], "token")} for i in rng.sample(fixes, min(4, len(fixes)))]
    result["examples"]["token_breaks"] = [{"baseline": example(allt[i], allb[i], "baseline"),
                                           "token": example(allt[i], allk[i], "token")} for i in rng.sample(breaks, min(4, len(breaks)))]

    # Flagged extraction / grading suspects among all wrong answers of either system (main sets).
    sus = {}
    for sysname, rows in (("baseline", allb), ("token", allk)):
        for i in main_ids:
            r = rows[i]
            if r["flags"]:
                sus.setdefault(i, {"id": i, "gold": r["gold"], "flags": {}})["flags"][sysname] = {
                    "answer": r["answer"], "cat": r["cat"], "flags": r["flags"]}
    # Full-reasoning wrong answers that look numerically equal to gold (grading suspects).
    full_grading = [i for i in main_ids if not allk[i]["full_ok"] and allk[i]["full_answer"] is not None
                    and numeric(allk[i]["full_answer"]) is not None
                    and numeric(allk[i]["full_answer"]) == numeric(allk[i]["gold"])]
    result["suspects"] = {"flagged_wrong_stops": list(sus.values()),
                          "full_answer_numeric_equal_but_judged_wrong": [
                              {"id": i, "full_answer": allk[i]["full_answer"], "gold": allk[i]["gold"]} for i in full_grading]}

    sample = random.Random(0).sample(sorted(pre), min(30, len(pre)))
    if args.dump_sample:
        for i in sample:
            t, r = allt[i], allk[i]
            chunk = next(c for c in t["chunks"] if c["k"] == r["stop_k"])
            print("=" * 100)
            print(i, "| gold", r["gold"], "| ans", r["answer"], "| score", round(r["score"], 3),
                  "| chunk", r["stop_idx"], "/", r["n_scored"], "| flags", r["flags"])
            print("Q:", t["problem"][:400].replace("\n", " "))
            print("CHUNK TAIL:", chunk["text"][-700:].replace("\n", " "))
        return
    counts = {}
    for i in sample:
        lab = HAND_LABELS.get(i, "unlabeled")
        counts[lab] = counts.get(lab, 0) + 1
    result["premature_sample"] = {"n": len(sample), "of": len(pre), "seed": 0, "patterns": PATTERNS,
                                  "counts": counts, "labels": {i: HAND_LABELS.get(i, "unlabeled") for i in sample}}
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
