# token_m1: rebuilt per-question files

This run was done on another machine, so only `summary.json` is here (no `probe.pt`, no
per-question files). The `token_probe_<set>_tau0.95.jsonl` files (tau 0.95 is the dev-picked
`best_tau`) and their `.metrics.json` were rebuilt by `results/rebuild_token_preds.py` from the
per-position probe scores saved in `results/ext1/token_forced_m1/`.

The probe is not the same one: token_forced_m1 has the same config and training data (linear,
lr 1e-4, weight decay 1e-4, alpha 0.5, 15 epochs, train on all positions) but is a different
training run (best dev loss 0.48626 vs 0.48684 for token_m1; test GSM8K AUC 0.7945 vs 0.7944), so
the scores are close but not bit-identical. The stopping rule is token-probe.py's own, unforced,
--consecutive 1: stop at the first saved position with score >= 0.95 (`stop_positions`); a
chunk-end stop gives that chunk's answer, a mid-chunk stop gives the latest answer from a chunk
with end_token <= stop, else None (scored wrong) (`answers_at_stops` without --force). No model
was run and nothing was retrained. Each row also has a `gold` field. The stop positions are the
same as in token_forced_m1's tau 0.95 files; only mid-chunk answers differ (no forced decode).

| test set | rebuilt acc | reported acc | rebuilt token reduction | reported token reduction |
|---|---|---|---|---|
| gsm8k_test | 83.09% | 83.09% | 38.49% | 38.63% |
| math500_test | 80.00% | 80.40% | 22.39% | 22.77% |
| aime2024_test | 30.00% | 30.00% | 0.59% | 0.59% |

Reported = `summary.json` (tau 0.95). Rebuilt = `eval/score.py` on the rebuilt files.
