# token_chunkend: rebuilt per-question files

This run was done on another machine, so only `summary.json` is here (no `probe.pt`, no
per-question files). The `token_probe_<set>_tau0.7.jsonl` files (tau 0.7 is the dev-picked
`best_tau`) and their `.metrics.json` were rebuilt by `results/rebuild_token_preds.py` from the
per-position probe scores saved in `results/ext1/token_forced_m1/`. That probe has the same config
and training data (linear, lr 1e-4, weight decay 1e-4, alpha 0.5, 15 epochs, written-answer labels)
but is a different training run (best dev loss 0.48626 vs 0.48684), so the scores are close but not
bit-identical. The stopping rule is the same as `--stop-at chunk-ends` (strong.simulate_early_exit
on each chunk's last saved position, first chunk end with score >= 0.7). No model was run and
nothing was retrained. Each row also has a `gold` field. The numbers match the rebuild in
`results/error_analysis.py`.

| test set | rebuilt acc | reported acc | rebuilt token reduction | reported token reduction |
|---|---|---|---|---|
| gsm8k_test | 84.61% | 84.46% | 56.78% | 56.65% |
| math500_test | 82.60% | 82.40% | 37.74% | 37.90% |
| aime2024_test | 30.00% | 30.00% | 3.03% | 3.04% |

Reported = `summary.json` (tau 0.7). Rebuilt = `eval/score.py` on the rebuilt files.
