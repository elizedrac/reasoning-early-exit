# Output: test set predictions

Per-question predictions on the three test sets (GSM8K test, 1,319; MATH-500, 500; AIME 2024, 30)
for every method in the report, each at the threshold tau picked on dev. Gold answers are in
`data/trace_inputs/<set>.jsonl` (and also in a `gold` field in the files marked * below).

## File format

One JSON object per line (one per test question):

| field | meaning |
|---|---|
| `id` | question id (matches the gold file) |
| `answer` | the answer returned at the stop (null counts as wrong) |
| `tokens_used` | generated tokens used before stopping |
| `full_tokens` | tokens used by full reasoning on the same question |
| `probe_scores` | probe score at each chunk end (probe methods only) |
| `chunk_labels` | 0/1 correctness label of each chunk (probe methods only) |
| `gold` | gold answer (files marked * only) |

## Files

| Method | Predictions | tau |
|---|---|---|
| Full reasoning, first answer, token budgets | `output/simple/{full,first,budget512..4096}_<set>.jsonl` | - |
| Published baseline (linear chunk probe) | `output/probe_linear/probe_<set>_tau0.85.jsonl` | 0.85 |
| MLP chunk probe | `output/probe_mlp/probe_<set>_tau0.85.jsonl` | 0.85 |
| Ext. 1, stop at chunk ends (best system) * | `output/ext1/token_chunkend/token_probe_<set>_tau0.7.jsonl` | 0.7 |
| Ext. 1, stop anywhere * | `output/ext1/token_m1/token_probe_<set>_tau0.95.jsonl` | 0.95 |
| Ext. 1, stop anywhere, forced, m = 2 | `output/ext1/token_forced_m2/token_probe_<set>_tau0.85.jsonl` | 0.85 |
| Ext. 2, SAE features, layer 24 * | `output/sae/sae_L24_preds/probe_<set>_tau0.9.jsonl` | 0.9 |
| Ext. 2, raw MLP output, layer 24 * | `output/sae/mlp_sk_L24_preds/probe_<set>_tau0.9.jsonl` | 0.9 |

`<set>` is `gsm8k_test`, `math500_test` or `aime2024_test`. Each file has a `.metrics.json` with
its scores next to it (or, for the probe folders, `summary.json` holds the scores for every tau).

The two Ext. 1 token probe files marked * were rebuilt from saved per-position probe scores
(`code/results/rebuild_token_preds.py`), since the original per-question files were lost. They come
from a second training run with the same config, so they differ slightly from the reported
numbers (at most 0.4 points of accuracy); see `REBUILT.md` in each folder.

## Scoring

`eval/score.py` computes accuracy (math-verify against gold), average tokens, token reduction vs.
full reasoning, and, for probe files, ROC-AUC, ECE and Brier score. Metric definitions are in
`code/eval/scoring.md`.

```bash
python code/eval/score.py --pred <predictions.jsonl> --gold data/trace_inputs/<set>.jsonl [--out <metrics.json>]
```

Example, published baseline on GSM8K:

```
$ python code/eval/score.py --pred output/probe_linear/probe_gsm8k_test_tau0.85.jsonl --gold data/trace_inputs/gsm8k_test.jsonl
n                1319
accuracy         0.8431
avg_tokens       1241.3328
token_reduction  0.4727
roc_auc          0.8558
ece              0.0375
brier            0.1489
```

Example, best system (Ext. 1, stop at chunk ends) on GSM8K:

```
$ python code/eval/score.py --pred output/ext1/token_chunkend/token_probe_gsm8k_test_tau0.7.jsonl --gold data/trace_inputs/gsm8k_test.jsonl
n                1319
accuracy         0.8461
avg_tokens       1017.3897
token_reduction  0.5678
roc_auc          0.8146
ece              0.0482
brier            0.1667
```

For the token probe files, ROC-AUC / ECE / Brier are over chunk ends only, so they differ from the
token probe's `summary.json`, which scores every 8th token.
