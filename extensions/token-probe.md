# Extension: token-level probe for early exit

> **Status: the linear probe has been run with and without `--force`.** Both runs pick tau 0.99 on dev.
> MLP rows are still empty.

## Idea
The strong baseline (`baselines/strong-baseline.py`) can only stop at the end of a chunk that
states an answer. This extension trains the same probe on hidden states saved every 8 generated
tokens, so reasoning can stop mid-chunk, as soon as the probe is confident.

## Data
Hidden states come from `scripts/extract_hidden.py --every 8`:

- one row every 8 generated tokens inside each labeled chunk, plus one at each chunk's end, so
  every labeled chunk has at least one row;
- each row gets the label of the chunk it sits in (1 correct, 0 incorrect);
- positions in unlabeled chunks, and positions after the last stated answer, have no row.

```bash
python scripts/extract_hidden.py --every 8 --device mps \
    --traces <cis530 folder>/labeled/gsm8k_train.jsonl \
    --out-dir <cis530 folder>/hidden_tokens/gsm8k_train
```

Run this for each of `gsm8k_train`, `gsm8k_dev`, `gsm8k_test`, `math_train`, `math_dev`,
`math500_test` and `aime2024_test`. In total that is about 1.65M rows (about 5 GB). The output is
in our shared Google Drive folder `cis530/hidden_tokens/`; it is too large for the repo. The
chunk-end states in `hidden/` are not changed.

## Probe
Same as the strong baseline: linear or MLP probe on standardized last-layer states, weighted BCE,
Adam, early stopping on dev loss, and with `--tune` a grid search picked by dev Brier. The training
code is imported from `baselines/strong-baseline.py`.

## Stopping rule
Stop at the first position with probe score >= tau. With `--consecutive m`, stop at the first
position where the last m scores in a row are all >= tau. If nothing fires, use full reasoning.

The answer at the stop:

- **at a chunk end**: that chunk's extracted answer (no model needed);
- **mid-chunk, with `--force`**: cut the trace at the stop token and force the model to answer,
  using `force_answers` from `baselines/simple-baseline.py` (needs MLX on Apple silicon or vLLM on a
  GPU);
- **mid-chunk, without `--force`**: the latest answer stated by that token (None if none, scored
  as wrong).

tau is picked on dev as in the strong baseline: the largest token reduction whose dev accuracy is
within `--max-drop` (default 0.01) of full reasoning.

## How to run

No model needed (mid-chunk stops use the latest stated answer):

```bash
python extensions/token-probe.py --data <cis530 folder> --probe linear --tune \
    --out-dir results/token_probe_linear
```

With forced answers (Mac, MLX):

```bash
python extensions/token-probe.py --data <cis530 folder> --probe linear --tune \
    --force --backend mlx --out-dir results/token_probe_linear_forced
```

Options: `--probe linear|mlp`, `--tune`, `--alpha`, `--lr`, `--weight-decay`, `--hidden`
(probe settings, as in the strong baseline), `--tau` (taus to sweep), `--consecutive m`
(default 1), `--max-drop`, `--force`, `--backend mlx|vllm`, `--dtype` (vLLM only, default
`half`), `--seed`, `--train` / `--dev` / `--test` (file names under `hidden_tokens/` and
`labeled/`).

Each run writes `<out-dir>/token_probe_<name>_tau<tau>.jsonl` (predictions for
`eval/score.py`), `<out-dir>/summary.json` (the chosen tau, and dev and test metrics for every
tau) and, with `--force`, `<out-dir>/forced_cache.json` (forced answers, reused across taus and
reruns).

Score one predictions file (probe AUC / ECE / Brier are over positions):

```bash
python eval/score.py --pred results/token_probe_linear/token_probe_gsm8k_test_tau0.85.jsonl \
    --gold <cis530 folder>/labeled/gsm8k_test.jsonl \
    --out results/token_probe_linear/token_probe_gsm8k_test_tau0.85.metrics.json
```

Example output format (the numbers are placeholders, not results):

```
n                1319
accuracy         x.xxxx
avg_tokens       x.xxxx
token_reduction  x.xxxx
roc_auc          x.xxxx
ece              x.xxxx
brier            x.xxxx
```

## Results

Position-level probe quality. These rows weight every saved position, so they are not comparable
to the one-row-per-chunk numbers in `baselines/strong-baseline.md`.

| Probe | GSM8K AUC / ECE / Brier | MATH-500 AUC / ECE / Brier | AIME 2024 AUC / ECE / Brier |
|---|---|---|---|
| token linear | 0.755 / 0.026 / 0.196 | 0.774 / 0.026 / 0.194 | 0.626 / 0.133 / 0.135 |
| token mlp | | | |

Early exit at the dev-picked tau (accuracy, token reduction vs. full reasoning). Both linear runs
use lr 1e-4, weight decay 0, alpha 1, and 13 epochs, and dev picks tau 0.99. Without `--force`, a
mid-chunk stop uses the latest answer already written, or counts as wrong if none has been written.
With `--force`, the trace is cut at the stop and the model writes an answer. Forcing raises
accuracy at low tau, but the 1-point rule still picks 0.99, so the probe almost never stops early.
From `results/token_probe_linear/summary.json` and `results/token_probe_linear_forced/summary.json`.

| Method | GSM8K | MATH-500 | AIME 2024 |
|---|---|---|---|
| full reasoning | 84.8%, 0% | 85.2%, 0% | 30.0%, 0% |
| strong baseline (probe linear, chunk ends) | 84.3%, 47% | 82.6%, 37% | 30.0%, 1% |
| token probe linear, no force, tau 0.99 | 84.1%, 5% | 82.6%, 4% | 30.0%, 0% |
| token probe linear, forced, tau 0.99 | 84.5%, 5% | 83.4%, 5% | 30.0%, 0% |
| token probe mlp | | | |
| token probe mlp, forced | | | |
