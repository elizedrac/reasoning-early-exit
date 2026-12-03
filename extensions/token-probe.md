# Extension: token-level probe for early exit

> **Status: the linear probe has been run with and without `--force`, with fixed labels** (see
> Labels). Both runs pick tau 0.975 on dev. MLP rows are still empty.

## Idea
The strong baseline (`baselines/strong-baseline.py`) can only stop at the end of a chunk that
states an answer. This extension trains the same probe on hidden states saved every 8 generated
tokens, so reasoning can stop mid-chunk, as soon as the probe is confident.

## Data
Hidden states come from `scripts/extract_hidden.py --every 8`:

- one row every 8 generated tokens inside each labeled chunk, plus one at each chunk's end, so
  every labeled chunk has at least one row;
- each row stores the label of the chunk it sits in (1 correct, 0 incorrect), but training
  relabels it (see Labels);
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

## Labels
Each position is labeled by whether the answer already written at that point is correct
(`written_answer_labels`):

- **chunk end**: that chunk's own answer;
- **mid-chunk**: the latest answer whose chunk ended by that token, i.e. the answer a stop there
  returns without `--force`;
- **no answer written yet**: 0, since stopping there gives no answer, which is scored as wrong.

Our first version used the chunk's own label at every position. Mid-chunk, that answer has not
been written yet, so the probe learned to fire before any answer existed: at tau 0.9, 23% of
GSM8K stops came in the first 64 tokens, and dev had to pick tau 0.99 (5% savings). With the
fixed labels, 0.2% of stops come that early. Training positions labeled correct drop from 56% to
39%. The hidden states are unchanged; labels are rebuilt from `labeled/` when shards are loaded.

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
python extensions/token-probe.py --data <cis530 folder> --probe linear --lr 1e-4 --weight-decay 0 \
    --alpha 1 --out-dir results/token_probe_linear_relabel
```

With forced answers (Mac, MLX):

```bash
python extensions/token-probe.py --data <cis530 folder> --probe linear --lr 1e-4 --weight-decay 0 \
    --alpha 1 --tau 0.9 0.95 0.975 0.99 --force --backend mlx \
    --out-dir results/token_probe_linear_relabel_forced
```

Without `--force` a run takes about 15 minutes on a laptop. With `--force` on an M4 it forced
3,832 mid-chunk answers in about 100 minutes; we sweep only tau >= 0.9 because lower tau never
comes within 1 point of full accuracy on dev. Add `--tune` to grid-search the probe on dev
(27 configs). The settings above are the ones `--tune` picked for the first version.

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
python eval/score.py --pred results/token_probe_linear_relabel_forced/token_probe_gsm8k_test_tau0.975.jsonl \
    --gold <cis530 folder>/labeled/gsm8k_test.jsonl \
    --out results/token_probe_linear_relabel_forced/token_probe_gsm8k_test_tau0.975.metrics.json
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

Position-level probe quality, against the written-answer labels. These rows weight every saved
position, so they are not comparable to the one-row-per-chunk numbers in
`baselines/strong-baseline.md`.

| Probe | GSM8K AUC / ECE / Brier | MATH-500 AUC / ECE / Brier | AIME 2024 AUC / ECE / Brier |
|---|---|---|---|
| token linear | 0.790 / 0.117 / 0.198 | 0.751 / 0.091 / 0.199 | 0.647 / 0.216 / 0.129 |
| token mlp | | | |

Early exit at the dev-picked tau = 0.975 (accuracy, token reduction vs. full reasoning). Both
linear runs use lr 1e-4, weight decay 0, alpha 1 (15 epochs). Without `--force`, a mid-chunk stop
uses the latest answer already written. With `--force`, the trace is cut at the stop and the
model writes an answer. From `results/token_probe_linear_relabel/summary.json` and
`results/token_probe_linear_relabel_forced/summary.json`.

| Method | GSM8K | MATH-500 | AIME 2024 |
|---|---|---|---|
| full reasoning | 84.8%, 0% | 85.2%, 0% | 30.0%, 0% |
| strong baseline (probe linear, chunk ends, tau 0.85) | 84.3%, 47% | 82.6%, 37% | 30.0%, 1% |
| token probe linear, no force | 83.9%, 32% | 82.2%, 17% | 30.0%, 0.5% |
| token probe linear, forced | 85.2%, 31% | 82.6%, 18% | 30.0%, 0.3% |
| token probe mlp | | | |
| token probe mlp, forced | | | |

The token probe saves fewer tokens than the chunk-level strong baseline at similar accuracy.
Forcing raises accuracy by 0.4 to 1.3 points at the picked tau, and by up to 10 points at tau 0.9
(GSM8K 72.7% to 80.5%, MATH-500 65.2% to 75.0%), since a forced answer can use reasoning written
after the last stated answer. Looking across tau on test (not a tuned result), the forced probe
at tau 0.95 gets 84.5% with 52% fewer tokens on GSM8K, but dev rejects 0.95 (2.8 points below
full reasoning on dev).

Before the label fix (same settings, tau 0.99 picked on dev): no force 84.1%, 5% / 82.6%, 4%;
forced 84.5%, 5% / 83.4%, 5% (GSM8K / MATH-500), in `results/token_probe_linear{,_forced}/`.
