# Extension: token-level probe for early exit

> **Status: tuned linear and MLP probes have been run with and without `--force`, with fixed
> labels** (see Labels). Dev picks tau 0.95 for the linear probe and 0.99 for the MLP.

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

No model needed (mid-chunk stops use the latest stated answer); `--tune` grid-searches the probe
on dev (27 linear configs, 81 MLP configs) and picks by dev Brier:

```bash
python extensions/token-probe.py --data <cis530 folder> --probe linear --tune \
    --out-dir results/token_probe_linear_tuned
python extensions/token-probe.py --data <cis530 folder> --probe mlp --tune \
    --out-dir results/token_probe_mlp_tuned
```

With forced answers (Mac, MLX), using the configs `--tune` picked:

```bash
python extensions/token-probe.py --data <cis530 folder> --probe linear --lr 1e-4 --weight-decay 1e-4 \
    --alpha 0.5 --tau 0.9 0.95 0.975 0.99 --force --backend mlx \
    --out-dir results/token_probe_linear_tuned_forced
python extensions/token-probe.py --data <cis530 folder> --probe mlp --lr 1e-4 --weight-decay 1e-4 \
    --alpha 1 --hidden 128 --tau 0.9 0.95 0.975 0.99 --force --backend mlx \
    --out-dir results/token_probe_mlp_tuned_forced
```

On an M4: linear `--tune` about 3 minutes, MLP `--tune` about 36 minutes. With `--force`, the
linear run forced 2,945 mid-chunk answers in about 70 minutes and the MLP run 3,987 in about 85
minutes. We sweep only tau >= 0.9 with `--force` because lower tau never comes within 1 point of
full accuracy on dev.

Options: `--probe linear|mlp`, `--tune`, `--alpha`, `--lr`, `--weight-decay`, `--hidden`
(probe settings, as in the strong baseline), `--tau` (taus to sweep), `--consecutive m`
(default 1), `--max-drop`, `--force`, `--backend mlx|vllm`, `--dtype` (vLLM only, default
`half`), `--seed`, `--train` / `--dev` / `--test` (file names under `hidden_tokens/` and
`labeled/`), and for the diagnostics below:

- `--train-on all|chunk-ends`: train on every saved position (default), or only on chunk-end rows,
  the strong baseline's training data. Early stopping uses the same kind of dev rows; tau is
  still picked on the stopping rule's own dev results.
- `--stop-at anywhere|chunk-ends`: stop at any saved position (default), or only at chunk ends,
  using the strong baseline's `simulate_early_exit` (so tokens used is the chunk's `end_token`).
  Not with `--force` or `--consecutive`.
- `--load-probe <dir>/probe.pt`: skip training and reuse a probe saved by an earlier run, so
  several stopping rules share one probe. Every run now saves `<out-dir>/probe.pt` (not in git).

Each run writes `<out-dir>/token_probe_<name>_tau<tau>.jsonl` (predictions for
`eval/score.py`), `<out-dir>/summary.json` (the chosen tau, and dev and test metrics for every
tau) and, with `--force`, `<out-dir>/forced_cache.json` (forced answers, reused across taus and
reruns).

Score one predictions file (probe AUC / ECE / Brier are over positions):

```bash
python eval/score.py --pred results/token_probe_linear_tuned_forced/token_probe_gsm8k_test_tau0.95.jsonl \
    --gold <cis530 folder>/labeled/gsm8k_test.jsonl \
    --out results/token_probe_linear_tuned_forced/token_probe_gsm8k_test_tau0.95.metrics.json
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
| token linear, untuned | 0.790 / 0.117 / 0.198 | 0.751 / 0.091 / 0.199 | 0.647 / 0.216 / 0.129 |
| token linear, tuned | 0.794 / 0.033 / 0.183 | 0.749 / 0.027 / 0.188 | 0.639 / 0.142 / 0.093 |
| token mlp, tuned | 0.821 / 0.120 / 0.187 | 0.775 / 0.079 / 0.189 | 0.635 / 0.209 / 0.126 |

Early exit at the dev-picked tau (accuracy, token reduction vs. full reasoning). Without
`--force`, a mid-chunk stop uses the latest answer already written. With `--force`, the trace is
cut at the stop and the model writes an answer. Configs:

- linear, untuned: lr 1e-4, weight decay 0, alpha 1 (the first version's tune), tau 0.975;
- linear, tuned: lr 1e-4, weight decay 1e-4, alpha 0.5, tau 0.95;
- mlp, tuned: lr 1e-4, weight decay 1e-4, alpha 1, hidden 128, tau 0.99.

From `results/token_probe_{linear_relabel,linear_tuned,mlp_tuned}{,_forced}/summary.json`
(`linear_relabel` is the untuned linear run).

| Method | GSM8K | MATH-500 | AIME 2024 |
|---|---|---|---|
| full reasoning | 84.8%, 0% | 85.2%, 0% | 30.0%, 0% |
| strong baseline (probe linear, chunk ends, tau 0.85) | 84.3%, 47% | 82.6%, 37% | 30.0%, 1% |
| token linear, untuned, no force | 83.9%, 32% | 82.2%, 17% | 30.0%, 0.5% |
| token linear, untuned, forced | 85.2%, 31% | 82.6%, 18% | 30.0%, 0.3% |
| token linear, tuned, no force | 83.0%, 38% | 80.4%, 22% | 30.0%, 0.6% |
| token linear, tuned, forced | 85.2%, 38% | 82.2%, 22% | 30.0%, 0.6% |
| token mlp, tuned, no force | 83.9%, 23% | 83.6%, 13% | 30.0%, 0% |
| token mlp, tuned, forced | 85.4%, 23% | 83.6%, 12% | 30.0%, 0% |

Tuning the linear probe mostly improves calibration (GSM8K ECE 0.117 to 0.033), which lets dev pick
a lower tau: forced, it keeps 85.2% on GSM8K and saves 38% of tokens instead of 31%. The MLP ranks
better (AUC 0.821 vs. 0.794) but is worse calibrated, so dev picks tau 0.99 and it saves fewer
tokens. All token probes still save fewer tokens than the chunk-level strong baseline on GSM8K and
MATH-500. Forcing raises accuracy by up to 2.2 points at the picked tau, and by up to 10 points at
tau 0.9, since a forced answer can use reasoning written after the last stated answer. Nothing
helps on AIME 2024: the probe almost never fires.

Before the label fix (lr 1e-4, weight decay 0, alpha 1, tau 0.99 picked on dev): no force 84.1%, 5% /
82.6%, 4%; forced 84.5%, 5% / 83.4%, 5% (GSM8K / MATH-500), in `results/token_probe_linear{,_forced}/`.

## Diagnostics: why does stopping anywhere save less?

`scripts/run_ext1_diagnostics.sh` trains two linear probes and reuses each (`--load-probe`) under
several stopping rules, without `--force` unless the row says "forced":

- **token probe**: every position (the tuned config above);
- **chunk probe**: chunk-end rows only (`--train-on chunk-ends`, the strong baseline's tuned config
  lr 1e-4, weight decay 1e-3, alpha 2), standardized with chunk-end train statistics.

Each is evaluated stopping anywhere (`--consecutive m`) or only at chunk ends
(`--stop-at chunk-ends`, the strong baseline's rule). Outputs are in `results/ext1/`;
`python results/ext1_table.py` prints this table (accuracy, token reduction at the dev-picked tau):

| trained on | stops at | m | tau | dev | GSM8K | MATH-500 | AIME 2024 |
|---|---|---|---|---|---|---|---|
| chunk ends | chunk ends | 1 | 0.85 | 86.8%, 47% | 84.2%, 47.2% | 82.4%, 36.2% | 33.3%, 3.5% |
| chunk ends | anywhere | 1 | 0.99 | 62.5%, 52% | 74.1%, 38.6% | 45.6%, 56.7% | 10.0%, 59.9% |
| chunk ends | anywhere | 3 | 0.99 | 87.0%, 1% | 84.8%, 0.6% | 84.8%, 1.7% | 30.0%, 0.0% |
| all positions | chunk ends | 1 | 0.7 | 86.2%, 54% | **84.5%, 56.7%** | **82.4%, 37.9%** | 30.0%, 3.0% |
| all positions | anywhere | 1 | 0.95 | 86.8%, 33% | 83.1%, 38.6% | 80.4%, 22.8% | 30.0%, 0.6% |
| all positions | anywhere | 2 | 0.9 | 87.2%, 31% | 84.0%, 34.4% | 82.0%, 21.4% | 30.0%, 0.4% |
| all positions | anywhere | 3 | 0.85 | 86.5%, 27% | 84.2%, 30.8% | 82.0%, 19.4% | 30.0%, 0.5% |
| all positions | anywhere | 4 | 0.8 | 87.0%, 25% | 84.1%, 27.2% | 82.2%, 17.4% | 30.0%, 0.5% |
| all positions | anywhere | 6 | 0.8 | 87.2%, 11% | 84.5%, 11.8% | 84.0%, 7.0% | 30.0%, 0.0% |
| all positions | anywhere | 8 | 0.7 | 86.8%, 15% | 84.5%, 16.3% | 83.0%, 11.2% | 30.0%, 0.0% |
| all positions | anywhere, forced | 1 | 0.95 | 86.5%, 33% | 85.3%, 38.5% | 82.2%, 22.4% | 30.0%, 0.6% |
| all positions | anywhere, forced | 2 | 0.85 | 86.5%, 40% | 85.1%, 44.3% | 81.2%, 28.3% | 30.0%, 1.2% |
| all positions | anywhere, forced | 3 | 0.8 | 86.25%, 38% | 85.4%, 38.9% | 81.4%, 26.2% | 30.0%, 1.0% |
| all positions | anywhere, forced | 4 | 0.8 | 86.75%, 25% | 84.9%, 27.2% | 82.8%, 17.4% | 30.0%, 0.5% |

Full reasoning: dev 87.25%, GSM8K 84.8%, MATH-500 85.2%, AIME 30.0%. The first row reproduces the
strong baseline (84.3%, 47% / 82.6%, 37% in `results/probe_linear`) from `hidden_tokens/`.

- **Training on every position helps; stopping anywhere hurts.** The token probe restricted to
  chunk ends is the best method we have: on GSM8K it saves 57% of tokens at 84.5% against the
  chunk probe's 47% at 84.2%, and its test curve is above the chunk probe's at every operating
  point (e.g. 85.0% at 48% vs. 84.7% at 39%; `results/figures/tradeoff.png`). On MATH-500 the gain is small (37.9% vs.
  36.2% at the picked tau, 84.2% at 24% vs. 84.0% at 14% at tau 0.9). The same probe allowed to
  stop anywhere needs tau 0.95 to keep dev accuracy and saves only 39% / 23%.
- **Requiring m confident positions in a row does not fix it.** Larger m lets dev pick a lower tau
  but saves fewer tokens at every m > 1. (An earlier sweep with a separately trained probe, whose
  dev loss differed in the fourth decimal, had m = 3 slightly ahead of m = 1. Here dev's pick moves
  by one tau step and the gain disappears: tau picking near the 1-point line is noisy at this dev
  size, 400 questions.)
- **Forcing an answer at the stop helps, but not enough.** The "forced" rows reuse one token probe
  (`results/ext1/token_forced_m1/probe.pt`, tuned config, tau grid extended down to 0.7) with
  `--force --backend mlx`. Forcing fixes stops made before any answer is written, so m = 2 and 3
  now beat m = 1: m = 2 saves 44% on GSM8K (85.1%) and 28% on MATH-500 (81.2%), against 34% / 21%
  without forcing. It still saves less than stopping only at chunk ends (57% / 38%), which needs
  no forcing.
- **A chunk-trained probe cannot stop anywhere.** It has never seen mid-chunk states: at m = 1 it
  fires early and loses 10 to 40 points, and at m = 3 dev picks tau 0.99 and it saves nothing.

### Where do anywhere-stops go wrong?

`python results/ext1_stop_analysis.py --data <cis530 folder>` sorts each test stop of the token
probe (anywhere, m = 1) by where it lands (`results/ext1/stop_analysis.json`):

| GSM8K / MATH-500 | tau 0.7 share, accuracy | tau 0.95 share, accuracy |
|---|---|---|
| chunk end | 37.8%, 90.6% / 19.2%, 92.7% | 31.7%, 89.7% / 27.4%, 94.9% |
| mid-chunk, earlier answer returned | 31.0%, 65.3% / 30.6%, 75.2% | 45.9%, 89.8% / 39.8%, 92.5% |
| mid-chunk, no answer written yet | 31.1%, 0% / 48.2%, 0% | 1.6%, 0% / 3.4%, 0% |
| never fires | 0.2% / 2.0% | 20.8%, 64.6% / 29.4%, 59.9% |

A trace has a median of 150 (GSM8K) or 287 (MATH-500) scored positions but only 5 or 6 chunk
ends. At tau 0.7, the tau that works for chunk-end stops, a third of GSM8K traces and half of
MATH-500 traces stop before any answer is written, although those positions are labeled 0. The
probe reads "this reasoning is heading to a correct answer" before the answer exists (as Zhang et
al. also report), and with 30 times more chances to fire, those positions trigger first. Dev must
then raise tau to 0.95, which also suppresses good chunk-end stops: 21% to 29% of traces never
stop.
