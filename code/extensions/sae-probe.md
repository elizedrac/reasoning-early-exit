# Extension 2: early-exit probe on SAE features

## Idea
The strong baseline (`baselines/strong-baseline.py`) trains a probe on the last-layer hidden state
at each chunk end. This extension replaces the probe's inputs with sparse autoencoder (SAE)
features. The SAE only builds the inputs: the stopping rule (`simulate_early_exit`, stop at the
first chunk end with score >= tau), the tau rule (largest dev token reduction within 1 point of
full-reasoning dev accuracy) and the metrics are the strong baseline's.

SAE: `EleutherAI/sae-DeepSeek-R1-Distill-Qwen-1.5B-65k`, one TopK SAE per decoder layer (65,536
latents, k = 32 active per token), trained on fineweb-edu. Each SAE is trained on the output of
that layer's MLP block (hookpoint `layers.N.mlp`; in sparsify's trainer a forward hook on that
module reads its outputs), not on the residual stream, so we extract MLP outputs instead of
reusing `hidden/`.

To see whether the SAE itself helps, each SAE probe is compared with a plain linear probe on the
raw MLP output of the same layer.

## Data
MLP outputs of decoder layers 8, 16 and 24 (early, middle, late, evenly spaced), one forward pass
per trace, at the same chunk-end positions as `hidden/` (same rows, same order). Prior work finds
intermediate layers often give the strongest linear features (Skean et al. 2025), so we probed
layers 8, 16 and 24. In our data, probe quality is flat from layer 16 to the final hidden state
(GSM8K AUC 0.855, 0.851, 0.856), which the strong baseline already uses, so we skipped layer 27.

Layer 27 was checked on 20 gsm8k_dev traces (197 rows, `results/sae/layer27_check.json`). It has
larger values than layer 24 (largest |value| per vector is a median 40x the typical value vs. 8x;
largest overall 286 vs. 68), but no dimension ever exceeds 100x the median, so the probes'
standardization handles it. The SAE explains 49% of the variance vs. 33% at layer 24, but mostly
from 5 high-variance dimensions: leaving those out of the error, it is 30% vs. 24%.

Extraction:

```bash
python scripts/extract_hidden.py --mlp-layers 8 16 24 --device mps \
    --traces <cis530 folder>/labeled/gsm8k_train.jsonl --out-dir <cis530 folder>/mlp/gsm8k_train
```

Run for all seven splits. Output is in `cis530/mlp/` (about 390 MB) and `cis530/sae/L<N>/` (about 26 MB,
encoded latents: indices and values of the 32 active latents per row). Traces are not
regenerated.

## Reconstruction check
Fraction of variance unexplained (FVU) when the SAE reconstructs our vectors
(`results/sae/reconstruction_train.json`, all 20,873 train chunk ends; 0 is perfect):

| layer | FVU | mean cosine(x, x_hat) |
|---|---|---|
| 8 | 0.742 | 0.62 |
| 16 | 0.665 | 0.66 |
| 24 | 0.628 | 0.76 |

The SAE explains only 26% to 37% of the variance. The hook is right: on 1,023 tokens of plain
English and of a trace, the MLP output gives FVU 0.34 to 0.63, while the MLP input and the residual
stream give FVU above 1 (worse than predicting the mean). So the SAE is weak even on text like its
training data (the model card reports no FVU), and weaker still at chunk ends. Moving to the last
non-blank token barely changed reconstruction (layer 24 FVU 0.671 to 0.663, on 197 gsm8k_dev rows),
because the tokenizer usually merges the period and the blank line into one token (".\n\n" in 154
of 197 rows). That rules out token position as the reason the SAE fits poorly
(`results/sae/position_check.json`); we kept chunk-end positions.

## Probes
- **SAE probe**: L1-regularized logistic regression (scikit-learn, liblinear) on the 65,536 SAE
  latents, each scaled by its train std (no centering, so inputs stay sparse). Class weight
  alpha * #neg / #pos for the positive class, as in the baseline. Grid: C in {0.003, 0.01, 0.03,
  0.1, 0.3} x alpha in {0.5, 1, 2}, picked by dev Brier.
- **Raw-MLP probe**: the strong baseline's linear probe and grid (27 configs, Adam, weighted BCE,
  early stopping), on the standardized MLP output, picked by dev Brier.

## How to run

```bash
python extensions/sae-probe.py check  --data <cis530 folder> --layers 8 16 24 --names gsm8k_train math_train \
    --out results/sae/reconstruction_train.json
python extensions/sae-probe.py encode --data <cis530 folder> --layers 8 16 24
python extensions/sae-probe.py train  --data <cis530 folder> --layer 24 --features sae --tune --out-dir results/sae/sae_L24
python extensions/sae-probe.py train  --data <cis530 folder> --layer 24 --features mlp --tune --out-dir results/sae/mlp_L24
```

Same for layers 8 and 16. `--write-preds` also writes per-tau predictions for `eval/score.py`.
Each run writes `summary.json` (grid, chosen config and tau, dev and test metrics for every tau;
for `--features sae` also the top 10 latents with snippets) and `train.log`.

Run times on an M4: extraction about 5 hours of MPS time for all splits (one pass, three layers);
encoding about 1 minute for all layers; each probe 0.3 to 0.5 minutes including its grid.

## Results

Early exit at the dev-picked tau (accuracy, token reduction vs. full reasoning). Full reasoning:
GSM8K 84.8%, MATH-500 85.2%, AIME 2024 30.0%.

| Method | tau | dev Brier | GSM8K | MATH-500 | AIME 2024 |
|---|---|---|---|---|---|
| strong baseline (h28, linear) | 0.85 | 0.140 | 84.3%, 47% | 82.6%, 37% | 30.0%, 1% |
| SAE L8 | 0.85 | 0.170 | 82.4%, 50% | 82.4%, 39% | 30.0%, 3% |
| raw MLP L8 | 0.9 | 0.164 | 84.6%, 34% | 83.0%, 24% | 30.0%, 1% |
| SAE L16 | 0.9 | 0.153 | 84.8%, 46% | 83.0%, 31% | 30.0%, 1% |
| raw MLP L16 | 0.85 | 0.142 | 84.2%, 49% | 81.8%, 39% | 26.7%, 5% |
| SAE L24 | 0.9 | 0.152 | 84.8%, 45% | 83.2%, 28% | 30.0%, 2% |
| raw MLP L24 | 0.9 | 0.143 | 84.8%, 37% | 83.4%, 28% | 30.0%, 4% |

Chunk-level probe quality on test (AUC / ECE / Brier):

| Method | GSM8K | MATH-500 | AIME 2024 |
|---|---|---|---|
| strong baseline (h28, linear) | 0.856 / 0.037 / 0.149 | 0.795 / 0.076 / 0.194 | 0.765 / 0.082 / 0.162 |
| SAE L8 | 0.787 / 0.055 / 0.182 | 0.772 / 0.084 / 0.197 | 0.763 / 0.205 / 0.208 |
| raw MLP L8 | 0.809 / 0.040 / 0.173 | 0.794 / 0.100 / 0.192 | 0.776 / 0.081 / 0.167 |
| SAE L16 | 0.829 / 0.065 / 0.167 | 0.767 / 0.065 / 0.195 | 0.784 / 0.193 / 0.191 |
| raw MLP L16 | 0.855 / 0.044 / 0.150 | 0.813 / 0.071 / 0.182 | 0.721 / 0.102 / 0.193 |
| SAE L24 | 0.830 / 0.063 / 0.165 | 0.753 / 0.071 / 0.200 | 0.787 / 0.191 / 0.193 |
| raw MLP L24 | 0.853 / 0.031 / 0.150 | 0.792 / 0.083 / 0.194 | 0.794 / 0.082 / 0.164 |

From `results/sae/{sae,mlp}_L{8,16,24}/summary.json` and `results/probe_linear/summary.json`.

## Discussion
- **The SAE does not help the probe.** At every layer the SAE probe has a worse dev Brier and a
  lower GSM8K AUC than the raw-MLP probe at the same layer (e.g. layer 24: 0.152 vs. 0.143, AUC 0.830
  vs. 0.853). With the SAE explaining only about a third of the variance, the 32 active latents
  drop information the linear probe can use.
- **Early-exit results are close and noisy.** The SAE L24 probe keeps full GSM8K accuracy (84.8%)
  while saving 45% of tokens, more than raw MLP L24 (37%) at the same tau, but this comes from where
  the tau grid lands, not from better ranking. No SAE or MLP probe clearly beats the strong
  baseline: raw MLP L16 is closest (84.2%, 49% / 81.8%, 39%) and loses one AIME question.
- **The best SAE probe is sparse**: SAE L24 (lowest dev Brier among SAE probes, C 0.01, alpha 2)
  uses 825 of 65,536 latents.

## Follow-up: same trainer, wider alpha grid
Two checks on the comparison above (CPU only, saved features):

- **Same trainer.** The raw-MLP probe above uses the baseline's torch trainer, the SAE probe
  scikit-learn. `--features mlp --trainer sklearn` trains the SAE probe's L1 logistic regression
  (same C x alpha grid) on the standardized raw MLP output (`results/sae/mlp_sk_L{8,16,24}/`).
- **Wider alpha grid.** Dev picked alpha 2, the top of the grid, for every probe. `--alphas 0.5 1 2
  4 8` reruns the SAE probes (`results/sae/sae_L{8,16,24}_wide/`), the torch raw-MLP probes
  (`results/sae/mlp_L{8,16,24}_wide/`) and the strong baseline (`sae-probe.py baseline`, which runs
  `baselines/strong-baseline.py --tune` with that alpha grid; `results/probe_linear_wide/`).

```bash
python extensions/sae-probe.py train --data <cis530 folder> --layer 24 --features mlp --trainer sklearn --tune \
    --out-dir results/sae/mlp_sk_L24
python extensions/sae-probe.py train --data <cis530 folder> --layer 24 --features sae --tune --alphas 0.5 1 2 4 8 \
    --out-dir results/sae/sae_L24_wide
python extensions/sae-probe.py baseline --data <cis530 folder> --alphas 0.5 1 2 4 8 --out-dir results/probe_linear_wide
```

Each run takes 1 to 2.5 minutes on CPU.

| Method | picked config | tau | dev Brier | GSM8K | MATH-500 | AIME 2024 |
|---|---|---|---|---|---|---|
| strong baseline, wide alpha | lr 1e-4, wd 0, alpha 2 | 0.85 | 0.140 | 84.3%, 47% | 82.6%, 37% | 30.0%, 1% |
| SAE L8, wide alpha | C 0.01, alpha 2 | 0.85 | 0.170 | 82.4%, 50% | 82.4%, 39% | 30.0%, 3% |
| raw MLP L8 torch, wide alpha | lr 1e-4, wd 0, alpha 2 | 0.9 | 0.164 | 84.6%, 34% | 83.0%, 24% | 30.0%, 1% |
| raw MLP L8 sklearn L1 | C 0.01, alpha 2 (293 weights) | 0.9 | 0.159 | 84.7%, 37% | 82.4%, 24% | 30.0%, 1% |
| SAE L16, wide alpha | C 0.01, alpha 2 | 0.9 | 0.153 | 84.8%, 46% | 83.0%, 31% | 30.0%, 1% |
| raw MLP L16 torch, wide alpha | lr 1e-3, wd 1e-3, alpha 2 | 0.85 | 0.142 | 84.2%, 49% | 81.8%, 39% | 26.7%, 5% |
| raw MLP L16 sklearn L1 | C 0.01, alpha 2 (329 weights) | 0.9 | 0.136 | 84.8%, 43% | 82.4%, 29% | 30.0%, 1% |
| SAE L24, wide alpha | C 0.01, alpha 2 | 0.9 | 0.152 | 84.8%, 45% | 83.2%, 28% | 30.0%, 2% |
| raw MLP L24 torch, wide alpha | lr 1e-4, wd 1e-3, alpha 2 | 0.9 | 0.143 | 84.8%, 37% | 83.4%, 28% | 30.0%, 4% |
| raw MLP L24 sklearn L1 | C 0.01, alpha 2 (190 weights) | 0.9 | 0.138 | 85.1%, 44% | 82.4%, 31% | 30.0%, 2% |

Test AUC / ECE / Brier for the new probes (the wide-alpha runs match the tables above, since they
pick the same alpha):

| Method | GSM8K | MATH-500 | AIME 2024 |
|---|---|---|---|
| strong baseline, wide alpha | 0.856 / 0.038 / 0.149 | 0.795 / 0.076 / 0.194 | 0.764 / 0.080 / 0.162 |
| raw MLP L8 sklearn L1 | 0.817 / 0.060 / 0.171 | 0.785 / 0.081 / 0.195 | 0.771 / 0.148 / 0.183 |
| raw MLP L16 sklearn L1 | 0.855 / 0.058 / 0.152 | 0.809 / 0.062 / 0.184 | 0.776 / 0.123 / 0.173 |
| raw MLP L24 sklearn L1 | 0.851 / 0.047 / 0.151 | 0.797 / 0.068 / 0.191 | 0.787 / 0.131 / 0.171 |

- **alpha 2 is a real optimum, not a grid edge.** With alpha 4 and 8 added, every probe still
  picks alpha 2; dev Brier rises on both sides (e.g. strong baseline 0.148 / 0.140 / 0.146 at
  alpha 1 / 2 / 4). So all results above stand. The wide strong-baseline run picks weight decay 0
  instead of 1e-3, a near tie (dev Brier 0.13981 vs. 0.14065), with the same test results.
- **With the same trainer, the SAE still loses.** At every layer the L1 probe on the raw MLP output
  has a lower dev Brier (0.159 / 0.136 / 0.138) and a higher GSM8K AUC than the L1 probe on SAE
  latents (0.170 / 0.153 / 0.152), using a few hundred of 1,536 dimensions. It also removes the
  token-saving gap noted above: at layer 24, raw MLP saves 44% of GSM8K tokens at 85.1% vs. the
  SAE's 45% at 84.8%. The raw MLP L1 probes at layers 16 and 24 reach a slightly lower dev Brier
  than the strong baseline (0.136 / 0.138 vs. 0.140) but save fewer tokens on MATH-500 (29% / 31%
  vs. 37%) at the dev-picked tau.

### Top 10 latents of the SAE L24 probe (tentative)
These readings are tentative: the SAE reconstructs these vectors poorly, and each label comes from
the three chunk endings where the latent fires most (all splits), listed in
`results/sae/sae_L24/summary.json`. "fires" is the share of chunk ends where the latent is active;
"correct" is the share of those chunks whose answer is correct.

| latent | weight | fires | correct | what the top chunk endings look like |
|---|---|---|---|---|
| 35610 | +0.56 | 46% | 78% | a simple computation finished and stated ("So, James has 43 Oreos.") |
| 12277 | -0.55 | 1.4% | 0% | repetition loop ("Wait, 8*80 is 640? Wait, 8*80 is 640? ...") |
| 49974 | +0.38 | 4.1% | 78% | checking by a second method ("So, same answer.", "Yes, that's correct.") |
| 27124 | +0.31 | 3.9% | 76% | short tally of totals ("Total: 40+8=48.") |
| 51528 | -0.24 | 0.3% | 0% | open uncertainty ("perhaps the answer is 18. But I'm not sure.") |
| 57762 | +0.17 | 8.9% | 90% | "**Final Answer** \boxed{...}" |
| 10969 | +0.16 | 49% | 73% | end of a sentence stating an intermediate result (broad) |
| 44970 | +0.15 | 51% | 69% | result stated as a question ("So, is it 3 slices left?") (broad) |
| 60330 | +0.14 | 1.5% | 90% | re-adding or double-checking steps (mixed) |
| 20953 | -0.14 | 11% | 40% | approximate or near-miss reasoning ("which is close", "perhaps") |

Positive latents mark a finished, checked or boxed answer; negative ones mark repetition loops and
stated uncertainty, which fits the probe's job.
