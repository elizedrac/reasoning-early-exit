# Milestone 3 Writeup (DRAFT)

Team: Maya Kfir, Elize Dracopoulos, Derrick Vincent, and Lukas Sjoborg

> Draft for the team to edit. Numbers come from `results/` in the repo (see Reproducing). Items
> marked TODO still need a decision or a run.

## Recap

We study early exit for DeepSeek-R1-Distill-Qwen-1.5B (temperature 0.6, top-p 0.95, 16,384-token
limit) on GSM8K, MATH-500 and AIME 2024. Each trace is split into chunks at reflection markers, each
chunk's stated answer is labeled correct or incorrect with math-verify, and a probe on the
last-layer hidden state predicts whether the current answer is correct. Reasoning stops at the first
position whose probe score reaches τ, and τ is the largest-saving value whose dev accuracy is within
1 point of full reasoning. Metrics (accuracy, token reduction, ROC-AUC, ECE, Brier) and the simple and
strong baselines are unchanged from Milestone 2.

Table 1. Baselines on the test sets (accuracy, token reduction vs. full reasoning).

| Method | GSM8K | MATH-500 | AIME 2024 |
|---|---|---|---|
| Full reasoning | 84.8%, 0% | 85.2%, 0% | 30.0%, 0% |
| First answer | 71.8%, 77% | 73.0%, 70% | 13.3%, 61% |
| Budget 2,048 | 82.5%, 38% | 73.0%, 62% | 6.7%, 83% |
| Strong baseline: chunk probe, linear (τ = 0.85) | 84.3%, 47% | 82.6%, 37% | 30.0%, 1% |
| Strong baseline: chunk probe, MLP (τ = 0.85) | 84.5%, 49% | 81.6%, 41% | 30.0%, 4% |

## Extension 1: a token-level probe

**Motivation.** The strong baseline can only stop at the end of a chunk that states an answer, so it
must wait for the next reflection marker even when the model's hidden state already signals that it
is done. Test chunks average 221 tokens on GSM8K and 369 on MATH-500 (medians 146 and 166). A probe that reads the hidden state every few tokens could stop
inside a chunk and save more tokens at the same accuracy, with lower latency to the exit decision.
This is the finer-grained direction taken by LYNX (2025), which probes at "hmm"/"wait" cues, and
Reasoning Theater (2026), which probes at every position.

**Data.** We save the last-layer hidden state every 8 generated tokens inside each labeled chunk,
plus one at each chunk's end (`scripts/extract_hidden.py --every 8`): about 793K train positions
(GSM8K and MATH train) and 157K dev, about 1.65M positions and 4.6 GB with the test sets.

**Labels.** Each position is labeled by whether the answer *already written* at that point is
correct: at a chunk end, that chunk's own answer; mid-chunk, the latest answer whose chunk has
ended; before any answer, 0, since stopping there returns nothing. Our first version gave every
position its chunk's label, i.e. the answer the chunk would state later. That probe learned to
fire before any answer existed (23% of GSM8K stops at τ = 0.9 were in the first 64 tokens), so dev
had to pick τ = 0.99 and saved only 5% of tokens. With written-answer labels, 0.2% of stops come
that early. 39% of training positions are labeled correct, against 63% of chunk ends.

**Probe and stopping rule.** The probe, standardization, loss and grid search are the strong
baseline's (`baselines/strong-baseline.py`), and τ is picked on dev the same way. We stop at the
first position with score ≥ τ; with `--consecutive m`, at the first position where the last m
scores are all ≥ τ. A stop at a chunk end returns that chunk's answer. A stop mid-chunk returns
the latest written answer, or, with `--force`, we cut the trace there and make the model answer.

### Results

Table 2. Probe quality at every saved position (ROC-AUC / ECE / Brier against written-answer
labels). Not comparable to Milestone 2's one-row-per-chunk numbers.

| Probe | GSM8K | MATH-500 | AIME 2024 |
|---|---|---|---|
| token linear, tuned | 0.794 / 0.033 / 0.183 | 0.749 / 0.027 / 0.188 | 0.639 / 0.142 / 0.093 |
| token MLP, tuned | 0.821 / 0.120 / 0.187 | 0.775 / 0.079 / 0.189 | 0.635 / 0.209 / 0.126 |

Table 3. Early exit at the dev-picked τ (accuracy, token reduction).

| Method | GSM8K | MATH-500 | AIME 2024 |
|---|---|---|---|
| Strong baseline (chunk probe, linear, τ = 0.85) | 84.3%, 47% | 82.6%, 37% | 30.0%, 1% |
| Token linear, τ = 0.95, latest answer | 83.0%, 38% | 80.4%, 22% | 30.0%, 0.6% |
| Token linear, τ = 0.95, forced | 85.2%, 38% | 82.2%, 22% | 30.0%, 0.6% |
| Token MLP, τ = 0.99, latest answer | 83.9%, 23% | 83.6%, 13% | 30.0%, 0% |
| Token MLP, τ = 0.99, forced | 85.4%, 23% | 83.6%, 12% | 30.0%, 0% |

Stopping anywhere does not beat the chunk-level probe. The tuned linear token probe keeps GSM8K
accuracy (85.2% forced) but saves 38% of tokens against the strong baseline's 47%, and 22% against
37% on MATH-500. The MLP ranks better (AUC 0.821) but is worse calibrated, so dev picks τ = 0.99 and
it saves even less. Forcing an answer at a mid-chunk stop adds up to 2.2 points at the picked τ,
because the forced answer can use reasoning written after the last stated answer. Nothing helps on
AIME, where the probe almost never fires.

### Why does stopping anywhere save less?

We tested two explanations, using one trained token probe and one chunk probe throughout
(`scripts/run_ext1_diagnostics.sh`, no forcing).

1. *Isolated false positives.* With hundreds of scored positions per trace instead of a handful,
   a single noisy spike above τ is enough to stop. If so, requiring m confident positions in a row
   should let dev pick a lower τ and save more.
2. *Training data vs. stopping positions.* The token probe differs from the chunk probe in two
   ways at once: what it is trained on (every position) and where it may stop (anywhere). We cross
   the two.

Table 4. Diagnostics: test accuracy and token reduction at the dev-picked τ. Full reasoning:
GSM8K 84.8%, MATH-500 85.2%, AIME 30.0%.

| Trained on | Stops at | m | τ | GSM8K | MATH-500 | AIME 2024 |
|---|---|---|---|---|---|---|
| chunk ends | chunk ends (= strong baseline) | 1 | 0.85 | 84.2%, 47% | 82.4%, 36% | 33.3%, 4% |
| chunk ends | anywhere | 1 | 0.99 | 74.1%, 39% | 45.6%, 57% | 10.0%, 60% |
| chunk ends | anywhere | 3 | 0.99 | 84.8%, 1% | 84.8%, 2% | 30.0%, 0% |
| **every position** | **chunk ends** | 1 | 0.7 | **84.5%, 57%** | **82.4%, 38%** | 30.0%, 3% |
| every position | anywhere | 1 | 0.95 | 83.1%, 39% | 80.4%, 23% | 30.0%, 1% |
| every position | anywhere | 2 | 0.9 | 84.0%, 34% | 82.0%, 21% | 30.0%, 0% |
| every position | anywhere | 3 | 0.85 | 84.2%, 31% | 82.0%, 19% | 30.0%, 1% |
| every position | anywhere | 4 | 0.8 | 84.1%, 27% | 82.2%, 17% | 30.0%, 1% |

**Findings.** (1) Requiring consecutive confident positions does not help: a larger m lets dev pick
a lower τ, but every m > 1 saves fewer tokens than m = 1 (m = 6 and 8 save 12% to 16% on GSM8K).
Isolated spikes are not the main problem. (2) Training on every position *helps*: the token probe
restricted to chunk-end stops is our best method. On GSM8K it saves 57% of tokens at 84.5%, against
47% at 84.2% for the strong baseline, and its accuracy-vs-savings curve is above the strong
baseline's at every operating point (Figure 1). On MATH-500 the gain is small (38% vs. 36% at the
picked τ; 24% vs. 14% at 84.2% vs. 84.0% accuracy, τ = 0.9). (3) Stopping *anywhere* is what hurts.
The same probe allowed to stop at any position needs τ = 0.95 and saves 39% / 23%. A probe trained
only on chunk ends cannot be used mid-chunk at all: it has never seen those states and loses 10 to
40 points.

TODO (figure): `results/figures/tradeoff.png` as Figure 1, with the cyan "token probe, chunk-end
stops" curve.

### Error analysis

Why does stopping anywhere fail? Table 5 sorts each test stop of the token probe (anywhere, m = 1)
by where it lands, at τ = 0.7 (the τ that works for chunk-end stops) and τ = 0.95 (the τ dev picks
for anywhere-stops).

Table 5. Share of test traces and accuracy by stop type, GSM8K / MATH-500.

| Stop type | τ = 0.7 | τ = 0.95 |
|---|---|---|
| chunk end | 38%, 91% acc / 19%, 93% | 32%, 90% / 27%, 95% |
| mid-chunk, earlier answer returned | 31%, 65% / 31%, 75% | 46%, 90% / 40%, 93% |
| mid-chunk, no answer written yet | 31%, 0% / 48%, 0% | 2%, 0% / 3%, 0% |
| never fires (full reasoning) | 0.2% / 2% | 21%, 65% / 29%, 60% |

A trace has a median of 150 scored positions on GSM8K (287 on MATH-500) but only 5 (6) chunk ends.
At τ = 0.7, a third of GSM8K traces and half of MATH-500 traces stop before the model has written
any answer, even though such positions are labeled 0 in training. The probe seems to read "this
reasoning is heading to a correct answer" before the answer exists, consistent with Zhang et al.'s
finding that probes predict correctness ahead of the answer. With 30 times as many chances to fire,
these positions trigger first. Dev then has to raise τ to 0.95, which removes those stops but also
suppresses good ones: 21% to 29% of traces never stop. Mid-chunk stops after an earlier answer are wrong
25% to 35% of the time at τ = 0.7, against 7% to 9% for chunk-end stops, often because the model was
about to revise that answer. This is the case where forcing the model to answer helps (up to +2.2 points at the picked τ, +10 at τ = 0.9).

TODO: two or three qualitative examples (a no-answer stop and a stale-answer stop), e.g. from
`results/ext1/token_m1/token_probe_gsm8k_test_tau0.7.jsonl`.

### Comparison with LYNX (stage 1)

LYNX (Akgül et al. 2025) also probes at reflection cues ("hmm", "wait", "alternatively"), labels
each cue by whether an answer forced there is correct, and exits when the score passes a
split-conformal threshold for a confidence level c. As a first step we ran its MLP probe and its
threshold rule on our chunk ends, which are the cue positions right after a stated answer, with
our labels and last-layer features (`extensions/lynx.py`, details in `extensions/lynx.md`).

Table 6. Test accuracy and token reduction.

| Probe | Threshold | GSM8K | MATH-500 |
|---|---|---|---|
| LYNX MLP | LYNX c = 0.95 | 84.4%, 44% | 82.4%, 36% |
| LYNX MLP | LYNX c = 0.90 | 84.2%, 55% | 81.4%, 47% |
| ours, token-trained linear | LYNX c = 0.95 | 85.6%, 39% | 84.0%, 25% |
| ours, token-trained linear | our dev rule | 84.5%, 57% | 82.4%, 38% |
| Largest saving within 1 pt (τ chosen on test) | LYNX MLP / ours, token-trained / ours, chunk-trained | 58% / 62% / 52% | 19% / 24% / 6% |

Our token-trained probe has the best accuracy-vs-savings curve, ahead of LYNX's MLP, which in turn
beats our chunk-trained linear probe. LYNX's conformal rule at c = 0.90 to 0.95 lands near our
dev-accuracy rule. Two caveats about LYNX itself. Its printed threshold formula runs in the
opposite direction from its text and Table 2; its code uses a two-sided rule that does match the
table, and we use that. And c is not the accuracy of exits: at c = 0.97, 90% to 96% of our exits
are correct. Stage 2, forced-answer labels at every cue from three layers, needs about 122K forced
decodes on a GPU. It is the direct test of whether forced labels fix the early firing in Table 5.

### Discussion

The extension's original hypothesis, that stopping mid-chunk would save more tokens, is not
supported: the hidden state's "correct" signal arrives before the answer is written, so a
fine-grained stopping rule fires when there is nothing yet to return. But the denser training data
is useful on its own. A probe trained on 793K positions instead of 21K chunk ends gives better
stopping decisions at chunk ends and lets dev pick τ = 0.7 instead of 0.85, saving 10 more points of tokens on GSM8K at no
accuracy cost. The natural next method combines the two: train on every position, stop only where
an answer has been written (chunk ends, or answer-bearing cue tokens as in LYNX), and force an answer
when the probe fires early. On AIME 2024 no variant helps; the probe almost never becomes
confident on problems this hard.

Caveats: τ is picked on 400 dev questions, so picks near the 1-point line are noisy (an earlier run
with a separately trained probe had m = 3 slightly ahead of m = 1). All diagnostic rows use the
latest written answer, not forced answers.

## Next steps

1. **LYNX stage 2.** Hidden states at every cue (layers 9, 16, 28) and forced-answer labels at
   every cue, on a Colab GPU; then LYNX's full method against our token probe on the same traces.
2. **Build on the chunk-end result.** Train on every position and stop at chunk ends as the main
   method; try the MLP probe and forced answers when it fires before an answer is written.
3. **Extension 2 (Milestone 4).** TODO: SAE-feature probes with EleutherAI's public SAE for
   R1-Distill-Qwen-1.5B, or whether the probe's correctness direction relates to the model's own
   stopping signal.

## Reproducing

All commands are in `extensions/token-probe.md`. The data (`cis530/labeled/`,
`cis530/hidden_tokens/`) is in the shared Drive.

```bash
D=<cis530 folder> bash scripts/run_ext1_diagnostics.sh   # Table 4, about 25 minutes on a laptop
python results/ext1_table.py
python results/ext1_stop_analysis.py --data <cis530 folder>
```

Repo: https://github.com/elizedrac/reasoning-early-exit
