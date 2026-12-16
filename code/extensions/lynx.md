# Comparison with LYNX

> **Status: stage 1 done** (LYNX's probe and threshold rule on our chunk-end cues).
> Stage 2 (every cue, forced-answer labels, three layers) needs a GPU; see the end.

LYNX (Akgül et al. 2025, "Learning Dynamic Exits for Confidence-Controlled Reasoning",
arXiv 2512.05325, code at github.com/farukakgul/LYNX) is the closest prior work. It:

- reads hidden states at reflection cues ("hmm", "wait", "alternatively"; the code matches them as
  lowercase substrings) at the cue token itself, from layers 9, 16 and 28 concatenated (for
  R1-Distill-Qwen-1.5B);
- labels each cue by whether an answer **forced** there (`</think> Final Answer: \boxed{`, greedy)
  is correct, and trains an MLP (hidden 256 and 64) on Hendrycks MATH;
- exits at the first cue that passes a split-conformal threshold for a confidence level c, and
  forces the answer there.

## Stage 1: what we ran

`extensions/lynx.py` keeps LYNX's probe and threshold rule and changes the positions, labels and
features to what we already have:

| | LYNX | stage 1 |
|---|---|---|
| positions | every cue | our chunk ends: the token before a cue, and only cues right after a stated answer (9% to 53% of cues) |
| label | answer forced at the cue is correct | the chunk's stated answer is correct |
| features | layers 9 + 16 + 28 | layer 28 |
| probe | MLP 256-64, class-balanced BCE, Adam 1e-3, wd 1e-4 | same, early-stopped on 10% of train questions |
| calibration | 1,400 held-out MATH problems | our dev set (400 questions, 4,254 chunk ends) |
| exit | forced answer, its tokens counted | the chunk's answer, no forcing |

We compare three probes: LYNX's MLP, our token-trained linear probe and our chunk-trained linear
probe (`results/ext1/*/probe.pt`), each under LYNX's threshold and under our dev-accuracy rule.

```bash
python extensions/lynx.py --data <cis530 folder> --out results/lynx/summary.json \
    --our-probes results/ext1/token_m1/probe.pt results/ext1/chunk_chunkend/probe.pt
```

About 5 minutes on an M3. `scripts/run_ext1_diagnostics.sh` must run first, to create the two
`probe.pt` files.

## The threshold rule: paper and code disagree

- **Paper (Eq. 10 to 12, delta = 1 - c):** q is the (1 - delta) quantile of 1 - p over *correct*
  calibration cues; exit iff 1 - p <= q. This guarantees that a correct cue passes with probability
  at least c. A higher c therefore gives a *lower* threshold and *more* exits, the opposite of the
  paper's text ("higher c means more conservative exits") and of its Table 2.
- **Code (`calibrate_conformal.py`, `utils.predictive_set_binary`):** exit iff the binary conformal
  set is {1}: 1 - p <= q_pos *and* p > q_neg, where q_neg is the (1 - delta) quantile of p over
  *incorrect* cues. The q_neg term usually binds, so a higher c is stricter, which matches Table 2;
  it bounds the chance that an incorrect cue passes by delta. The code takes delta directly (the
  README uses 0.03) and is not monotone in c: at c = 0.7 the q_pos term binds and the threshold
  goes back up.

We implement both. The paper's rule exits far too early on our data (GSM8K 76% to 79% at c = 0.95
to 0.97), so the rows below use the code's rule.

## Results

Test accuracy and token reduction (full reasoning: GSM8K 84.8%, MATH-500 85.2%, AIME 30.0%).
From `results/lynx/summary.json`. The LYNX MLP is retrained on each run, so its rows move: in a second
run its c = 0.97 savings on GSM8K and MATH-500 were 2 to 3 points lower (other rows in this table
moved by less than 1 point), and its best MATH-500 saving in the second table was 14%, not 19%. Our
probes' rows reproduce exactly.

| Probe | Threshold | GSM8K | MATH-500 | AIME 2024 |
|---|---|---|---|---|
| LYNX MLP | LYNX c = 0.97 | 85.0%, 34% | 83.2%, 28% | 30.0%, 1% |
| LYNX MLP | LYNX c = 0.95 | 84.4%, 44% | 82.4%, 36% | 30.0%, 2% |
| LYNX MLP | LYNX c = 0.90 | 84.2%, 55% | 81.4%, 47% | 33.3%, 7% |
| LYNX MLP | our dev rule (tau 0.7) | 84.2%, 49% | 81.6%, 42% | 30.0%, 2% |
| ours, token-trained linear | LYNX c = 0.95 | **85.6%, 39%** | **84.0%, 25%** | 30.0%, 1% |
| ours, token-trained linear | LYNX c = 0.90 | 84.7%, 51% | 83.2%, 35% | 30.0%, 2% |
| ours, token-trained linear | our dev rule (tau 0.7) | 84.5%, 57% | 82.4%, 38% | 30.0%, 3% |
| ours, chunk-trained linear (strong baseline) | LYNX c = 0.95 | 84.2%, 46% | 82.4%, 36% | 33.3%, 3% |
| ours, chunk-trained linear (strong baseline) | our dev rule (tau 0.85) | 84.2%, 47% | 82.4%, 36% | 33.3%, 3% |

Probes apart from the threshold rule: the largest test saving within 1 point of full reasoning
(tau chosen on test, so descriptive only):

| Probe | GSM8K | MATH-500 | AIME 2024 |
|---|---|---|---|
| ours, token-trained linear | **83.9%, 62%** | **84.2%, 24%** | 30.0%, 17% |
| LYNX MLP | 84.0%, 58% | 84.2%, 19% | 30.0%, 15% |
| ours, chunk-trained linear | 83.8%, 52% | 84.8%, 6% | 30.0%, 15% |

Findings:

- **Our token-trained probe has the best curve.** Within 1 point of full reasoning on GSM8K and
  MATH-500, it saves 4 to 5 points more than LYNX's MLP (4 to 10 in the second run) and 10 to 18 more
  than the strong baseline's linear probe. LYNX's MLP beats our chunk-trained linear probe on the
  same rows, so the MLP is worth trying on token-level data too.
- **LYNX's rule and ours pick similar operating points.** Code c = 0.90 to 0.95 lands near our dev
  rule. With our token probe, c = 0.95 loses 1.2 points on MATH-500 (84.0%) against 2.8 for our
  rule (82.4%), but saves 13 points fewer tokens. The conformal rule never looks at accuracy,
  though. It controls how often an incorrect cue passes, so it cannot target an accuracy loss.
- **c is not the exit accuracy.** At c = 0.97, 90% to 96% of exits on GSM8K and
  MATH-500 land on a correct chunk, not 97%.
  The guarantee is about individual incorrect cues, not about the cue where we stop.
- **AIME:** at c = 0.90 the LYNX MLP and our chunk probe save 6% to 7% at 33.3% (one more
  question right); the other rows save 3% or less.

## Published LYNX numbers

These are not comparable to ours. LYNX's Table 2 uses greedy decoding (T = 0) with a 13,000-token
cap, where the 1.5B model often loops, so its baselines are much lower than ours (GSM8K 76.0%,
MATH-500 68.0%). Its forced exits then *raise* accuracy (MATH-500 76.2% at c = 0.95, 35.5% fewer
tokens). Its Table 3 is closer to our setting (T = 0.6):

| | full reasoning | LYNX | ours, best (token probe, chunk ends) |
|---|---|---|---|
| GSM8K | 78.4% | 77.9%, 43% fewer (c = 0.90) | 84.8% full; 84.5%, 57% fewer |
| MATH-500 | 81.8% | 80.0%, 32% fewer (c = 0.95) | 85.2% full; 82.4%, 38% fewer |

Traces, sampling cap and token counting differ: LYNX counts the forced-answer tokens and we do
not. So this only shows that we are in the same range.

## Stage 2: full LYNX on our traces

Not run yet. It needs:

1. **Hidden states at every cue token**, layers 9, 16 and 28: 122K cues over all splits (about half of
   GSM8K cues and 70% of MATH cues have no answer yet). This needs an `--at-cues` mode for
   `scripts/extract_hidden.py`: about 2.5 hours on a Mac, about 1 GB.
2. **A forced-answer label at every cue**: 122K short greedy decodes. Our MLX path forced about
   0.7 answers per second, which would take about 2 days. On a Colab GPU with vLLM prefix caching
   (every cue in a trace shares the prefix) it should take a few hours. Train and dev alone
   (72K cues) would be enough to train and calibrate; test cues only need forcing where a policy
   exits.

Stage 2 tests the question our Extension 1 error analysis raised. Our token probe fires before
any answer is written. LYNX's forced labels ask "would the model answer correctly if stopped
here?", not "is the written answer correct?". That may be the right target for stopping between
answers.
