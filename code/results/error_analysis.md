# Error analysis: chunk probe vs token chunk-end probe

Run with `.venv/bin/python results/error_analysis.py` (CPU, reads saved files only). Numbers are in `results/error_analysis.json`.

- Baseline: `results/probe_linear`, chunk probe, tau 0.85.
- Best system: `results/ext1/token_chunkend`, token probe that stops only at chunk ends, tau 0.7.
- Reference: full reasoning (the final answer in the labeled traces, or the forced answer if the trace was truncated). Correctness uses math-verify (`is_correct`).

**Caveat: the best system is rebuilt, not read from disk.** `token_chunkend` has only `summary.json` (it was run on another machine, with no per-trace files and no `probe.pt`). It is rebuilt from the per-position scores in `results/ext1/token_forced_m1`. That probe has the same config and data, but its dev loss is 0.48626 vs 0.48684, so it is not bit-identical. The chunk-end rule is then applied. Rebuilt vs reported: GSM8K 84.6% / 56.8% vs 84.5% / 56.7%, MATH-500 82.6% / 37.7% vs 82.4% / 37.9%, AIME 30.0% / 3.0% vs the same. That is about 2 GSM8K traces and 1 MATH trace different.

## Categories

"Tokens saved" is the share of that category's full-trace tokens that were saved.

### GSM8K test (n=1319, full reasoning 84.8%)

| Category | Baseline n (%) | saved | Token n (%) | saved |
|---|---|---|---|---|
| 1. Correct early stop | 1032 (78.2%) | 65% | 1082 (82.0%) | 64% |
| 2. Premature stop (full right) | 23 (1.7%) | 83% | 25 (1.9%) | 82% |
| 3a. Model wrong anyway, stopped early | 106 (8.0%) | 64% | 150 (11.4%) | 61% |
| 3b. Model wrong anyway, ran full | 78 (5.9%) | 0% | 28 (2.1%) | 0% |
| 4. Rescued | 17 (1.3%) | 90% | 23 (1.7%) | 91% |
| 5. Never fired, correct | 63 (4.8%) | 0% | 11 (0.8%) | 0% |
| Accuracy / token reduction | 84.3% / 47% | | 84.6% / 57% | |

### MATH-500 test (n=500, full reasoning 85.2%)

| Category | Baseline n (%) | saved | Token n (%) | saved |
|---|---|---|---|---|
| 1. Correct early stop | 378 (75.6%) | 61% | 392 (78.4%) | 54% |
| 2. Premature stop (full right) | 19 (3.8%) | 67% | 19 (3.8%) | 74% |
| 3a. Model wrong anyway, stopped early | 16 (3.2%) | 49% | 25 (5.0%) | 50% |
| 3b. Model wrong anyway, ran full | 52 (10.4%) | 0% | 43 (8.6%) | 0% |
| 4. Rescued | 6 (1.2%) | 69% | 6 (1.2%) | 74% |
| 5. Never fired, correct | 29 (5.8%) | 0% | 15 (3.0%) | 0% |
| Accuracy / token reduction | 82.6% / 37% | | 82.6% / 38% | |

### AIME 2024 (n=30, full 30.0%)

Neither system stops prematurely or rescues anything, so both get 30.0%. The baseline fires on 5 problems (all correct) and runs full on 25. The token probe fires on 12 (7 correct, 5 where full reasoning is also wrong) and runs full on 18.

### Premature stops, split

| | GSM8K base | GSM8K token | MATH base | MATH token |
|---|---|---|---|---|
| At first scored chunk | 19 | 11 | 13 | 11 |
| At a later chunk | 4 | 14 | 6 | 8 |
| Next chunk already right | 17 | 13 | 6 | 7 |
| Next chunk still wrong | 6 | 12 | 8 | 10 |
| Stopped at last chunk (no later chunk) | 0 | 0 | 5 | 2 |

The accuracy lost to the probe is premature minus rescued. On GSM8K that is 6 traces for the baseline and 2 for the token probe. On MATH-500 it is 13 for both. Most errors in both systems come from category 3, where the model is wrong anyway. The probe cannot fix those.

## Head-to-head (baseline vs token probe)

| Set | Both right | Only token | Only baseline | Neither |
|---|---|---|---|---|
| GSM8K | 1096 | 20 | 16 | 187 |
| MATH-500 | 405 | 8 | 8 | 79 |
| AIME | 9 | 0 | 0 | 21 |

Why they disagree (GSM8K / MATH):
- Only token right (20 / 8):
  - Baseline stopped earlier on a wrong chunk and the token probe waited: 13 / 6.
  - Token stopped on a right chunk while the baseline ran full and ended wrong (rescue): 6 / 2.
  - Token stopped earlier on a right chunk, baseline later on a wrong one: 1 / 0.
- Only baseline right (16 / 8):
  - Token stopped earlier on a wrong chunk while the baseline waited: 13 / 5. In 7 / 4 of these the baseline never fired.
  - Baseline stopped on a right chunk while the token probe waited into a wrong one: 3 / 2.
  - Baseline stopped on a right chunk while the token probe ran full and ended wrong: 0 / 1.

In short, the token probe's GSM8K gain is mostly not stopping on early wrong chunks where the baseline did. Its losses are mostly firing on a wrong chunk in traces where the baseline never fired at all. The token probe runs full far less often (GSM8K 3.0% vs 10.7% of traces), which is where its extra savings come from.

## Examples

Premature stops by the token probe (full reasoning is right):
- gsm8k-test-436: "Rory makes a cake that weighs 20 ounces... cuts into 8 pieces. Rory and her mom each have a piece. How much does the remaining cake weigh?" Gold 15. Stopped at chunk 0 of 19 with answer 5, score 0.981. The chunk ends "...Two parts are gone, so 5 ounces remain. That makes sense." It answered the weight eaten, an intermediate quantity.
- test/algebra/1937: "441+2(21)(19)+361=x." Gold 1600. Stopped at chunk 0 of 30 with answer 1599, score 0.933. The chunk ends "...plus 1 is 1599... So, x is 1599." An arithmetic slip, stated confidently.
- gsm8k-test-593 (beanstalk doubling, window at 20 ft): gold 3. Stopped at chunk 1 of 47 with answer 4, score 0.953. The chunk ends "...it takes 4 days for the beanstalk to be taller than the window."

Cases the token probe fixes:
- gsm8k-test-988 (shoe savings): gold 6. The baseline stopped at chunk 0 with 500 (score 0.96), on text that says "Oh no, I made a mistake there. Let me correct that." The token probe waited one chunk and returned 6 (score 0.85).
- test/intermediate_algebra/2152 (degree of a Lagrange-type sum): gold 0. The baseline stopped at chunk 0 with 2 (score 0.947, text: "...it's a quadratic polynomial... But just to make sure, let me think more carefully."). The token probe stopped at chunk 12 with 0.
- gsm8k-test-1017: gold 45. The baseline never fired, and full reasoning ends at 18. The token probe stopped at chunk 0 with 45 and saved 91% of tokens (a rescue).

Cases the token probe breaks:
- gsm8k-test-19 (average speed): gold 6. The baseline stopped at chunk 0 with 6. The token probe stopped at chunk 2, where the model had temporarily switched to a wrong 4 ("...so 4 miles in 1 hour is 4 mph. So, that seems consistent.").
- gsm8k-test-383 (lemonade profit per hour): gold 2. The token probe stopped at chunk 1 with total profit 18 (an intermediate quantity). The baseline stopped at chunk 8 with 2.
- gsm8k-test-1187 (snowballs, "how long"): gold 5 (hours). The token probe stopped at chunk 0 with "300" (minutes), at score 0.709, just over tau. The value is right but the unit is not.

## Patterns in premature stops (hand-labeled sample)

This is a random sample of 30 of the token probe's 44 premature stops (GSM8K + MATH-500, seed 0). I labeled each one by reading the stopped chunk. The labels are in `HAND_LABELS` in the script.

| Pattern | n / 30 |
|---|---|
| Calculation or reasoning slip, fixed later (e.g. 1599 vs 1600, wrong interval) | 14 (47%) |
| Intermediate quantity taken as the answer (weight eaten, a single fee, total dollars instead of cents left) | 5 (17%) |
| Misread the question, fixed later | 4 (13%) |
| Right value, wrong form (0.7 vs 70%, 300 min vs 5 h, `[a, b, c]` vs pmatrix) | 4 (13%) |
| Answer extraction error (the chunk text has the gold answer; the extracted answer is cut off or drops a term) | 3 (10%) |

So in this sample, about 1 in 4 premature stops (7/30) are not real wrong answers: the model's value was right, and the problem is format or extraction. This is from a sample of 30, not all 44.

## Extraction and grading problems

- The labeler cut off some chunk answers. Four MATH-500 chunk answers end at about 55 characters mid-LaTeX, e.g. `\begin{pmatrix} -\dfrac{1}{3} \\ \dfrac{2}{3} \\ \dfrac{`. Separately, one dropped a term (`... + x` instead of `... + x + 1`). These chunks are labeled wrong even though the text shows the right boxed answer. They account for 4 of the baseline's 5 and both of the token probe's 2 MATH "stopped at last chunk" premature stops: precalculus/1300, 398 and 625, and intermediate_algebra/199. Because they are labeled wrong, they also feed wrong labels into probe training.
- Matrix answers written as `[1/5; -18/5]` or `[-18, -49, 96]` do not match a pmatrix gold under math-verify.
- gsm8k-test-806: the answer is 0.7 and the gold is 70 (the question asks for a pass rate). The text says "0.7, which is 70%".
- gsm8k-test-129: the answer is -10000 and the gold is 10000 (a loss written as a negative number). This is arguably a grading issue.
- None of the wrong full-reasoning answers look numerically equal to gold after stripping format, so grading of the full traces looks clean.
- The extraction heuristic (gold is the last number in the chunk) has false positives. For example, gsm8k-test-15 is a real misread: the model compared $125 and $96 and picked the wrong one.

## Caveats

- The best system is rebuilt from a near-identical probe (see the top). Counts for it may be off by a few traces.
- A "stop" means the probe fired at some chunk. A stop at the last chunk counts as early even when few tokens are saved.
- Pattern shares come from a hand-labeled sample of 30, so treat them as rough.
