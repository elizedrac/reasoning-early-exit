# Reasoning Early Exit (CIS 530)

We train a probe on the hidden states of a reasoning model to decide when it can stop thinking
early, reproducing Zhang et al. 2025, "Reasoning Models Know When They're Right."

- **Model:** `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B`
- **Data:** GSM8K, MATH (test = MATH-500), AIME 2024

> **Run every command below from inside `code/`** (`cd code`). `code/data` links to the repo's
> `data/` folder, so paths like `data/trace_inputs/...` work as written. Test predictions for the
> report are in `../output/` (see `../output/README.md`), and generated data (traces, hidden
> states) is in the Drive folder linked in `../data/README.md`.

Each reasoning trace is split into pieces at reflection markers ("Wait", "Alternatively", ...).
An LLM extractor (Qwen2.5-7B-Instruct, 4-bit) reports the answer each piece states (kept only if the
piece itself writes that answer), pieces without an answer are merged into the next one that has one, and `math-verify` labels each chunk's answer
correct or incorrect. The hidden state at each chunk's last token is saved. A probe trained on these
(hidden state, label) pairs predicts whether the model's current answer is correct. At test time we
stop at the first chunk where the probe is confident enough.

**Extension 1 (token-level probe):** the same probe on hidden states saved every 8 tokens, so
reasoning can stop mid-chunk instead of only at chunk ends (`extensions/token-probe.md`).

## Repo layout

```
data/          question-level splits (JSONL), stats.json, data.md, README.md (how to regenerate)
  trace_inputs/  subsampled question sets for trace generation
scripts/       make_splits.py, sample_inputs.py, generate_traces.py, label_chunks.py, relabel.py,
               extract_hidden.py, make_handcheck.py, run_all.sh
eval/          score.py, scoring.md
baselines/     simple-baseline.py/.md (stopping rules), strong-baseline.py/.md (probe)
extensions/    token-probe.py/.md (Extension 1: probe every 8 tokens, stops mid-chunk)
               sae-probe.py/.md (Extension 2: probe on SAE features of MLP outputs)
               lynx.py/.md (comparison with LYNX, the closest prior work)
pilot/         pilot traces, script, Colab notebook, labeling hand-check (see pilot/README.md)
results/       outputs of baselines, extensions and scoring; plot and analysis scripts
               (error_analysis.py/.md, rebuild_token_preds.py), figures/
```

## Pipeline

Run from the repo root, in this order:

1. `scripts/make_splits.py`: download datasets and build train/dev/test splits (`data/`)
2. `scripts/sample_inputs.py`: pick the questions to generate traces for (`data/trace_inputs/`)
3. `scripts/generate_traces.py`: generate traces (`--backend vllm` on NVIDIA, `mlx` on Apple silicon)
4. `scripts/label_chunks.py`: split at reflection markers, extract answers with Qwen2.5-7B-Instruct, judge with math-verify
5. `scripts/relabel.py`: re-ground, re-merge and re-judge labeled files in place, without the LLM. Fixes files labeled before answer grounding existed; harmless on newer ones.
6. `scripts/extract_hidden.py`: save chunk-end hidden states (`--device cuda|mps|cpu`).
   With `--every 8`, save one every 8 tokens instead, for Extension 1 (to `hidden_tokens/`)
7. `baselines/simple-baseline.py`, `baselines/strong-baseline.py`: stopping rules and probe
8. `extensions/token-probe.py`: Extension 1, the token-level probe
9. `eval/score.py`: accuracy, tokens, token reduction, probe metrics

Steps 7 to 9 are under [Baselines and scoring](#baselines-and-scoring) and
[Extension 1](#extension-1-token-level-probe).

`scripts/run_all.sh` runs steps 3 to 6 for every file in `data/trace_inputs/` (train, then dev,
then test). All steps are resumable: rerun the same command after a disconnect and finished
questions are skipped. Extractor replies are cached in `cache/`. To save GPU time, run Colab with
`HIDDEN=0` and extract hidden states on a Mac (`--device mps`, ~2 s per trace) from the same Drive
folder via Google Drive for desktop.

### Full run: Colab (NVIDIA GPU)

> **You probably don't need to run this.** All processed data (traces, labeled chunks, hidden
> states) is in the shared Google Drive folder `cis530/`. The full run takes several days of free
> Colab GPU time, so only run it to add more samples. It resumes from what is already there.

```bash
from google.colab import drive; drive.mount('/content/drive')
!git clone https://<TOKEN>@github.com/elizedrac/reasoning-early-exit.git
%cd reasoning-early-exit
!pip install -q -r requirements.txt
!OUT=/content/drive/MyDrive/cis530 bash scripts/run_all.sh
```

Defaults: `BACKEND=vllm`, `DEVICE=cuda`, `MAX_TOKENS=16384`, `LAYERS=last`. On a T4 the extractor
uses the AWQ 4-bit Qwen2.5-7B-Instruct (fp16 7B doesn't fit).

### Small tests: Mac (Apple silicon)

```bash
pip install -r requirements.txt
BACKEND=mlx DEVICE=mps MAX_TOKENS=2048 INPUTS=<dir with a small input file> bash scripts/run_all.sh
```

Measured on an M4 (24 GB): generation ~29 tokens/s, extraction ~10 s per piece, hidden states
~2 s per trace. The full 4,249 questions would take about 5 to 6 days, so use Colab for that.

### Labeling quality

On 100 manually reviewed pilot chunks, the LLM extractor labels 94% of chunks correctly (regex:
93%) and extracts the right answer 89% of the time (regex: 62%, 40% on MATH), on the Colab T4
(vLLM, AWQ). Each piece's prompt gets only the last 500 tokens of earlier reasoning
(`--context-tokens`) to speed up labeling (full context took ~28 s per GSM8K trace on a T4).
More context didn't help accuracy: 2,000 tokens scored 93%. Details in
`pilot/README.md`.

## Baselines and scoring

These need only the labeled files and hidden states (no GPU, a few minutes on a laptop). Set
`D` to the shared Drive folder, e.g. on a Mac with Google Drive for desktop:

```bash
D="$HOME/Library/CloudStorage/GoogleDrive-<you>/My Drive/cis530"
```

**Simple baselines** (stopping rules `full`, `first`, `budget`; see `baselines/simple-baseline.md`):

```bash
python baselines/simple-baseline.py --traces "$D/labeled/gsm8k_test.jsonl" --rule first \
    --out results/simple/first_gsm8k_test.jsonl
python baselines/simple-baseline.py --traces "$D/labeled/gsm8k_test.jsonl" --rule budget --budget 1024 \
    --out results/simple/budget1024_gsm8k_test.jsonl
```

**Strong baseline** (hidden-state probe; trains on GSM8K + MATH train, picks tau on dev, tests on
GSM8K, MATH-500 and AIME 2024; see `baselines/strong-baseline.md`):

```bash
python baselines/strong-baseline.py --data "$D" --probe linear --tune --out-dir results/probe_linear
python baselines/strong-baseline.py --data "$D" --probe mlp --tune --out-dir results/probe_mlp
```

`--tune` grid-searches the probe's hyperparameters on dev (a few minutes); drop it for a quick run
with the defaults.

It prints probe AUC / ECE / Brier and accuracy vs. tokens for each tau, and writes
`summary.json` plus one predictions file per test set and tau.

**Scoring** any predictions file (accuracy, average tokens, token reduction, and probe metrics
when present; see `eval/scoring.md`):

```bash
python eval/score.py --pred results/simple/first_gsm8k_test.jsonl --gold "$D/labeled/gsm8k_test.jsonl" \
    --out results/simple/first_gsm8k_test.metrics.json
```

**Plot** accuracy vs. token reduction for the probes and simple baselines
(`results/figures/tradeoff.png` and `.pdf`):

```bash
python results/plot_tradeoff.py
```

Test predictions for every method in the report (at each method's dev-picked tau, with gold answers)
are in `../output/`; see `../output/README.md`. Other per-question files (`results/**/*.jsonl`, every
tau) are not in git; rerun the commands above to regenerate them. Summaries and `*.metrics.json`
are tracked.

## Extension 1: token-level probe

Trains the strong baseline's probe on hidden states saved every 8 tokens and stops at the first
position whose score is at least tau, so it can stop mid-chunk. Each position is labeled by
whether the answer already written at that point is correct. A mid-chunk stop uses the latest
written answer, or with `--force` cuts the trace there and makes the model answer (MLX or vLLM).
Details and results: `extensions/token-probe.md`.

`scripts/run_ext1_diagnostics.sh` (about 25 minutes) crosses training data (every position vs.
chunk ends) with stopping positions (anywhere vs. chunk ends). The token-trained probe stopping only
at chunk ends is our best method (GSM8K 84.5% with 57% fewer tokens). `results/ext1_table.py` and
`results/ext1_stop_analysis.py` summarize it.

Extract the hidden states (once per file; all 7 are already in `cis530/hidden_tokens/`, about
4.6 GB and 8 hours on an M4):

```bash
python scripts/extract_hidden.py --every 8 --device mps --traces "$D/labeled/gsm8k_train.jsonl" \
    --out-dir "$D/hidden_tokens/gsm8k_train"
```

Tune, pick tau on dev and evaluate (linear about 3 minutes, MLP about 36; `--force` adds 1 to 2
hours on a Mac). The forced run reuses the config `--tune` picked; see
[extensions/token-probe.md](extensions/token-probe.md) for the MLP commands and results.

```bash
python extensions/token-probe.py --data "$D" --probe linear --tune --out-dir results/token_probe_linear_tuned
python extensions/token-probe.py --data "$D" --probe linear --lr 1e-4 --weight-decay 1e-4 --alpha 0.5 \
    --tau 0.9 0.95 0.975 0.99 --force --backend mlx --out-dir results/token_probe_linear_tuned_forced
```

## Extension 2: SAE-feature probe

Replaces the probe's input with sparse autoencoder features (EleutherAI's pretrained TopK SAEs for
this model, 65,536 latents, 32 active) at layers 8, 16 and 24. Each SAE is trained on its layer's
MLP output, so we extract MLP outputs at chunk ends. The SAE probe is an L1 logistic regression on
the latents, compared with the same probe on the raw MLP output; tuning, tau and evaluation are
the strong baseline's. Details, results and the top features: `extensions/sae-probe.md`.

Extract MLP outputs (once per file; all 7 are already in `cis530/mlp/`, about 390 MB and 5 hours
of MPS time on an M4):

```bash
python scripts/extract_hidden.py --mlp-layers 8 16 24 --device mps \
    --traces "$D/labeled/gsm8k_train.jsonl" --out-dir "$D/mlp/gsm8k_train"
```

Check SAE reconstruction, encode, then train and evaluate (about 1 to 2 minutes per probe on CPU).
Same for layers 8 and 16. `--save-preds` writes the test predictions at the dev-picked tau
(the files in `../output/sae/`).

```bash
python extensions/sae-probe.py check  --data "$D" --layers 8 16 24 --names gsm8k_train math_train \
    --out results/sae/reconstruction_train.json
python extensions/sae-probe.py encode --data "$D" --layers 8 16 24
python extensions/sae-probe.py train  --data "$D" --layer 24 --features sae --tune --save-preds \
    --out-dir results/sae/sae_L24_preds
python extensions/sae-probe.py train  --data "$D" --layer 24 --features mlp --trainer sklearn --tune \
    --save-preds --out-dir results/sae/mlp_sk_L24_preds
```

## Comparison with LYNX

LYNX (arXiv 2512.05325) is the closest prior work. `extensions/lynx.py` runs its MLP probe and its
conformal exit threshold on our chunk ends, against our token- and chunk-trained probes. It is not a
full reproduction: LYNX also exits at cues with no answer yet, uses forced-answer labels and reads
three layers. Details and results: `extensions/lynx.md`.

About 5 minutes on an M3. Run `scripts/run_ext1_diagnostics.sh` first, to create the two `probe.pt`
files:

```bash
python extensions/lynx.py --data "$D" --out results/lynx/summary.json \
    --our-probes results/ext1/token_m1/probe.pt results/ext1/chunk_chunkend/probe.pt
```

## Large files

Traces (`traces/`, `labeled/`) and hidden states (`hidden/`, `hidden_tokens/`, `*.pt`) live in our **shared Google Drive**, not
in git. They are listed in `.gitignore`. On Colab, mount Drive and point `--out` / `--out-dir` there.
