# Reasoning Early Exit (CIS 530 final project)

Early exit for a reasoning model (DeepSeek-R1-Distill-Qwen-1.5B) with a probe on its hidden
states, reproducing Zhang et al. 2025, with two extensions (a token-level probe and an
SAE-feature probe).

- `data/`: train/dev/test splits, plus a link to the generated data (traces, hidden states) on
  Google Drive. See `data/README.md`.
- `code/`: all code (baselines, extensions, data pipeline, evaluation). See `code/README.md` for a
  step-by-step walkthrough and the commands that reproduce our results.
- `output/`: test set predictions for every method, with gold answers and the scoring command.
  See `output/README.md`.
