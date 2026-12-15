# Data

Question-level splits for GSM8K, MATH (test = MATH-500), and AIME 2024, one JSONL file per split.
See `data.md` for sources, split rules, and the record format, and `stats.json` for exact counts.

**Generated data (too large to include, 5 GB+):** reasoning traces (`traces/`), labeled chunks
(`labeled/`), hidden states (`hidden/`, `hidden_tokens/`), MLP outputs and SAE encodings (`mlp/`,
`sae/`) are in our shared Google Drive folder `cis530/`:
https://drive.google.com/drive/folders/18DVAybJqtRB1nY4T9GCLUxQTWRpEX7S-

To use it, download the folder (or sync it with Google Drive for desktop) and pass its path to the
code with `--data <path to cis530>` (see `code/README.md`).

## Regenerating the splits

From the `code/` folder (`code/data` links to this folder):

```bash
cd code
pip install datasets
python scripts/make_splits.py --out data --seed 0
```

This downloads the datasets from Hugging Face and rewrites `data/{gsm8k,math,aime}/*.jsonl` and `data/stats.json`.

## Trace inputs

`data/trace_inputs/` holds the subsampled question sets used for trace generation. Rebuild with:

```bash
cd code
python scripts/sample_inputs.py
```
