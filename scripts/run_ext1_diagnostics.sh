#!/usr/bin/env bash
# Extension 1 diagnostics: why does the token probe save fewer tokens than the chunk probe?
#
#   trained on      | stops anywhere (every 8 tokens)         | stops at chunk ends only
#   every position  | token_m{1,2,3,4,6,8} (--consecutive m)  | token_chunkend
#   chunk ends only | chunk_m{1,3}                            | chunk_chunkend (= strong baseline)
#
# Two probes are trained (one per row), then reused with --load-probe for every stopping rule.
# No --force: mid-chunk stops use the latest written answer. Linear probes, with the configs that
# --tune picked for the token probe (results/token_probe_linear_tuned) and the strong baseline
# (results/probe_linear). About 25 minutes on an M3 with 16 GB.
#
#   D=<cis530 folder> bash scripts/run_ext1_diagnostics.sh
#   python results/ext1_table.py          # markdown table of the dev-picked test results
set -euo pipefail
: "${D:?set D to the cis530 folder (hidden_tokens/ and labeled/)}"
OUT=${OUT:-results/ext1}
TP="${PYTHON:-python3} extensions/token-probe.py --data $D"

# Token probe: every position, tuned linear config.
$TP --lr 1e-4 --weight-decay 1e-4 --alpha 0.5 --out-dir "$OUT/token_m1"
for m in 2 3 4 6 8; do
    $TP --load-probe "$OUT/token_m1/probe.pt" --consecutive "$m" --out-dir "$OUT/token_m$m"
done
$TP --load-probe "$OUT/token_m1/probe.pt" --stop-at chunk-ends --out-dir "$OUT/token_chunkend"

# Chunk probe: chunk-end rows only, the strong baseline's tuned linear config.
$TP --train-on chunk-ends --lr 1e-4 --weight-decay 1e-3 --alpha 2 --stop-at chunk-ends \
    --out-dir "$OUT/chunk_chunkend"
for m in 1 3; do
    $TP --load-probe "$OUT/chunk_chunkend/probe.pt" --consecutive "$m" --out-dir "$OUT/chunk_m$m"
done
