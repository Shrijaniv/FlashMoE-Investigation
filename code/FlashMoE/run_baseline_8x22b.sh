#!/bin/bash
# Non-fused baseline at Mixtral-8x22B shapes, the same configurations as run_baseline.sh runs for 8x7B.
# Run from FlashMoE/ on a 1-node, 4-GPU allocation (40 GB A100).
#   ./run_baseline_8x22b.sh            all of them, about 15 minutes
# A failed configuration is logged and the rest still run. Timed rows append to the CSV below,
# which is separate from the 8x7B one.
source "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}/../flashmoe-env.sh"  # before set -u: it reads variables that may be unset
set -u
cd "$(dirname "$(readlink -f "$0")")" || exit 1
MODEL=mixtral-8x22b
OUT=results/baseline_$MODEL.csv
run() {
  timeout "${RUN_TIMEOUT:-300}" torchrun --nproc_per_node=4 moe_baseline.py --model "$MODEL" --out "$OUT" "$@" \
    || echo "FAILED: $*"
}
run --check --no-graph                                # logic at real shapes; writes no timing row
for routing in uniform mild heavy; do
  for capacity in default nodrop; do
    run --routing "$routing" --capacity "$capacity"
  done
done
for s in 512 2048 4096; do run --tokens-per-rank "$s"; done
for k in 1 4; do run --k "$k"; done
echo "8x22B baseline sweep finished"
