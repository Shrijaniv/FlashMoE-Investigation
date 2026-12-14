#!/bin/bash
# Non-fused baseline for the configurations FlashMoE ran. Run from FlashMoE/ on a 40 GB GPU node.
#   ./run_baseline.sh            all of them, about 10 minutes
# A failed configuration is logged and the rest still run. Timed rows append to the CSV.
source "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}/../flashmoe-env.sh"  # before set -u: it reads variables that may be unset
set -u
OUT=results/baseline_mixtral-8x7b.csv
run() {
  timeout "${RUN_TIMEOUT:-300}" torchrun --nproc_per_node=4 moe_baseline.py --out "$OUT" "$@" \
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
echo "baseline sweep finished"
