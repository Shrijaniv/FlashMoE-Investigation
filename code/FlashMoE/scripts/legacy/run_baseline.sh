#!/bin/bash
# Non-fused baseline for the configurations FlashMoE ran. Run from FlashMoE/ on a 40 GB GPU node.
#   scripts/legacy/run_baseline.sh            all of them, about 10 minutes
# A failed configuration is logged and the rest still run. Timed rows append to the CSV.
# Locate code/FlashMoE (sbatch runs a copy of this script, so fall back to the submit directory) and work from there
FM_ROOT=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
while [ "$FM_ROOT" != / ] && [ ! -f "$FM_ROOT/bench/moe_harness.py" ]; do FM_ROOT=$(dirname "$FM_ROOT"); done
[ -f "$FM_ROOT/bench/moe_harness.py" ] || FM_ROOT=${SLURM_SUBMIT_DIR:?run this from code/FlashMoE}
cd "$FM_ROOT" || exit 1
export PYTHONPATH="$FM_ROOT:$FM_ROOT/bench:$FM_ROOT/postprocess:$FM_ROOT/plots${PYTHONPATH:+:$PYTHONPATH}"
source "$FM_ROOT/../flashmoe-env.sh"  # before set -u: it reads variables that may be unset
set -u
OUT=results/baseline_mixtral-8x7b.csv
run() {
  timeout "${RUN_TIMEOUT:-300}" torchrun --nproc_per_node=4 bench/moe_baseline.py --out "$OUT" "$@" \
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
