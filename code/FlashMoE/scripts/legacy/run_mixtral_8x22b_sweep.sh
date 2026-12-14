#!/bin/bash
# Mixtral-8x22B data, the same experiments as run_mixtral_sweep.sh does for 8x7B. Needs a 1-node, 4-GPU
# allocation (40 GB A100). Run from FlashMoE/.
#   scripts/legacy/run_mixtral_8x22b_sweep.sh check|E1|E2|E3|E5|all
# "all" runs check first and stops if it fails, then E1, E2, E3, E5. Each experiment records its traces,
# then its timed runs without recording. A failed configuration is logged and the rest carry on, so
# check the output for FAILED.
# Writes only *_mixtral-8x22b files and traces/mixtral-8x22b_* folders, so no 8x7B result is touched.
# Shapes: H=6144, I=16384, E=8, k=2, random weights (the real checkpoint is about 280 GB).
# From a login node, launch it through srun so it runs on the GPU node, not the login node:
#   salloc -N 1 --gpus=4 -C "gpu&hbm40g" -A m4999 -q interactive -t 00:45:00 \
#     srun -N 1 -n 1 --gpus-per-node=4 scripts/legacy/run_mixtral_8x22b_sweep.sh E1
# Locate code/FlashMoE (sbatch runs a copy of this script, so fall back to the submit directory) and work from there
FM_ROOT=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
while [ "$FM_ROOT" != / ] && [ ! -f "$FM_ROOT/bench/moe_harness.py" ]; do FM_ROOT=$(dirname "$FM_ROOT"); done
[ -f "$FM_ROOT/bench/moe_harness.py" ] || FM_ROOT=${SLURM_SUBMIT_DIR:?run this from code/FlashMoE}
cd "$FM_ROOT" || exit 1
export PYTHONPATH="$FM_ROOT:$FM_ROOT/bench:$FM_ROOT/postprocess:$FM_ROOT/plots${PYTHONPATH:+:$PYTHONPATH}"
MODEL=mixtral-8x22b
WHICH=${1:?usage: run_mixtral_8x22b_sweep.sh check|E1|E2|E3|E5|all}
gpus=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$gpus" -ge 4 ] || { echo "needs 4 GPUs, sees $gpus on $(hostname): run it through srun inside the allocation"; exit 1; }
try() { "$@" || echo "FAILED: $*"; }

check() { # correctness at these shapes; --check keeps all 8 experts on every GPU, about 4.8 GB
  source "$FM_ROOT/../flashmoe-env.sh"
  timeout "${RUN_TIMEOUT:-1200}" torchrun --nproc_per_node=4 bench/moe_harness.py --model $MODEL \
    --check --no-timing --exp check --out results/check_$MODEL.csv
}

traces() {
  case $1 in
    E1) try scripts/legacy/run_trace.sh $MODEL 1024 ;;  # the base trace; E2, E3 and E5 reuse it for their defaults
    E2) for s in 512 2048 4096; do try scripts/legacy/run_trace.sh $MODEL $s; done ;;
    E3) for r in uniform mild heavy; do
          for c in default nodrop; do
            [ "$r/$c" = uniform/default ] || try scripts/legacy/run_trace.sh $MODEL 1024 --routing $r --capacity $c
          done
        done ;;
    E5) for k in 1 4; do try scripts/legacy/run_trace.sh $MODEL 1024 --k $k; done ;;
    *) echo "unknown experiment: $1"; exit 1 ;;
  esac
}

case $WHICH in
  check) check || { echo "FAILED: check"; exit 1; } ;;
  all) check || { echo "FAILED: check, so nothing else ran"; exit 1; }
       for e in E1 E2 E3 E5; do traces $e; try scripts/legacy/run_experiments.sh $e $MODEL; done ;;
  *) traces "$WHICH"; try scripts/legacy/run_experiments.sh "$WHICH" $MODEL ;;
esac

# Summaries from whatever traces exist so far. postprocess/moe_buffers.py stops if the kernel picked a tile shape
# it has no thread count for; that value comes from tile::suggest_thread_count (login node, no GPU).
if [ "$WHICH" != check ]; then
  try python postprocess/moe_results.py $MODEL
  try python postprocess/moe_buffers.py $MODEL
fi
echo "8x22B sweep $WHICH finished"
