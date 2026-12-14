#!/bin/bash
#SBATCH --nodes=1 --gpus=4 --constraint=gpu&hbm40g --account=m4999 --qos=debug --time=00:20:00
#SBATCH --job-name=flashmoe-trace --output=traces/slurm-%j.out
# Record one forward pass per GPU and rebuild live(t) for each. Run from FlashMoE/.
#   sbatch run_trace.sh [MODEL] [S] [extra moe_harness.py args]
# Traces go to traces/<model>_S<S>_<routing>_<capacity>_k<k>/, so runs never overwrite each other.
# The time limit also stops a hung kernel.
source "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}/../flashmoe-env.sh"  # before set -u: it reads variables that may be unset
set -u
command -v torchrun > /dev/null || { echo "torchrun not found: set FLASHMOE_ENV to your conda env name"; exit 1; }
MODEL=${1:-mixtral-8x7b}
S=${2:-1024}
shift $(( $# < 2 ? $# : 2 ))
ROUTING=uniform CAPACITY=default K=model
args=("$@")
for ((i = 0; i + 1 < ${#args[@]}; i++)); do
  case ${args[i]} in
    --routing) ROUTING=${args[i + 1]} ;;
    --capacity) CAPACITY=${args[i + 1]} ;;
    --k) K=${args[i + 1]} ;;
  esac
done
DIR=traces/${MODEL}_S${S}_${ROUTING}_${CAPACITY}_k${K}

timeout "${RUN_TIMEOUT:-1200}" torchrun --nproc_per_node=4 moe_harness.py --model "$MODEL" \
  --tokens-per-rank "$S" --exp trace --out results/traces_"$MODEL".csv --trace "$DIR" "$@" || exit 1
status=0
for f in "$DIR"/rank*.npz; do
  echo "== $f"
  python moe_timeline.py "$f" || status=1
done
exit $status
