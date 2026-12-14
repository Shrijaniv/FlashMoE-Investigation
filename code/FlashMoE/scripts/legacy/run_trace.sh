#!/bin/bash
#SBATCH --nodes=1 --gpus=4 --constraint=gpu&hbm40g --account=m4999 --qos=debug --time=00:20:00
#SBATCH --job-name=flashmoe-trace --output=traces/slurm-%j.out
# Record one forward pass per GPU and rebuild live(t) for each. Run from FlashMoE/.
#   sbatch run_trace.sh [MODEL] [S] [extra bench/moe_harness.py args]
# Traces go to traces/<model>_S<S>_<routing>_<capacity>_k<k>/, so runs never overwrite each other.
# The time limit also stops a hung kernel.
# Locate code/FlashMoE (sbatch runs a copy of this script, so fall back to the submit directory) and work from there
FM_ROOT=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
while [ "$FM_ROOT" != / ] && [ ! -f "$FM_ROOT/bench/moe_harness.py" ]; do FM_ROOT=$(dirname "$FM_ROOT"); done
[ -f "$FM_ROOT/bench/moe_harness.py" ] || FM_ROOT=${SLURM_SUBMIT_DIR:?run this from code/FlashMoE}
cd "$FM_ROOT" || exit 1
export PYTHONPATH="$FM_ROOT:$FM_ROOT/bench:$FM_ROOT/postprocess:$FM_ROOT/plots${PYTHONPATH:+:$PYTHONPATH}"
source "$FM_ROOT/../flashmoe-env.sh"  # before set -u: it reads variables that may be unset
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

timeout "${RUN_TIMEOUT:-1200}" torchrun --nproc_per_node=4 bench/moe_harness.py --model "$MODEL" \
  --tokens-per-rank "$S" --exp trace --out results/traces_"$MODEL".csv --trace "$DIR" "$@" || exit 1
status=0
for f in "$DIR"/rank*.npz; do
  echo "== $f"
  python postprocess/moe_timeline.py "$f" || status=1
done
exit $status
