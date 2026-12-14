#!/bin/bash
# Mixtral-8x7B data for one experiment, or all of them. Needs a 1-node, 4-GPU allocation.
#   scripts/legacy/run_mixtral_sweep.sh E1|E2|E3|E5|all
# Runs that experiment's remaining traces, then its timed runs without recording.
# A failed configuration is logged and the rest carry on, so check the output for FAILED.
# Locate code/FlashMoE (sbatch runs a copy of this script, so fall back to the submit directory) and work from there
FM_ROOT=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
while [ "$FM_ROOT" != / ] && [ ! -f "$FM_ROOT/bench/moe_harness.py" ]; do FM_ROOT=$(dirname "$FM_ROOT"); done
[ -f "$FM_ROOT/bench/moe_harness.py" ] || FM_ROOT=${SLURM_SUBMIT_DIR:?run this from code/FlashMoE}
cd "$FM_ROOT" || exit 1
export PYTHONPATH="$FM_ROOT:$FM_ROOT/bench:$FM_ROOT/postprocess:$FM_ROOT/plots${PYTHONPATH:+:$PYTHONPATH}"
MODEL=mixtral-8x7b
WHICH=${1:?usage: run_mixtral_sweep.sh E1|E2|E3|E5|all}
try() { "$@" || echo "FAILED: $*"; }

traces() {
  case $1 in
    E1) ;;  # uses the base trace, already recorded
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

for e in $([ "$WHICH" = all ] && echo E1 E2 E3 E5 || echo "$WHICH"); do
  traces "$e"
  try scripts/legacy/run_experiments.sh "$e" $MODEL
done
echo "sweep $WHICH finished"
