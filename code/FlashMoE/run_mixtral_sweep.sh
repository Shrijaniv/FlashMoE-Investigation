#!/bin/bash
# Mixtral-8x7B data for one experiment, or all of them. Needs a 1-node, 4-GPU allocation.
#   ./run_mixtral_sweep.sh E1|E2|E3|E5|all
# Runs that experiment's remaining traces, then its timed runs without recording.
# A failed configuration is logged and the rest carry on, so check the output for FAILED.
MODEL=mixtral-8x7b
WHICH=${1:?usage: run_mixtral_sweep.sh E1|E2|E3|E5|all}
try() { "$@" || echo "FAILED: $*"; }

traces() {
  case $1 in
    E1) ;;  # uses the base trace, already recorded
    E2) for s in 512 2048 4096; do try ./run_trace.sh $MODEL $s; done ;;
    E3) for r in uniform mild heavy; do
          for c in default nodrop; do
            [ "$r/$c" = uniform/default ] || try ./run_trace.sh $MODEL 1024 --routing $r --capacity $c
          done
        done ;;
    E5) for k in 1 4; do try ./run_trace.sh $MODEL 1024 --k $k; done ;;
    *) echo "unknown experiment: $1"; exit 1 ;;
  esac
}

for e in $([ "$WHICH" = all ] && echo E1 E2 E3 E5 || echo "$WHICH"); do
  traces "$e"
  try ./run_experiments.sh "$e" $MODEL
done
echo "sweep $WHICH finished"
