#!/bin/bash
# Run one experiment from ../EXPERIMENT_PLAN.md for one model, inside a GPU allocation.
#   ./run_experiments.sh E1 mixtral-8x7b
# E1, E2, E3 and E5 need 1 node. E4 needs a 2-node allocation (it runs both node counts).
# A failed configuration is reported and the sweep carries on. Results: results/<exp>_<model>.csv
source "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}/../flashmoe-env.sh"  # before set -u: it reads variables that may be unset
set -u
command -v torchrun > /dev/null || { echo "torchrun not found: set FLASHMOE_ENV to your conda env name"; exit 1; }
EXP=${1:?usage: run_experiments.sh E1|E2|E3|E4|E5 MODEL}
MODEL=${2:?usage: run_experiments.sh E1|E2|E3|E4|E5 MODEL}
OUT=results/${EXP}_${MODEL}.csv
GPUS_PER_NODE=4
TOTAL_TOKENS=4096

cd "$(dirname "$(readlink -f "$0")")" || exit 1

run() { # run NODES harness-args...
  local nodes=$1; shift
  echo "== $EXP nodes=$nodes $*"
  if [ "$nodes" -eq 1 ]; then
    timeout "${RUN_TIMEOUT:-1200}" torchrun --nnodes=1 --nproc_per_node=$GPUS_PER_NODE \
      moe_harness.py --model "$MODEL" --exp "$EXP" --out "$OUT" "$@"
  else
    # Remote transport settings are untested so far (see plan, E4).
    local head
    head=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
    NVSHMEM_REMOTE_TRANSPORT=libfabric NVSHMEM_LIBFABRIC_PROVIDER=cxi FI_CXI_OPTIMIZED_MRS=false \
    timeout "${RUN_TIMEOUT:-1200}" srun --nodes="$nodes" --ntasks-per-node=1 --gpus-per-node=$GPUS_PER_NODE \
      torchrun --nnodes="$nodes" --nproc_per_node=$GPUS_PER_NODE \
      --rdzv_backend=c10d --rdzv_id="$SLURM_JOB_ID" --rdzv_endpoint="$head:29500" \
      moe_harness.py --model "$MODEL" --exp "$EXP" --out "$OUT" "$@"
  fi
  [ $? -eq 0 ] || echo "FAILED: $EXP nodes=$nodes $*"
}

default_k() {
  python3 -c "import moe_harness as m; print(m.MODELS['$MODEL']['k'])"
}

case $EXP in
  E1) run 1 ;;
  E2) for s in 512 1024 2048 4096; do run 1 --tokens-per-rank $s; done ;;
  E3) for r in uniform mild heavy; do
        for c in default nodrop; do run 1 --routing $r --capacity $c; done
      done ;;
  E4) for n in 1 2; do
        run "$n" --tokens-per-rank $((TOTAL_TOKENS / (n * GPUS_PER_NODE)))  # fixed total tokens
      done
      run 2 --tokens-per-rank 1024 ;;  # fixed tokens per GPU, compared with the 1-node run above
  E5) k=$(default_k)
      for kk in $((k / 2)) "$k" $((k * 2)); do run 1 --k "$kk"; done ;;
  *) echo "unknown experiment: $EXP"; exit 1 ;;
esac
