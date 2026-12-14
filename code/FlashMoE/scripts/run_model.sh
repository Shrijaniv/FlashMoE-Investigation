#!/bin/bash
# Standard runner: one model, one experiment per call. Works for any model in MODELS in bench/moe_harness.py.
#   scripts/run_model.sh MODEL check|E1|E2|E3|E5|crossover|plots
#
# Run each experiment on its own, from a login node, through srun so it lands on the GPU node:
#   cd code/FlashMoE
#   FLASHMOE_ENV=<your conda env> salloc -N 1 --gpus=4 -C "gpu&hbm40g" -A m4999 -q interactive -t 01:30:00 \
#     srun -N 1 -n 1 --gpus-per-node=4 scripts/run_model.sh mixtral-8x22b E2
# "plots" needs no GPU; run it on the login node after the GPU steps.
#
# Settings (environment variables):
#   REPEATS=50        timed repeats per configuration, each with its own seed (default 1)
#   TRACE_REPEATS=20  trace repeats per configuration (default 1: one trace, skipped if it already exists)
#   TRACES=0          skip traces entirely (default 1)
#   BASELINE=0        skip the non-fused baseline for the same configurations (default 1)
#   TIMING_ITERS=32   forward passes per CUDA graph when timing repeats (default 32 with repeats, else 128)
#   GPUS=4            GPUs per node (default 4)
#   S_LIST="16 64"    tokens per GPU for crossover (default "16 32 64 128 256 512 1024 2048 4096")
#
# What each experiment runs (S = tokens per GPU, k = experts per token, defaults from MODELS):
#   check  correctness of FlashMoE and the baseline at the model's shapes; run this first for a new model
#   E1     the base configuration: S=1024, model k, uniform routing, default capacity
#   E2     S = 512, 1024, 2048, 4096
#   E3     routing uniform, mild, heavy x capacity default, nodrop (EC=S)
#   E5     k = half, model, double
#   crossover  S from decode-sized to large batches (S_LIST), to find where FlashMoE beats the baseline
#
# Outputs never overwrite another model's:
#   results/<EXP>_<model>.csv              FlashMoE timed runs (REPEATS=1)
#   results/<EXP>_<model>_rep.csv          FlashMoE timed repeats, with rep and seed columns
#   results/baseline_<model>.csv / _rep.csv  the baseline, same split
#   traces/<model>_S<S>_<routing>_<capacity>_k<k>/          one trace
#   traces/<model>_S<S>_<routing>_<capacity>_k<k>_x<N>/repNN/  trace repeats
#   results/<model>_timelines.csv, _buffers.csv, _padding.csv, _repeats_summary.csv  summaries
#   ../experiments/<model>/charts/           charts, from "plots"
# Locate code/FlashMoE (sbatch runs a copy of this script, so fall back to the submit directory) and work from there
FM_ROOT=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
while [ "$FM_ROOT" != / ] && [ ! -f "$FM_ROOT/bench/moe_harness.py" ]; do FM_ROOT=$(dirname "$FM_ROOT"); done
[ -f "$FM_ROOT/bench/moe_harness.py" ] || FM_ROOT=${SLURM_SUBMIT_DIR:?run this from code/FlashMoE}
cd "$FM_ROOT" || exit 1
export PYTHONPATH="$FM_ROOT:$FM_ROOT/bench:$FM_ROOT/postprocess:$FM_ROOT/plots${PYTHONPATH:+:$PYTHONPATH}"
MODEL=${1:?usage: run_model.sh MODEL check|E1|E2|E3|E5|crossover|plots}
EXP=${2:?usage: run_model.sh MODEL check|E1|E2|E3|E5|crossover|plots}
REPEATS=${REPEATS:-1}
TRACE_REPEATS=${TRACE_REPEATS:-1}
TRACES=${TRACES:-1}
BASELINE=${BASELINE:-1}
GPUS=${GPUS:-4}
try() { "$@" || echo "FAILED: $*"; }

if [ "$EXP" = plots ]; then  # login node: NERSC's python has matplotlib, the FlashMoE env doesn't
  module load python 2>/dev/null
  out=../experiments/${MODEL}/charts
  mkdir -p "$out"
  for d in traces/${MODEL}_S*/; do
    case $d in *_x*/) continue ;; esac  # repeats are summarized, not drawn one by one
    for npz in "$d"rank*.npz; do  # plots/moe_plot.py reads the rank*.csv timelines that postprocess/moe_timeline.py writes
      [ -e "${npz%.npz}.csv" ] || python postprocess/moe_timeline.py "$npz" > /dev/null || echo "FAILED: postprocess/moe_timeline.py $npz"
    done
    try python plots/moe_plot.py "$d" && try python plots/moe_plot_flow.py "$d"
    name=$(basename "$d")
    for png in "$d"*.png; do cp "$png" "$out/${name}__$(basename "$png")"; done
  done
  try python plots/moe_plot_model.py "$MODEL"
  try python postprocess/moe_allocator_sim.py "$MODEL"  # what other allocators would need, from the same traces and runs
  echo "charts -> $out"
  exit 0
fi

source "$FM_ROOT/../flashmoe-env.sh"  # before set -u: it reads variables that may be unset
# Compiled kernels go to scratch: every new shape adds a build folder, and builds in the 40 GiB home
# quota filled it on 2026-11-22 ("Disk quota exceeded"), failing most of the crossover runs.
export FLASHMOE_CACHE_DIR=${FLASHMOE_CACHE_DIR:-$PSCRATCH/flashmoe_kernels}
set -u
command -v torchrun > /dev/null || { echo "torchrun not found: set FLASHMOE_ENV to your conda env name"; exit 1; }
python -c "import moe_harness as m, sys; sys.exit('$MODEL' not in m.MODELS)" \
  || { echo "unknown model $MODEL: add it to MODELS in bench/moe_harness.py"; exit 1; }
seen=$(nvidia-smi -L 2>/dev/null | wc -l)
[ "$seen" -ge "$GPUS" ] || { echo "needs $GPUS GPUs, sees $seen on $(hostname): launch through srun inside the allocation"; exit 1; }

K=$(python -c "import moe_harness as m; print(m.MODELS['$MODEL']['k'])")
if [ "$REPEATS" -gt 1 ]; then
  SUFFIX=_rep
  timing=(--repeats "$REPEATS" --timing-iters "${TIMING_ITERS:-32}")
  base_rep=(--repeats "$REPEATS")
else
  SUFFIX=
  timing=()
  [ -n "${TIMING_ITERS:-}" ] && timing=(--timing-iters "$TIMING_ITERS")
  base_rep=()
fi

harness() { timeout "${RUN_TIMEOUT:-3600}" torchrun --nproc_per_node="$GPUS" bench/moe_harness.py --model "$MODEL" "$@"; }
baseline() { timeout "${RUN_TIMEOUT:-3600}" torchrun --nproc_per_node="$GPUS" bench/moe_baseline.py --model "$MODEL" "$@"; }

# configs: one line of harness arguments per configuration; "" is the base configuration
case $EXP in
  check) configs=() ;;
  E1) configs=("") ;;
  E2) configs=("--tokens-per-rank 512" "--tokens-per-rank 1024" "--tokens-per-rank 2048" "--tokens-per-rank 4096") ;;
  E3) configs=()
      for r in uniform mild heavy; do for c in default nodrop; do configs+=("--routing $r --capacity $c"); done; done ;;
  E5) half=$(( K / 2 > 0 ? K / 2 : 1 ))
      configs=("--k $half" "--k $K" "--k $(( K * 2 ))") ;;
  crossover) configs=()
      for s in ${S_LIST:-16 32 64 128 256 512 1024 2048 4096}; do configs+=("--tokens-per-rank $s"); done ;;
  *) echo "unknown experiment $EXP: use check, E1, E2, E3, E5, crossover or plots"; exit 1 ;;
esac

if [ "$EXP" = check ]; then
  echo "== check FlashMoE"
  harness --check --no-timing --exp check --out results/check_${MODEL}.csv || { echo "FAILED: FlashMoE check"; exit 1; }
  echo "== check baseline"
  baseline --check --no-graph --out results/check_baseline_${MODEL}.csv || { echo "FAILED: baseline check"; exit 1; }
  # error_pct = share of output values outside rtol 8e-2, atol 8e-3 of the reference (Mixtral: 0.0%)
  python - "$MODEL" <<'EOF'
import csv, sys
rows = [r for r in csv.DictReader(open(f"results/check_{sys.argv[1]}.csv")) if r.get("error_pct") not in ("", None)]
worst = max(float(r["error_pct"]) for r in rows[-8:]) if rows else float("nan")
print(f"FlashMoE check: worst GPU has {worst}% of output values outside tolerance")
if not worst <= 0.5:
    print("WARNING: above 0.5%. Runs still finish and timing is unaffected, but look into accuracy before trusting outputs")
EOF
  echo "check finished for $MODEL (see the error line above)"
  exit 0
fi

trace_dir() { # trace folder name, as run_trace.sh names it
  local s=1024 r=uniform c=default k=model a=($1) i
  for ((i = 0; i + 1 < ${#a[@]}; i++)); do
    case ${a[i]} in
      --tokens-per-rank) s=${a[i + 1]} ;; --routing) r=${a[i + 1]} ;;
      --capacity) c=${a[i + 1]} ;; --k) k=${a[i + 1]} ;;
    esac
  done
  [ "$k" = "$K" ] && k=model  # the model's own k shares the base trace's folder name
  echo "traces/${MODEL}_S${s}_${r}_${c}_k${k}"
}

for cfg in "${configs[@]}"; do
  read -r -a args <<< "$cfg"
  if [ "$TRACES" = 1 ]; then
    dir=$(trace_dir "$cfg")
    if [ "$TRACE_REPEATS" -gt 1 ]; then
      echo "== trace x$TRACE_REPEATS ${cfg:-base}"
      try harness "${args[@]}" --exp trace --out results/traces_${MODEL}_rep.csv \
        --trace "${dir}_x${TRACE_REPEATS}" --repeats "$TRACE_REPEATS"
    elif [ -e "$dir/rank0.npz" ]; then
      echo "== trace ${cfg:-base}: $dir already exists, skipped"
    else
      echo "== trace ${cfg:-base}"
      try harness "${args[@]}" --exp trace --out results/traces_${MODEL}.csv --trace "$dir"
    fi
  fi
  echo "== $EXP timed x$REPEATS ${cfg:-base}"
  try harness "${args[@]}" --exp "$EXP" --out "results/${EXP}_${MODEL}${SUFFIX}.csv" "${timing[@]}"
  if [ "$BASELINE" = 1 ]; then
    echo "== baseline x$REPEATS ${cfg:-base}"
    try baseline "${args[@]}" --out "results/baseline_${MODEL}${SUFFIX}.csv" "${base_rep[@]}"
  fi
done

# Summaries from whatever exists so far. postprocess/moe_buffers.py only knows some tile shapes and E <= 8.
[ "$TRACES" = 1 ] && { try python postprocess/moe_results.py "$MODEL"; try python postprocess/moe_buffers.py "$MODEL"; }
if [ "$REPEATS" -gt 1 ] || [ "$TRACE_REPEATS" -gt 1 ]; then try python postprocess/moe_repeats_summary.py "$MODEL"; fi
echo "$MODEL $EXP finished. Charts: scripts/run_model.sh $MODEL plots (login node)"
