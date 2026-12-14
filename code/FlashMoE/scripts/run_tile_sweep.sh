#!/bin/bash
# Adaptive tile sizing: does a smaller expert-GEMM tile beat FlashMoE's default 128 rows when slots are
# mostly padding? Times the same configs at several tile heights (FLASHMOE_TILE_M), after checking each
# tile against the reference. Leaves run_model.sh and its results untouched.
#
#   scripts/run_tile_sweep.sh MODEL            e.g. qwen3-30b, moonlight-16b, qwen3-235b, mixtral-8x22b
#
# Settings (environment):
#   TILES="default 64 32"        tile heights to try (auto = smallest tile >= EC; it repeats one of these); default = FlashMoE's own choice (128 at S >= 128)
#   REPEATS=10                   seeds per timed config (median is what to compare)
#   CONFIGS="base half 512 double"  which settings to run
#   CHECK=1                      correctness check per tile before timing (0 to skip)
#   GPUS=4
#   RUN_TIMEOUT=900              seconds per torchrun (a build is ~5 min); a hung kernel is killed after this
#
# Configs: the model's base (S=1024, own k), half top-k, and S=512, i.e. the padded settings where
# FlashMoE lost, plus double top-k (full tiles) as a control where a smaller tile should not help.
#
# Output: results/tile_<model>.csv (one file; the tile column says which run), results/tile_check_<model>_bm<t>.csv
#
# Launch:
#   salloc -N 1 --gpus=4 -C "gpu&hbm40g" -A m4999 -q interactive -t 01:00:00 \
#     srun -N 1 -n 1 --gpus-per-node=4 scripts/run_tile_sweep.sh qwen3-30b
# Locate code/FlashMoE (sbatch runs a copy of this script, so fall back to the submit directory) and work from there
FM_ROOT=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
while [ "$FM_ROOT" != / ] && [ ! -f "$FM_ROOT/bench/moe_harness.py" ]; do FM_ROOT=$(dirname "$FM_ROOT"); done
[ -f "$FM_ROOT/bench/moe_harness.py" ] || FM_ROOT=${SLURM_SUBMIT_DIR:?run this from code/FlashMoE}
cd "$FM_ROOT" || exit 1
export PYTHONPATH="$FM_ROOT:$FM_ROOT/bench:$FM_ROOT/postprocess:$FM_ROOT/plots${PYTHONPATH:+:$PYTHONPATH}"
set -o pipefail
MODEL=${1:?usage: scripts/run_tile_sweep.sh MODEL}
export FLASHMOE_ENV=${FLASHMOE_ENV:-final}  # your conda env; the shared env script defaults to "flashmoe"
source "$FM_ROOT/../flashmoe-env.sh"
export FLASHMOE_CACHE_DIR=${FLASHMOE_CACHE_DIR:-$PSCRATCH/flashmoe_kernels}
set -u
command -v torchrun > /dev/null || { echo "torchrun not found: set FLASHMOE_ENV to your conda env name"; exit 1; }
GPUS=${GPUS:-4}
REPEATS=${REPEATS:-10}
CHECK=${CHECK:-1}
TILES=${TILES:-default 64 32}
n=$(nvidia-smi -L 2> /dev/null | wc -l)
[ "$n" -ge "$GPUS" ] || { echo "sees $n GPUs, needs $GPUS: run inside srun on a GPU node"; exit 1; }

K=$(python -c "import moe_harness as m; print(m.MODELS['$MODEL']['k'])")
half=$(( K / 2 > 0 ? K / 2 : 1 ))
configs=()
for c in ${CONFIGS:-base half 512 double}; do
  case $c in
    base) configs+=("") ;; half) configs+=("--k $half") ;; 512) configs+=("--tokens-per-rank 512") ;;
    double) configs+=("--k $(( K * 2 ))") ;; *) echo "unknown config $c: use base half 512 double"; exit 1 ;;
  esac
done
mkdir -p results
# A job killed mid-compile leaves .build.lock behind, and later runs then wait on it forever (cost two runs on
# 2026-12-06). Builds take ~5 min, so a lock older than 30 min is stale.
find "$FLASHMOE_CACHE_DIR" -maxdepth 2 -name .build.lock -mmin +30 -print -delete 2> /dev/null | sed 's/^/removed stale lock: /'
out=results/tile_${MODEL}.csv
tmp=$(mktemp -d)

harness() { timeout "${RUN_TIMEOUT:-900}" torchrun --nproc_per_node="$GPUS" bench/moe_harness.py --model "$MODEL" "$@"; }

for t in $TILES; do
  if [ "$t" = default ]; then unset FLASHMOE_TILE_M; else export FLASHMOE_TILE_M=$t; fi
  for cfg in "${configs[@]}"; do
    read -r -a args <<< "$cfg"
    name="${cfg:-base}"
    if [ "$CHECK" = 1 ]; then
      echo "== check tile=$t $name"
      harness "${args[@]}" --check --no-timing --exp check --out "results/tile_check_${MODEL}_bm${t}.csv" \
        || { echo "FAILED check tile=$t $name: not timing it"; continue; }
    fi
    echo "== timed tile=$t $name x$REPEATS"
    part=$tmp/part.csv
    rm -f "$part"
    harness "${args[@]}" --exp "tile_$t" --out "$part" --repeats "$REPEATS" || { echo "FAILED timed tile=$t $name"; continue; }
    # add a tile column and append to the single output file
    python - "$part" "$out" "$t" <<'EOF'
import csv, os, sys
part, out, tile = sys.argv[1:]
rows = list(csv.DictReader(open(part)))
for r in rows:
    r["tile"] = tile
new = not os.path.exists(out)
with open(out, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
    if new:
        w.writeheader()
    w.writerows(rows)
EOF
  done
done
rm -rf "$tmp"
echo "done -> $out"
