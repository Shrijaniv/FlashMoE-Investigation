#!/bin/bash
# Compile the adaptive-tile kernels for run_tile_sweep.sh on the LOGIN node (no GPU time spent compiling).
#   ./prebuild_tile_sweep.sh MODEL        then run_tile_sweep.sh on a GPU node finds them cached
# Order: the pairs where a smaller tile should matter most first.
MODEL=${1:?usage: ./prebuild_tile_sweep.sh MODEL}
cd "$(dirname "$0")"
export FLASHMOE_ENV=${FLASHMOE_ENV:-final}
source "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}/../flashmoe-env.sh" > /dev/null 2>&1
export FLASHMOE_CACHE_DIR=${FLASHMOE_CACHE_DIR:-$PSCRATCH/flashmoe_kernels}
K=$(python -c "import moe_harness as m; print(m.MODELS['$MODEL']['k'])")
half=$(( K / 2 > 0 ? K / 2 : 1 ))
# tile:S:k
for job in ${JOBS:-"64:1024:$K" "32:1024:$half" "32:512:$K" "64:1024:$(( K * 2 ))" "64:1024:$half" "64:512:$K" "32:1024:$K"}; do
  IFS=: read -r t s k <<< "$job"
  echo "== tile=$t S=$s k=$k  $(date +%H:%M)"
  FLASHMOE_TILE_M=$t nice -n 10 python prebuild_kernels.py "$MODEL" --S "$s" --k "$k" --reference || echo "FAILED tile=$t S=$s k=$k"
done
echo "all done $(date +%H:%M)"
