#!/bin/bash
# Compile the adaptive-tile kernels for run_tile_sweep.sh on the LOGIN node (no GPU time spent compiling).
#   scripts/prebuild_tile_sweep.sh MODEL        then run_tile_sweep.sh on a GPU node finds them cached
# Order: the pairs where a smaller tile should matter most first.
# Locate code/FlashMoE (sbatch runs a copy of this script, so fall back to the submit directory) and work from there
FM_ROOT=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
while [ "$FM_ROOT" != / ] && [ ! -f "$FM_ROOT/bench/moe_harness.py" ]; do FM_ROOT=$(dirname "$FM_ROOT"); done
[ -f "$FM_ROOT/bench/moe_harness.py" ] || FM_ROOT=${SLURM_SUBMIT_DIR:?run this from code/FlashMoE}
cd "$FM_ROOT" || exit 1
export PYTHONPATH="$FM_ROOT:$FM_ROOT/bench:$FM_ROOT/postprocess:$FM_ROOT/plots${PYTHONPATH:+:$PYTHONPATH}"
MODEL=${1:?usage: scripts/prebuild_tile_sweep.sh MODEL}
export FLASHMOE_ENV=${FLASHMOE_ENV:-final}
source "$FM_ROOT/../flashmoe-env.sh" > /dev/null 2>&1
export FLASHMOE_CACHE_DIR=${FLASHMOE_CACHE_DIR:-$PSCRATCH/flashmoe_kernels}
K=$(python -c "import moe_harness as m; print(m.MODELS['$MODEL']['k'])")
half=$(( K / 2 > 0 ? K / 2 : 1 ))
# tile:S:k
for job in ${JOBS:-"64:1024:$K" "32:1024:$half" "32:512:$K" "64:1024:$(( K * 2 ))" "64:1024:$half" "64:512:$K" "32:1024:$K"}; do
  IFS=: read -r t s k <<< "$job"
  echo "== tile=$t S=$s k=$k  $(date +%H:%M)"
  FLASHMOE_TILE_M=$t nice -n 10 python bench/prebuild_kernels.py "$MODEL" --S "$s" --k "$k" --reference || echo "FAILED tile=$t S=$s k=$k"
done
echo "all done $(date +%H:%M)"
