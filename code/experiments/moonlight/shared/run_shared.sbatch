#!/bin/bash -l
#SBATCH --job-name=moonlight-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --constraint=gpu&hbm40g
#SBATCH --account=m4999
#SBATCH --qos=regular
#SBATCH --time=02:00:00

set -eo pipefail
root=$SLURM_SUBMIT_DIR
export FLASHMOE_ENV=flashmoe PYTHONDONTWRITEBYTECODE=1
module load conda
source "$SLURM_SUBMIT_DIR/flashmoe-env.sh"   # submit from code/
work="$root/shared-$SLURM_JOB_ID"
mkdir -p "$work"
cd "$work"

launch() {
    timeout 600 srun -N 1 -n 1 --gpus-per-node=4 torchrun --nproc_per_node=4 "$root/FlashMoE/$1" "${@:2}"
}
run_case() {
    local exp=$1 tokens=$2 k=$3 routing=$4 capacity=$5 repeats=$6
    local args=(--model moonlight-16b --tokens-per-rank "$tokens" --k "$k" --routing "$routing" --capacity "$capacity")
    echo "CASE $exp $tokens $k $routing $capacity"
    launch moe_harness_shared.py "${args[@]}" --exp "$exp" --out flashmoe.csv --repeats "$repeats" --timing-iters 32
    launch moe_baseline_shared.py "${args[@]}" --out baseline.csv --repeats "$repeats"
}
launch moe_harness_shared.py --model moonlight-16b --check --no-timing --out check.csv
run_case E1 1024 6 uniform default 5
python "$root/FlashMoE/shared_report.py" . pilot.md

for tokens in 512 2048 4096; do run_case E2 "$tokens" 6 uniform default 5; done
run_case E3 1024 6 uniform nodrop 5
for routing in mild heavy; do
    for capacity in default nodrop; do run_case E3 1024 6 "$routing" "$capacity" 5; done
done
for k in 3 12; do run_case E5 1024 "$k" uniform default 5; done
python "$root/FlashMoE/shared_report.py" . moonlight-shared-results.md --full
touch validated.complete
