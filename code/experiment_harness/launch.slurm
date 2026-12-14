#!/bin/bash -l
# Resources are supplied by submit.py, based on the JSON configuration.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: launch.slurm CONFIG_JSON RESULTS_DIRECTORY [HARNESS_DIRECTORY]" >&2
    exit 2
fi
# Slurm copies this script into its spool directory: BASH_SOURCE is not the source path.
HARNESS_DIR="${3:-${HARNESS_DIR:-${SLURM_SUBMIT_DIR:-$PWD}/experiment_harness}}"
test -f "$HARNESS_DIR/run_experiment.py" || { echo "Invalid harness directory: $HARNESS_DIR" >&2; exit 2; }
HARNESS_CONFIG="$1"
HARNESS_RESULTS="$2"
module load conda
conda activate "${HARNESS_CONDA_ENV:-flashmoe}"
# Load the project's working CUDA/NVSHMEM/MathDx setup before launching:
# HARNESS_ENV_FILE=/absolute/path/to/environment.sh
if [[ -n "${HARNESS_ENV_FILE:-}" ]]; then
    source "$HARNESS_ENV_FILE"
else
    source "$HARNESS_DIR/perlmutter_env.sh"
fi
HARNESS_NODES="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["execution"]["nodes"])' "$HARNESS_CONFIG")"
HARNESS_GPUS="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["execution"]["gpus_per_node"])' "$HARNESS_CONFIG")"
if [[ "${SLURM_NNODES:?Run with sbatch}" -ne "$HARNESS_NODES" ]]; then
    echo "Slurm node count does not match configuration" >&2
    exit 2
fi
HARNESS_MASTER="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
HARNESS_PORT=$((20000 + SLURM_JOB_ID % 20000))
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export HARNESS_BUILD_JOBS="${HARNESS_BUILD_JOBS:-4}"
# One torchrun agent per node; every agent must see all GPUs assigned to that node.
# Configure NVSHMEM transport for multi-node runs in HARNESS_ENV_FILE.
srun --ntasks="$HARNESS_NODES" --ntasks-per-node=1 --gpu-bind=none --kill-on-bad-exit=1 \
    torchrun --nnodes="$HARNESS_NODES" --nproc-per-node="$HARNESS_GPUS" \
    --rdzv-backend=c10d --rdzv-endpoint="$HARNESS_MASTER:$HARNESS_PORT" \
    --rdzv-id="$SLURM_JOB_ID" --max-restarts=0 \
    "$HARNESS_DIR/run_experiment.py" --config "$HARNESS_CONFIG" --results "$HARNESS_RESULTS" \
    --flashmoe-root="${HARNESS_FLASHMOE_ROOT:-$HARNESS_DIR/vendor/FlashMoE}"
