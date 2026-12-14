#!/bin/bash
#SBATCH --nodes=2 --gpus-per-node=4 --constraint=gpu&hbm40g --account=m4999 --qos=debug --time=00:30:00
#SBATCH --job-name=flashmoe-e4 --output=traces/slurm-%j.out
# E4 needs a 2-node allocation; it runs both node counts. Check the output for FAILED.
# Locate code/FlashMoE (sbatch runs a copy of this script, so fall back to the submit directory) and work from there
FM_ROOT=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
while [ "$FM_ROOT" != / ] && [ ! -f "$FM_ROOT/bench/moe_harness.py" ]; do FM_ROOT=$(dirname "$FM_ROOT"); done
[ -f "$FM_ROOT/bench/moe_harness.py" ] || FM_ROOT=${SLURM_SUBMIT_DIR:?run this from code/FlashMoE}
cd "$FM_ROOT" || exit 1
export PYTHONPATH="$FM_ROOT:$FM_ROOT/bench:$FM_ROOT/postprocess:$FM_ROOT/plots${PYTHONPATH:+:$PYTHONPATH}"
RUN_TIMEOUT=600 scripts/legacy/run_experiments.sh E4 mixtral-8x7b
