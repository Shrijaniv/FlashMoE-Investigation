#!/bin/bash
#SBATCH --nodes=2 --gpus-per-node=4 --constraint=gpu&hbm40g --account=m4999 --qos=debug --time=00:30:00
#SBATCH --job-name=flashmoe-e4 --output=traces/slurm-%j.out
# E4 needs a 2-node allocation; it runs both node counts. Check the output for FAILED.
RUN_TIMEOUT=600 ./run_experiments.sh E4 mixtral-8x7b
