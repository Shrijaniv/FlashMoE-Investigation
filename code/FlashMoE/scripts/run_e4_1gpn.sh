#!/bin/bash
#SBATCH --nodes=2 --gpus-per-node=2 --constraint=gpu&hbm40g --account=m4999 --qos=debug --time=00:30:00
#SBATCH --job-name=flashmoe-e4-1gpn --output=traces/slurm-%j.out
# E4, one GPU per node: the same 2-GPU MoE layer over NVLink (1 node) and over Slingshot (2 nodes).
#   FLASHMOE_ENV=<your env> sbatch run_e4_1gpn.sh          TRACE=1 also records one 2-node trace at the end
#   ONLY_REMOTE=1 runs only the FlashMoE 2-node steps. MODEL=<name> picks another model (default mixtral-8x7b)
# World size is 2 in both setups, so each GPU holds 4 of Mixtral's 8 experts and only the link changes.
# Steps run in priority order, so a short allocation still gets the important ones. A failure is logged and
# the job carries on, except that a failed 2-node --check skips the other FlashMoE 2-node runs.
# Results: results/E4_1gpn_mixtral-8x7b.csv (FlashMoE, has nodes and gpus columns),
#          results/E4_1gpn_baseline_{1node,2node}.csv (non-fused baseline, which has no nodes column).
# Locate code/FlashMoE (sbatch runs a copy of this script, so fall back to the submit directory) and work from there
FM_ROOT=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
while [ "$FM_ROOT" != / ] && [ ! -f "$FM_ROOT/bench/moe_harness.py" ]; do FM_ROOT=$(dirname "$FM_ROOT"); done
[ -f "$FM_ROOT/bench/moe_harness.py" ] || FM_ROOT=${SLURM_SUBMIT_DIR:?run this from code/FlashMoE}
cd "$FM_ROOT" || exit 1
export PYTHONPATH="$FM_ROOT:$FM_ROOT/bench:$FM_ROOT/postprocess:$FM_ROOT/plots${PYTHONPATH:+:$PYTHONPATH}"
source "$FM_ROOT/../flashmoe-env.sh"  # before set -u: it reads variables that may be unset
set -u
command -v torchrun > /dev/null || { echo "torchrun not found: set FLASHMOE_ENV to your conda env name"; exit 1; }

MODEL=${MODEL:-mixtral-8x7b}
OUT=results/E4_1gpn_${MODEL}.csv
HEAD=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export GLOO_SOCKET_IFNAME=hsn0  # gloo and the c10d store go over the high-speed network

# NVSHMEM across nodes: libfabric on Slingshot's cxi provider, as in the README's tested recipe.
# FI_CXI_OPTIMIZED_MRS=0: NVSHMEM warns it may hang if this is set to anything else. Job 61776004 used
# "false" and segfaulted right after NVSHMEM started.
# Job 61776538 still segfaulted inside nvshmem.init, during libfabric transport setup, with the default
# Cray libfabric 2.3.1. NERSC's own nvshmem/3.2.5 module pins libfabric 1.20.1, so the 2-node runs use
# that (LIBFABRIC_DIR=... overrides it). Only FlashMoE's 2-node steps get it.
LIBFABRIC_DIR=${LIBFABRIC_DIR:-/global/common/software/nersc9/libfabric/1.20.1/lib64}
nvshmem_remote=(LD_LIBRARY_PATH=$LIBFABRIC_DIR:$LD_LIBRARY_PATH
                NVSHMEM_REMOTE_TRANSPORT=libfabric NVSHMEM_LIBFABRIC_PROVIDER=cxi FI_CXI_OPTIMIZED_MRS=0)

# NCCL across nodes: the settings of NERSC's nccl/2.29.2-cu13 module, which adds the libfabric plugin.
# Without them NCCL falls back to TCP sockets and the baseline would be unfairly slow. Only the
# baseline gets these, so they can't change how NVSHMEM behaves.
NCCL_PLUGIN=/global/common/software/nersc9/nccl/2.29.2-cu13/plugin/lib
nccl_remote=(LD_LIBRARY_PATH=$NCCL_PLUGIN:$LD_LIBRARY_PATH NCCL_NET="AWS Libfabric" NCCL_SOCKET_IFNAME=hsn
             NCCL_CROSS_NIC=2 NCCL_NET_GDR_LEVEL=PHB FI_CXI_DISABLE_HOST_REGISTER=1 FI_CXI_RDZV_THRESHOLD=0)

step() { # step LABEL command... : logs FAILED and returns the status. The launchers below add the timeout
  local label=$1; shift
  echo "== $label"
  "$@"
  local rc=$?
  [ $rc -eq 0 ] || echo "FAILED ($rc): $label"
  return $rc
}

one_node() { # 2 GPUs on the first node, NVLink between them
  timeout "${RUN_TIMEOUT:-600}" srun --nodes=1 --ntasks=1 --gpus-per-node=2 -w "$HEAD" \
    torchrun --standalone --nnodes=1 --nproc_per_node=2 "$@"
}

two_nodes() { # 1 GPU on each node, Slingshot between them. env VAR=... settings go first
  local envs=()
  while [ $# -gt 0 ] && [[ $1 == *=* ]]; do envs+=("$1"); shift; done
  env "${envs[@]}" timeout "${RUN_TIMEOUT:-600}" srun --nodes=2 --ntasks-per-node=1 --gpus-per-node=1 \
    torchrun --nnodes=2 --nproc_per_node=1 \
    --rdzv_backend=c10d --rdzv_id="$SLURM_JOB_ID" --rdzv_endpoint="$HEAD:29500" "$@"
}

# ONLY_REMOTE=1 runs just the FlashMoE 2-node steps, for when the rest already ran
local_step() { [ "${ONLY_REMOTE:-0}" = 1 ] || step "$@"; }

harness=(bench/moe_harness.py --model "$MODEL" --exp E4_1gpn --out "$OUT")

# 1. Correctness across nodes. NVSHMEM_DEBUG=INFO logs transport setup, and the fault handler prints
#    the Python stack if it segfaults again.
srun --nodes=2 --ntasks-per-node=1 --gpus-per-node=1 bash -c 'echo "$(hostname): $(nvidia-smi -L)"'  # one GPU per node?
if step "FlashMoE 2-node check S=1024" two_nodes "${nvshmem_remote[@]}" NVSHMEM_DEBUG=INFO PYTHONFAULTHANDLER=1 \
     "${harness[@]}" --tokens-per-rank 1024 --check --no-timing; then
  remote_ok=1
else
  remote_ok=0
  echo "2-node FlashMoE failed its check, so the other FlashMoE 2-node runs are skipped"
fi

# 2. The main comparison at S=1024: same 2 GPUs, NVLink vs. Slingshot, FlashMoE vs. baseline.
local_step "FlashMoE 1-node S=1024" one_node "${harness[@]}" --tokens-per-rank 1024
[ $remote_ok -eq 1 ] && step "FlashMoE 2-node S=1024" two_nodes "${nvshmem_remote[@]}" "${harness[@]}" --tokens-per-rank 1024
local_step "baseline 1-node S=1024" one_node bench/moe_baseline.py --model "$MODEL" --tokens-per-rank 1024 \
  --out results/E4_1gpn_baseline_1node.csv
# NCCL_DEBUG=INFO shows which network NCCL used: look for "NET/OFI" (good) or "NET/Socket" (TCP fallback)
local_step "baseline 2-node S=1024" two_nodes "${nccl_remote[@]}" NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET \
  bench/moe_baseline.py --model "$MODEL" --tokens-per-rank 1024 --out results/E4_1gpn_baseline_2node.csv

# 3. Larger S, where more bytes cross the link.
local_step "FlashMoE 1-node S=4096" one_node "${harness[@]}" --tokens-per-rank 4096
[ $remote_ok -eq 1 ] && step "FlashMoE 2-node S=4096" two_nodes "${nvshmem_remote[@]}" "${harness[@]}" --tokens-per-rank 4096
local_step "baseline 1-node S=4096" one_node bench/moe_baseline.py --model "$MODEL" --tokens-per-rank 4096 \
  --out results/E4_1gpn_baseline_1node.csv
local_step "baseline 2-node S=4096" two_nodes "${nccl_remote[@]}" \
  bench/moe_baseline.py --model "$MODEL" --tokens-per-rank 4096 --out results/E4_1gpn_baseline_2node.csv

# 4. Optional: one 2-node trace. The timeline code was only reasoned through for NVLink, so check it.
if [ "${TRACE:-0}" = 1 ] && [ $remote_ok -eq 1 ]; then
  dir=traces/${MODEL}_S1024_uniform_default_kmodel_2node1gpn
  step "FlashMoE 2-node trace S=1024" two_nodes "${nvshmem_remote[@]}" \
    "${harness[@]}" --tokens-per-rank 1024 --trace "$dir" \
    && for f in "$dir"/rank*.npz; do python postprocess/moe_timeline.py "$f" || echo "FAILED: timeline $f"; done
fi
echo "E4 one-GPU-per-node job finished. Check above for FAILED lines."
