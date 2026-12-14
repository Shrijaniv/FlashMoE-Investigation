#!/bin/bash
# Why does FlashMoE segfault in nvshmem.init across 2 nodes? Narrows it down layer by layer, on
# 2 nodes with 1 GPU each. Run inside a 2-node allocation, from a login node:
#   salloc -N 2 --gpus-per-node=2 -C "gpu&hbm40g" -A m4999 -q interactive -t 00:30:00 bash run_e4_diag.sh
# (Everything here goes through srun, so it runs on the compute nodes.)
#   T1  NVSHMEM's own put-latency test (C, PMI2 start): does NVSHMEM over libfabric work at all?
#   T2  nvshmem.core from Python with mpi4py, no torch: does the Python binding's init work?
#   T3  quickstart.py launched as in the README's tested Slingshot recipe (srun, mpi4py, no torchrun)
# Each test runs with the default Cray libfabric 2.3.1 and with NERSC's 1.20.1.
# Locate code/FlashMoE (sbatch runs a copy of this script, so fall back to the submit directory) and work from there
FM_ROOT=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
while [ "$FM_ROOT" != / ] && [ ! -f "$FM_ROOT/bench/moe_harness.py" ]; do FM_ROOT=$(dirname "$FM_ROOT"); done
[ -f "$FM_ROOT/bench/moe_harness.py" ] || FM_ROOT=${SLURM_SUBMIT_DIR:?run this from code/FlashMoE}
cd "$FM_ROOT" || exit 1
export PYTHONPATH="$FM_ROOT:$FM_ROOT/bench:$FM_ROOT/postprocess:$FM_ROOT/plots${PYTHONPATH:+:$PYTHONPATH}"
source "$FM_ROOT/../flashmoe-env.sh"  # before set -u: it reads variables that may be unset
set -u
NVS=${NVS:-/global/cfs/cdirs/m4999/team12/libnvshmem-linux-x86_64-3.4.5_cuda13-archive}
LF_OLD=/global/common/software/nersc9/libfabric/1.20.1/lib64
common=(NVSHMEM_REMOTE_TRANSPORT=libfabric NVSHMEM_LIBFABRIC_PROVIDER=cxi FI_CXI_OPTIMIZED_MRS=0
        NVSHMEM_DEBUG=WARN FI_LOG_LEVEL=warn PYTHONFAULTHANDLER=1)
on2() { # on2 SECONDS srun-args... -- command... : 1 task and 1 GPU on each node
  local t=$1; shift
  timeout "$t" srun -N 2 --ntasks-per-node=1 --gpus-per-node=1 "$@"
}

for lf in default 1.20.1; do
  if [ $lf = default ]; then path=$LD_LIBRARY_PATH; else path=$LF_OLD:$LD_LIBRARY_PATH; fi
  envs=(env "${common[@]}" LD_LIBRARY_PATH="$path")
  echo "################ libfabric $lf"
  on2 60 "${envs[@]}" bash -c 'echo "$(hostname): $(ldd '"$NVS"'/lib/nvshmem_transport_libfabric.so.3 | grep libfabric.so)"'

  echo "== T1 libfabric=$lf: NVSHMEM put latency (no Python)"
  on2 180 --mpi=pmi2 "${envs[@]}" NVSHMEM_BOOTSTRAP=PMI NVSHMEM_BOOTSTRAP_PMI=PMI2 \
    "$NVS/bin/perftest/device/pt-to-pt/shmem_put_latency"
  echo "== T1 libfabric=$lf exit $?"

  echo "== T2 libfabric=$lf: nvshmem.core init from Python, no torch"
  on2 180 "${envs[@]}" python bench/nvshmem_init_test.py
  echo "== T2 libfabric=$lf exit $?"

  echo "== T3 libfabric=$lf: quickstart.py, README launch (Llama-4-Scout shapes, E=16, k=1)"
  on2 600 "${envs[@]}" python quickstart.py
  echo "== T3 libfabric=$lf exit $?"
done
echo "diagnostic finished"
