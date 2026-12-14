#!/bin/bash
# Site settings discovered from Team 12's working FlashMoE installation.
# Override TEAM12_DEPENDENCY_ROOT to use another copy of the same dependencies.
module load cudatoolkit/13.2
if module is-loaded nvshmem 2>/dev/null; then
    module unload nvshmem
fi
TEAM12_DEPENDENCY_ROOT="${TEAM12_DEPENDENCY_ROOT:-/global/cfs/cdirs/m4999/team12}"
TEAM12_NVSHMEM_ROOT="$TEAM12_DEPENDENCY_ROOT/libnvshmem-linux-x86_64-3.4.5_cuda13-archive"
export NVSHMEM_LIB_HOME="$TEAM12_NVSHMEM_ROOT/lib"
export MATHDX_ROOT="$TEAM12_DEPENDENCY_ROOT/nvidia-mathdx-26.10.0-cuda13/nvidia/mathdx/26.10"
export CMAKE_PREFIX_PATH="$TEAM12_NVSHMEM_ROOT:$MATHDX_ROOT:${CMAKE_PREFIX_PATH:-}"
export LD_LIBRARY_PATH="$NVSHMEM_LIB_HOME:${LD_LIBRARY_PATH:-}"
export NVSHMEM_DISABLE_CUDA_VMM=1
export NVSHMEM_SYMMETRIC_SIZE="${NVSHMEM_SYMMETRIC_SIZE:-4G}"
export CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14
test -d "$NVSHMEM_LIB_HOME" || { echo "NVSHMEM libraries missing: $NVSHMEM_LIB_HOME" >&2; return 1; }
test -d "$MATHDX_ROOT/external/cutlass" || { echo "MathDx/CUTLASS missing: $MATHDX_ROOT" >&2; return 1; }
