# FlashMoE (CUDA 13) environment on Perlmutter.
# Usage: source code/flashmoe-env.sh   (the run scripts in FlashMoE/ source it themselves)
# Uses your own conda env (default name "flashmoe"); override with FLASHMOE_ENV=<name>.
# Do not source this in shells used for vLLM (CUDA 12).
module load cudatoolkit/13.2
module unload nvshmem 2>/dev/null
eval "$(conda shell.bash hook)"
conda activate ${FLASHMOE_ENV:-flashmoe}
# Full NVSHMEM 3.4.5 redist (same version as the pip wheel, but ships CMake config + libnvshmem_host.so)
# NVSHMEM and MathDX are large downloads unpacked once in the team's project folder; point these elsewhere if needed.
NVS=${NVS:-/global/cfs/cdirs/m4999/team12/libnvshmem-linux-x86_64-3.4.5_cuda13-archive}
export NVSHMEM_LIB_HOME=$NVS/lib
export MATHDX_ROOT=${MATHDX_ROOT:-/global/cfs/cdirs/m4999/team12/nvidia-mathdx-26.10.0-cuda13/nvidia/mathdx/26.10}
export CMAKE_PREFIX_PATH=$NVS:$MATHDX_ROOT:$CMAKE_PREFIX_PATH
export LD_LIBRARY_PATH=$NVSHMEM_LIB_HOME:$LD_LIBRARY_PATH
export NVSHMEM_DISABLE_CUDA_VMM=1
# /usr/bin/c++ is GCC 7.5 (no C++20); force GCC 14 for CMake and nvcc's host compiler
export CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14
