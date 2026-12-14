# E4 multi-node FlashMoE on Perlmutter: handoff

As of 2026-11-22. FlashMoE can't run across nodes on our setup. It segfaults while NVSHMEM starts its network transport, before any FlashMoE kernel runs. NVSHMEM's own C test program crashes the same way, so the fault is in the NVSHMEM 3.4.5 CUDA 13 package we use on Slingshot, not in FlashMoE. Everything on one node works.

**What's needed:** an NVSHMEM build whose libfabric transport works on Slingshot (cxi provider) with CUDA 13. Then rerun `FlashMoE/scripts/run_e4_1gpn.sh`.

## Setup

| Item | Value |
|---|---|
| Nodes | Perlmutter GPU nodes, 4x A100-SXM4-40GB each, `-C "gpu&hbm40g"` |
| Network | Slingshot 11, libfabric `cxi` provider |
| Env | `source code/flashmoe-env.sh` with `FLASHMOE_ENV=<your conda env>` (sv554 uses `final`): cudatoolkit/13.2, gcc-14 |
| NVSHMEM | 3.4.5 CUDA 13 redist at `libnvshmem-linux-x86_64-3.4.5_cuda13-archive/`, plus the matching pip wheel (`nvshmem.core`) in the conda env |
| libfabric | default `/opt/cray/libfabric/2.3.1`; also tried NERSC's `/global/common/software/nersc9/libfabric/1.20.1/lib64` |
| FlashMoE | `FlashMoE/` (shared copy with local patches, see [FLASHMOE_SETUP.md](../../notes/FLASHMOE_SETUP.md)) |

The E4 layout is 2 GPUs in both setups, so each GPU holds 4 of Mixtral-8x7B's 8 experts and only the link changes: 1 node with 2 GPUs (NVLink), or 2 nodes with 1 GPU each (Slingshot).

NVSHMEM settings for the 2-node runs: `NVSHMEM_REMOTE_TRANSPORT=libfabric NVSHMEM_LIBFABRIC_PROVIDER=cxi FI_CXI_OPTIMIZED_MRS=0 NVSHMEM_DISABLE_CUDA_VMM=1`.

## Results that did run

The non-fused baseline (NCCL all-to-all + cuBLAS) runs across nodes. NCCL used NERSC's libfabric plugin (`nccl/2.29.2-cu13` settings) with GPUDirect RDMA; the log shows `NET/AWS Libfabric/3/GDRDMA`, not a TCP fallback.

| Run (2 GPUs, Mixtral-8x7B shapes) | NVLink, 1 node | Slingshot, 2 nodes | Network cost |
|---|---|---|---|
| Baseline, S=1024 | 4.24 ms | 4.68 ms | +10% |
| Baseline, S=4096 | 15.58 ms | 17.42 ms | +12% |
| FlashMoE, S=1024 | 6.02 ms | crashed | n/a |
| FlashMoE, S=4096 | 24.11 ms | not run | n/a |

FlashMoE on 2 GPUs matches its 1- and 4-GPU times (5.91 and 6.04 ms at S=1024), so its overlap hides NVLink traffic. Even if it hid all network time across nodes, its best case would be about its 1-node time (~6.0 ms), still slower than the baseline's 4.68 ms. That's an estimate, not a measurement.

Data: `FlashMoE/results/E4_1gpn_mixtral-8x7b.csv`, `E4_1gpn_baseline_1node.csv`, `E4_1gpn_baseline_2node.csv`.

## What was tried

| Job | Change | Outcome | Log (not included) |
|---|---|---|---|
| 61776004 | First 2-node run, torchrun, `FI_CXI_OPTIMIZED_MRS=false` | FlashMoE segfault (exit -11); NVSHMEM warned the setting should be 0. Baseline and 1-node runs fine | `e4_1gpn_20261122_000333.log` |
| 61776538 | `FI_CXI_OPTIMIZED_MRS=0`, `NVSHMEM_DEBUG=INFO`, Python fault handler | Same segfault, located inside `nvshmem.init`, right after NVSHMEM picked libfabric and printed "GDRCopy requested, but unused by transport. Disabling." | `e4_1gpn_remote_20261122_001148.log` |
| 61777137 | libfabric 1.20.1 first on `LD_LIBRARY_PATH` (NERSC's nvshmem/3.2.5 module pins it) | Same segfault | `e4_1gpn_remote_20261122_001617.log` |
| 61777977 | Diagnostic, below | Every test segfaults | `e4_diag_20261122_002304.log` |

The bootstrap itself works: the UID handshake between the two nodes completes (`COLLECTED ALL 2 HANDLES`) before the crash.

## Diagnosis

`FlashMoE/scripts/run_e4_diag.sh` ran three tests on 2 nodes with 1 GPU each, with both libfabric versions. The log confirms which libfabric each node loaded.

| Test | What runs | libfabric 2.3.1 | libfabric 1.20.1 |
|---|---|---|---|
| T1 | NVSHMEM's own `perftest/device/pt-to-pt/shmem_put_latency`, PMI2 start, no Python | segfault | segfault |
| T2 | `nvshmem.core` init from Python via mpi4py, no torch, no FlashMoE (`FlashMoE/bench/nvshmem_init_test.py`) | segfault | segfault |
| T3 | `quickstart.py` launched as in FlashMoE's README Slingshot recipe (srun, mpi4py, no torchrun) | segfault | segfault |

T1 rules out FlashMoE, torch, Python and the launcher. **Likely cause:** NVIDIA's redist was built against a generic libfabric (its build info says `LIBFABRIC_HOME=/data/tmp/libfabric_install`), and its libfabric transport crashes with HPE's cxi provider. NERSC builds NVSHMEM itself for this reason, but its module (nvshmem/3.2.5) is CUDA 12.9 and older than the 3.4.5 FlashMoE expects.

## Suggested next steps

1. **Build NVSHMEM 3.4.5 from source** against `/opt/cray/libfabric/2.3.1` with CUDA 13.2 (`NVSHMEM_LIBFABRIC_SUPPORT=1`, `LIBFABRIC_HOME=/opt/cray/libfabric/2.3.1`, MPI/PMI support as needed). This compiles on a login node, no GPU time.
2. **Retest T1 first** with the new build: `salloc -N 2 --gpus-per-node=2 -C "gpu&hbm40g" -A m4999 -q interactive -t 00:30:00 bash FlashMoE/scripts/run_e4_diag.sh` after pointing `NVS` in the script at the new build.
3. **Point FlashMoE at the new build.** `flashmoe-env.sh` sets `NVSHMEM_LIB_HOME`, `CMAKE_PREFIX_PATH` and `LD_LIBRARY_PATH` from `NVS`; the JIT links against those. The Python side uses the pip `nvshmem.core` wheel, whose host library must match, so check which `libnvshmem_host.so` actually loads (T2 tests that path).
4. **Then run E4:** `ONLY_REMOTE=1` mode of `run_e4_1gpn.sh` for just the FlashMoE 2-node runs (the rest already ran).
5. **If the build doesn't fix it,** asking the FlashMoE authors is reasonable: their README reports multi-node results on libfabric over Slingshot 11. The team should decide that, since it's public.

## Files and how to reproduce

| File (in `FlashMoE/`) | What it does |
|---|---|
| `run_e4_1gpn.sh` | The E4 runs. `ONLY_REMOTE=1` runs only the FlashMoE 2-node steps; `TRACE=1` adds a 2-node trace; `LIBFABRIC_DIR` picks the libfabric for FlashMoE's 2-node runs (default 1.20.1) |
| `run_e4_diag.sh` | The T1–T3 diagnostic |
| `nvshmem_init_test.py` | T2: NVSHMEM init alone from Python |

Launch from a login node; both scripts send every GPU command through `srun`:

```bash
cd code/FlashMoE
FLASHMOE_ENV=<env> salloc -N 2 --gpus-per-node=2 -C "gpu&hbm40g" -A m4999 -q interactive -t 00:30:00 bash scripts/run_e4_1gpn.sh
```

**Pitfalls:**
- Under `salloc`, a command runs on the login node unless it goes through `srun`. The login node has 1 A100, so a 4-GPU script fails there with "invalid device ordinal".
- Don't launch one node's GPUs as separate tasks with `--gpus-per-task=1 --gpu-bind=closest`: NVSHMEM fails with "Peer GPU not accessible". Use one task per node with all its GPUs, or one GPU per node as here.
- The interactive queue (`-q interactive`) started within seconds every time; the debug batch queue can sit for 30 minutes.
