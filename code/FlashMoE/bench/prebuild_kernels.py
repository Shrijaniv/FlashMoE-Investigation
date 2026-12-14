"""Compile FlashMoE kernels ahead of time on a login node, so GPU allocations run instead of compile.

Builds the MoE, router and (with --reference) reference modules for the same shapes moe_harness.py
uses, into FLASHMOE_CACHE_DIR, through the same source generators flashmoe.initialize uses, so the
GPU run finds the cached .so (the cache key is the exact source). No GPU or NVSHMEM needed.

    source flashmoe-env.sh; export FLASHMOE_CACHE_DIR=$PSCRATCH/flashmoe_kernels
    FLASHMOE_TILE_M=64 python prebuild_kernels.py qwen3-30b --S 1024 --k 8 --reference

Assumes the single-node setup (topology NVLINK_ONLY, sm_80), like every run in this project.
"""
import sys as _sys, pathlib as _pathlib  # make bench/, postprocess/, plots/ and the patched flashmoe/ importable
_FM = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_FM)] + [str(_FM / _d) for _d in ("bench", "postprocess", "plots")]
import argparse
import math
import time

import moe_harness
import flashmoe
from flashmoe import router, reference
from flashmoe.jit import _get_compiled


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=sorted(moe_harness.MODELS))
    p.add_argument("--S", type=int, default=1024, help="tokens per GPU")
    p.add_argument("--k", type=int, default=None, help="top-k (default: the model's)")
    p.add_argument("--reference", action="store_true", help="also build the reference used by --check")
    p.add_argument("--arch", type=int, default=800)
    a = p.parse_args()
    m = moe_harness.MODELS[a.model]
    k = a.k or m["k"]
    ec = math.ceil(a.S / m["E"]) * k  # default capacity, as moe_harness computes it
    arg = flashmoe.InitArgs(data_type=flashmoe.DataType.BF16, mlp_type=flashmoe.MLPType.GATED,
                            act_type=flashmoe.ActivationType.SILU, tokens_per_rank=a.S, token_dim=m["H"],
                            ffn_size=m["I"], num_experts=m["E"], top_k=k, gpu_arch=a.arch, stream_ptr=0,
                            device_id=0, expert_peer_capacity=ec)
    arg.topo = flashmoe.Topology.NVLINK_ONLY
    jobs = [flashmoe.moe_source(arg), router.source(arg)]
    if a.reference:
        jobs.append(reference.source(arg))
    for prefix, name, src in jobs:
        t = time.time()
        print(f"building {name} ...", flush=True)
        try:
            _get_compiled(arg, src, prefix, name)
        except (ImportError, OSError) as e:  # loading the built .so needs a GPU driver; the build itself is cached
            print(f"  (built; not loadable here: {type(e).__name__})")
        print(f"  done in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
