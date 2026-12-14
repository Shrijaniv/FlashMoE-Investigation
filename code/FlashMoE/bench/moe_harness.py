"""FlashMoE memory harness: one MoE layer, one configuration per process.

Measures allocated memory, per-class filled (live) memory, dropped tokens and runtime, and
appends one CSV row per GPU. Plan: ../EXPERIMENT_PLAN.md. Sweeps: run_experiments.sh.

  torchrun --nproc_per_node=4 moe_harness.py --model mixtral-8x7b --out results/test.csv
  python moe_harness.py --model qwen3-235b --capacity nodrop --dry-run      # sizes only, no GPU

Weights are random: memory depends on shapes and on how many tokens each expert gets, not on
weight values. Routing is set through the router weights (see build_router).

"Filled" is the bytes a run writes into each buffer class, so it is an upper bound on what is
live at any one instant. Live memory over time needs the in-kernel timelines (plan step 2).
"""

import sys as _sys, pathlib as _pathlib  # make bench/, postprocess/, plots/ and the patched flashmoe/ importable
_FM = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_FM)] + [str(_FM / _d) for _d in ("bench", "postprocess", "plots")]
import argparse
import csv
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

ELEMENT_BYTES = 2  # bf16
TPS_BYTES = 8      # csrc/include/flashmoe/infra/packed.cuh
GIB = 1 << 30

# From each model's config.json. I is the per-expert FFN size. Shared experts are left out
# because FlashMoE does not run them (README), so Moonlight is routed experts only.
MODELS = {
    "mixtral-8x7b":  dict(H=4096, I=14336, E=8,   k=2),
    "mixtral-8x22b": dict(H=6144, I=16384, E=8,   k=2),
    "qwen3-30b":     dict(H=2048, I=768,   E=128, k=8),
    "qwen3-235b":    dict(H=4096, I=1536,  E=128, k=8),
    "moonlight-16b": dict(H=2048, I=1408,  E=64,  k=6),
}

# Target max/mean tokens per expert. None means no bias.
ROUTING = {"uniform": None, "mild": 1.5, "heavy": 3.0}


def tile_m(s: int) -> int:
    """heuristics::getMoETileM below sm_90 (tile.cuh)."""
    for t in (128, 64, 32):
        if s >= t:
            return t
    return 16


def tile_n(n: int) -> int:
    """heuristics::getTileN for 2-byte elements (tile.cuh)."""
    for t in (128, 96, 64, 48, 32, 24, 16, 8):
        if t <= n and n % t == 0:
            return t
    return 8


@dataclass
class Sizes:
    """Per-GPU allocations that are known exactly from the shapes (bootstrap.cuh initialize)."""
    S: int
    H: int
    I: int
    E: int
    k: int
    EC: int

    @property
    def bm(self) -> int:
        """Expert-GEMM tile height, honouring FLASHMOE_TILE_M like flashmoe.initialize does."""
        from flashmoe.jit import tile_m_override
        return tile_m_override(self.S, self.EC) or tile_m(self.S)

    @property
    def round_ec(self) -> int:
        return math.ceil(self.EC / self.bm) * self.bm

    @property
    def heap_cell(self) -> int:
        """One of the four heap regions: dispatch/combine x send/receive."""
        return ELEMENT_BYTES * self.E * self.round_ec * self.H

    @property
    def heap(self) -> int:
        return 4 * self.heap_cell

    @property
    def signals(self) -> int:
        ec_tiles = self.round_ec // self.bm
        return 8 * (self.E + self.E * ec_tiles * math.ceil(self.H / tile_n(self.H)))

    @property
    def staging(self) -> int:
        return ELEMENT_BYTES * self.E * self.round_ec * self.I

    @property
    def tps(self) -> int:
        return TPS_BYTES * self.E * self.round_ec

    @property
    def symmetric_request(self) -> int:
        """NVSHMEM's symmetric heap has to hold sHeap and signals. Its default is 1 GiB."""
        need = self.heap + self.signals + GIB // 4
        return max(GIB, math.ceil(need / (1 << 21)) * (1 << 21))


def resolve_capacity(capacity: str, s: int, e: int, k: int) -> int:
    if capacity == "default":
        return math.ceil(s / e) * k  # InitArgs default in jit.py
    if capacity == "nodrop":
        return s  # one GPU can send at most S tokens to one expert
    return int(capacity)


def filled_rows(counts, ec: int, gpus_per_node: int) -> list:
    """Rows written per buffer class on each GPU, from counts[source GPU][expert].

    Send cells are used only for traffic between nodes (dispatch.cuh, subscriber.cuh), so
    they stay empty on a single node.
    """
    world, num_experts = len(counts), len(counts[0])
    nlx = num_experts // world
    out = [dict(dispatch_send=0, dispatch_recv=0, staging=0, combine_send=0, combine_recv=0)
           for _ in range(world)]
    for src in range(world):
        for e in range(num_experts):
            rows = min(int(counts[src][e]), ec)
            dst = e // nlx
            out[dst]["dispatch_recv"] += rows
            out[dst]["staging"] += rows
            out[src]["combine_recv"] += rows
            if src // gpus_per_node != dst // gpus_per_node:
                out[src]["dispatch_send"] += rows
                out[dst]["combine_send"] += rows
    return out


def imbalance(topk_idx, num_experts: int) -> float:
    import torch
    c = torch.bincount(topk_idx.flatten(), minlength=num_experts).float()
    return (c.max() / c.mean()).item()


def calibrate_bias(base_logits, ramp, k: int, target: float) -> float:
    """Find the bias strength that gives max/mean tokens per expert = target."""
    import torch
    num_experts = base_logits.shape[1]
    if target >= num_experts / k:
        raise ValueError(f"max/mean {target} is not reachable: the ceiling is E/k = {num_experts / k:g}")
    lo, hi = 0.0, 64.0
    for _ in range(40):
        mid = (lo + hi) / 2
        idx = torch.topk(base_logits + mid * ramp, k, dim=1).indices
        if imbalance(idx, num_experts) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def build_router(num_experts: int, hidden: int, k: int, routing: str, seed: int):
    """Return router weights [E, H], the memory layout the gate kernel reads.

    Token feature 0 is fixed to 1, so column 0 of the weights acts as a per-expert logit bias.
    The other columns give each token unit-variance random logits (tokens are uniform(-1, 1),
    variance 1/3). The bias ramps across a shuffled expert order, so the hot experts do not
    all land on one GPU.
    """
    import torch
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(num_experts, hidden, generator=gen) / math.sqrt((hidden - 1) / 3)
    w[:, 0] = 0
    target = ROUTING[routing]
    if target is None:
        return w
    ramp = torch.linspace(1, 0, num_experts)[torch.randperm(num_experts, generator=gen)]
    probe = torch.rand(4096, hidden, generator=gen) * 2 - 1
    w[:, 0] = calibrate_bias(probe @ w.T, ramp, k, target) * ramp
    return w


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--tokens-per-rank", type=int, default=1024, help="S, tokens per GPU")
    p.add_argument("--k", type=int, help="top-k, default is the model's own")
    p.add_argument("--routing", choices=sorted(ROUTING), default="uniform")
    p.add_argument("--capacity", default="default", help="default, nodrop (EC=S), or an integer EC")
    p.add_argument("--exp", default="adhoc", help="label stored in the CSV")
    p.add_argument("--out", default="results/harness.csv")
    p.add_argument("--check", action="store_true",
                   help="also compare with the reference; keeps all experts on every GPU, so don't "
                        "use the memory numbers from a --check run")
    p.add_argument("--no-timing", action="store_true")
    p.add_argument("--trace", metavar="DIR", help="record one forward pass per GPU to DIR/rank<N>.npz for "
                   "moe_timeline.py; skips timing, because recording changes it")
    p.add_argument("--trace-events", type=int, default=2048, help="events kept per warp with --trace")
    p.add_argument("--dry-run", action="store_true", help="print sizes and exit, no GPU needed")
    p.add_argument("--repeats", type=int, default=1,
                   help="repeat the measurement N times in this process, each with its own seed (new tokens and "
                        "routing, same weights). Above 1, rows get rep and seed columns and --trace writes "
                        "DIR/repNN/")
    p.add_argument("--timing-iters", type=int, default=128,
                   help="forward passes per CUDA graph when timing (4 graph replays are averaged)")
    return p.parse_args()


def time_forward(flashmoe, handle, fwd_args, stream_ptr, torch_device, iters: int = 128) -> float:
    """CUDA-graph timing, as in run_fused_moe_forward in quickstart.py: iters passes per graph, 4 replays."""
    import torch
    launches = 4
    capture = torch.cuda.ExternalStream(stream_ptr, device=torch_device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture):
        for _ in range(iters):
            flashmoe.forward(handle, fwd_args)
    with torch.cuda.stream(capture):
        graph.replay()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(capture):
        start.record()
        for _ in range(launches):
            graph.replay()
        end.record()
    end.synchronize()
    return start.elapsed_time(end) / (iters * launches)


def record_trace(args, flashmoe, handle, fwd_args, stream_ptr, dev, torch_device, sizes, rank, world,
                 out_dir: str = None) -> None:
    """Warm up unrecorded, then record one forward pass on this GPU."""
    import numpy as np
    profiler = flashmoe.prof.Profiler(handle, torch_device, args.trace_events)
    for _ in range(3):
        flashmoe.forward(handle, fwd_args)
    dev.sync()
    profiler.arm()
    flashmoe.cb.sync_all(stream_ptr)
    dev.sync()
    flashmoe.forward(handle, fwd_args)
    dev.sync()
    trace = profiler.read()
    meta = dict(model=args.model, rank=rank, world=world, routing=args.routing, capacity=args.capacity,
                S=sizes.S, H=sizes.H, I=sizes.I, E=sizes.E, k=sizes.k, EC=sizes.EC, roundEC=sizes.round_ec,
                bM=profiler.bM, bN0=profiler.bN0, bN1=profiler.bN1, blocks=profiler.blocks,
                heap_bytes=sizes.heap, staging_bytes=sizes.staging)
    out_dir = out_dir or args.trace
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"rank{rank}.npz")
    np.savez_compressed(path, events=trace["events"], tags=trace["tags"], lost=trace["lost"], meta=json.dumps(meta))
    print(f"rank {rank}: {len(trace['events'])} events, {trace['lost']} lost -> {path}")


def write_rows(path: str, rows: list) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists() or out.stat().st_size == 0
    with out.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            writer.writeheader()
        writer.writerows(rows)


def run(args, cfg: dict, sizes: Sizes) -> None:
    import cuda.core as cuda
    import torch
    import torch.distributed as dist
    import flashmoe

    local_rank = int(os.environ["LOCAL_RANK"])
    gpus_per_node = int(os.environ["LOCAL_WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    torch_device = torch.device("cuda", local_rank)
    dist.init_process_group(backend="cpu:gloo,cuda:nccl", rank=int(os.environ["RANK"]),
                            world_size=int(os.environ["WORLD_SIZE"]), device_id=torch_device)

    dev = cuda.Device(local_rank)
    dev.set_current()
    stream = dev.create_stream()
    stream_ptr = int(stream.handle)

    def free_bytes() -> int:
        dev.sync()
        return torch.cuda.mem_get_info()[0]

    # Set before NVSHMEM starts. Every rank computes the same value.
    os.environ.setdefault("NVSHMEM_SYMMETRIC_SIZE", str(sizes.symmetric_request))
    free_start = free_bytes()
    flashmoe.cb.initialize()
    free_nvshmem = free_bytes()

    init_args = flashmoe.InitArgs(data_type=flashmoe.DataType.BF16, mlp_type=flashmoe.MLPType.GATED,
                                  act_type=flashmoe.ActivationType.SILU,
                                  tokens_per_rank=sizes.S, token_dim=sizes.H, ffn_size=sizes.I,
                                  num_experts=sizes.E, top_k=sizes.k, gpu_arch=int(dev.arch) * 10,
                                  stream_ptr=stream_ptr, device_id=local_rank,
                                  expert_peer_capacity=sizes.EC)
    flash_handle = flashmoe.initialize(init_args)
    router_handle = flashmoe.router.initialize(init_args)
    free_init = free_bytes()

    rank = flashmoe.cb.get_rank()
    world = flashmoe.cb.get_world_size()
    assert sizes.E % world == 0, f"E={sizes.E} does not divide across {world} GPUs"
    nlx = sizes.E // world

    # one seed per repeat; with --repeats 1 this is the single seed every run used before
    shared = [[random.randint(1, 2**31 - 1) for _ in range(args.repeats)] if rank == 0 else None]
    dist.broadcast_object_list(shared, src=0, device=torch.device("cpu"))
    seeds = shared[0]
    seed = seeds[0]

    dtype = torch.bfloat16
    torch.manual_seed(seed + rank)
    tokens = torch.empty(sizes.S, sizes.H, device=torch_device, dtype=dtype).uniform_(-1, 1)
    tokens[:, 0] = 1  # see build_router
    router_weights = build_router(sizes.E, sizes.H, sizes.k, args.routing, seed)
    router_weights = router_weights.to(device=torch_device, dtype=dtype).contiguous()
    expert_counts = torch.zeros(sizes.E, device=torch_device, dtype=torch.int32)
    moe_out = torch.empty(sizes.S, sizes.H, device=torch_device, dtype=dtype)

    def experts(n: int):
        def rand(*shape):
            return torch.empty(*shape, device=torch_device, dtype=dtype).uniform_(-1, 1)
        return dict(up=rand(n, sizes.I, sizes.H), up_v=rand(n, sizes.I, sizes.H),
                    bias_up=rand(n, sizes.I), bias_up_v=rand(n, sizes.I),
                    down=rand(n, sizes.H, sizes.I), bias_down=rand(n, sizes.H))

    if args.check:  # the reference needs every expert, identical on all GPUs
        torch.manual_seed(seed)
        full = experts(sizes.E)
        local = {name: t[rank * nlx:(rank + 1) * nlx].contiguous() for name, t in full.items()}
    else:
        full = None
        local = experts(nlx)

    fwd_args = flashmoe.ForwardArgs(
        mt=flashmoe.MLPType.GATED, tokens=tokens.data_ptr(), expert_counts=expert_counts.data_ptr(),
        local_expert_up=local["up"].data_ptr(), local_expert_up_v=local["up_v"].data_ptr(),
        local_bias_up=local["bias_up"].data_ptr(), local_bias_up_v=local["bias_up_v"].data_ptr(),
        local_expert_down=local["down"].data_ptr(), local_bias_down=local["bias_down"].data_ptr(),
        moe_out=moe_out.data_ptr(), stream_ptr=stream_ptr)
    router_args = flashmoe.router.RouterForwardArgs(tokens=tokens.data_ptr(),
                                                    weights=router_weights.data_ptr(),
                                                    expert_counts=expert_counts.data_ptr(),
                                                    stream_ptr=stream_ptr)

    for rep, seed in enumerate(seeds):
        if rep > 0:  # new tokens and routing; the weights stay, their values don't change memory or timing
            torch.manual_seed(seed + rank)
            tokens.uniform_(-1, 1)
            tokens[:, 0] = 1
            router_weights.copy_(build_router(sizes.E, sizes.H, sizes.k, args.routing, seed).to(device=torch_device, dtype=dtype))
            expert_counts.zero_()
        flashmoe.cb.sync_all(stream_ptr)
        dev.sync()
        flashmoe.router.forward(router_handle, flash_handle, router_args)
        flashmoe.forward(flash_handle, fwd_args)
        stream.sync()

        error_pct = ""
        if args.check:
            ref_handle = flashmoe.reference.initialize(init_args)
            ref = [torch.empty(sizes.S, n, device=torch_device, dtype=dtype) for n in (sizes.H, sizes.I, sizes.H)]
            ref_out = torch.zeros(sizes.S, sizes.H, device=torch_device, dtype=dtype)
            flashmoe.reference.forward(
                ref_handle, flash_handle.mod.get_tIdx(flash_handle.context), fwd_args,
                flashmoe.reference.RefForwardArgs(
                    expert_up=full["up"].data_ptr(), expert_down=full["down"].data_ptr(),
                    bias_up=full["bias_up"].data_ptr(), bias_down=full["bias_down"].data_ptr(),
                    ref_input=ref[0].data_ptr(), ref_interim0=ref[1].data_ptr(),
                    ref_interim1=ref[2].data_ptr(), ref_out=ref_out.data_ptr(),
                    expert_up_v=full["up_v"].data_ptr(), bias_up_v=full["bias_up_v"].data_ptr()))
            stream.sync()
            matches = torch.isclose(moe_out, ref_out, rtol=8e-2, atol=8e-3).sum().item()
            error_pct = round(100 * (1 - matches / moe_out.numel()), 4)

        # counts holds every token routed to an expert, including any that overflow EC
        gathered = [torch.zeros(sizes.E, dtype=torch.int32) for _ in range(world)]
        dist.all_gather(gathered, expert_counts.cpu())
        counts = [c.tolist() for c in gathered]
        filled = filled_rows(counts, sizes.EC, gpus_per_node)[rank]

        totals = [sum(c[e] for c in counts) for e in range(sizes.E)]
        routed = sum(totals)
        dropped = sum(max(0, c - sizes.EC) for row in counts for c in row)

        if args.trace:
            out_dir = os.path.join(args.trace, f"rep{rep:02d}") if args.repeats > 1 else args.trace
            record_trace(args, flashmoe, flash_handle, fwd_args, stream_ptr, dev, torch_device, sizes, rank, world, out_dir)
        time_ms = "" if args.no_timing or args.trace else round(
            time_forward(flashmoe, flash_handle, fwd_args, stream_ptr, torch_device, args.timing_iters), 5)

        row_bytes = {"dispatch_send": sizes.H, "dispatch_recv": sizes.H, "staging": sizes.I,
                     "combine_send": sizes.H, "combine_recv": sizes.H}
        filled_bytes = {name: ELEMENT_BYTES * rows * row_bytes[name] for name, rows in filled.items()}
        init_delta = free_nvshmem - free_init
        row = dict(
            exp=args.exp, model=args.model, nodes=world // gpus_per_node, gpus=world, rank=rank,
            S=sizes.S, H=sizes.H, I=sizes.I, E=sizes.E, k=sizes.k, routing=args.routing,
            capacity=args.capacity, EC=sizes.EC, roundEC=sizes.round_ec,
            target_imbalance=ROUTING[args.routing] or "", imbalance=round(max(totals) / (routed / sizes.E), 3),
            tokens_routed=routed, tokens_dropped=dropped, dropped_pct=round(100 * dropped / routed, 3),
            nvshmem_reserved_bytes=free_start - free_nvshmem, init_delta_bytes=init_delta,
            alloc_heap_cell_bytes=sizes.heap_cell, alloc_heap_bytes=sizes.heap, alloc_signals_bytes=sizes.signals,
            alloc_staging_bytes=sizes.staging, alloc_tps_bytes=sizes.tps,
            # scheduler metadata, router state and loaded kernels; only staging and tps are subtracted
            # because sHeap and signals sit inside the NVSHMEM reservation
            alloc_other_bytes=init_delta - sizes.staging - sizes.tps,
            **{f"filled_{name}_bytes": v for name, v in filled_bytes.items()},
            filled_total_bytes=sum(filled_bytes.values()),
            allocated_total_bytes=sizes.heap + sizes.staging,
            time_ms=time_ms, error_pct=error_pct, expert_totals=json.dumps(totals),
        )
        if args.repeats > 1:  # only then, so single-run CSVs keep their columns
            row.update(rep=rep, seed=seed)
        rows = [None] * world
        dist.all_gather_object(rows, row)
        if rank == 0:
            write_rows(args.out, rows)
            print(f"{f'rep {rep} ' if args.repeats > 1 else ''}{args.model} S={sizes.S} k={sizes.k} EC={sizes.EC} gpus={world} routing={args.routing} "
                  f"imbalance={row['imbalance']} dropped={row['dropped_pct']}% time_ms={time_ms} -> {args.out}")
        if args.check:
            print(f"rank {rank}: error {error_pct}%")

    flashmoe.finalize(flash_handle, stream_ptr)
    flashmoe.router.finalize(router_handle, stream_ptr)
    stream.close()
    dist.destroy_process_group()


def main() -> None:
    args = parse_args()
    cfg = MODELS[args.model]
    k = args.k or cfg["k"]
    sizes = Sizes(S=args.tokens_per_rank, H=cfg["H"], I=cfg["I"], E=cfg["E"], k=k,
                  EC=resolve_capacity(args.capacity, args.tokens_per_rank, cfg["E"], k))
    if args.dry_run:
        print(f"{args.model}: S={sizes.S} k={k} EC={sizes.EC} roundEC={sizes.round_ec} "
              f"heap={sizes.heap / 2**20:.0f} MiB staging={sizes.staging / 2**20:.0f} MiB "
              f"symmetric={sizes.symmetric_request / 2**20:.0f} MiB")
        return
    if args.trace:
        os.environ["FLASHMOE_PROFILE"] = "1"  # read when flashmoe.initialize builds the kernel
    run(args, cfg, sizes)


if __name__ == "__main__":
    main()
