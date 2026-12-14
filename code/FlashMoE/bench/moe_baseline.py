"""Non-fused baseline for one MoE layer: the same layer as moe_harness.py, without FlashMoE.

    torchrun --nproc_per_node=4 moe_baseline.py --model mixtral-8x7b --out results/baseline.csv
    torchrun --nproc_per_node=4 moe_baseline.py --model mixtral-8x7b --capacity nodrop --routing heavy

    # logic check without a GPU, on tiny shapes
    torchrun --nproc_per_node=4 moe_baseline.py --device cpu --shape 64 96 8 2 --tokens-per-rank 64 --check

Each stage is its own kernel or collective: NCCL all-to-all out, cuBLAS expert GEMMs, NCCL all-to-all
back, weighted sum. Tokens and router weights come from the same code as the harness, so routing follows
the same distribution, but each run has its own seed.

Two modes, picked by capacity:
  padded    EC < S. Fixed EC-row slots, like FlashMoE. No host sync, so it can be timed in a CUDA graph
  dropless  EC >= S. Sends exact row counts, which needs a host sync to size the all-to-all

time_graph_ms is the number to compare with the harness's time_ms: same CUDA-graph method. dropless can't
be captured, so compare its time_eager_ms and say so. Neither covers the router, because the harness times
flashmoe.forward alone. router_ms is reported separately.

With nlx experts per GPU, the expert stage is nlx plain cuBLAS GEMM pairs. At E=8 on 4 GPUs that's two
large GEMMs, so a grouped GEMM kernel has little to add. gemm_tflops shows how strong this stage is alone.
"""
import sys as _sys, pathlib as _pathlib  # make bench/, postprocess/, plots/ and the patched flashmoe/ importable
_FM = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_FM)] + [str(_FM / _d) for _d in ("bench", "postprocess", "plots")]
import argparse
import math
import os
import random
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F

from moe_harness import MODELS, ROUTING, build_router, resolve_capacity, write_rows

STAGES = ("dispatch", "experts", "return", "combine")


@dataclass
class Plan:
    """What the router hands to the forward pass, all sorted by expert."""
    tok: torch.Tensor      # source token of each assignment
    weight: torch.Tensor   # its router probability, 0 if dropped
    slot: torch.Tensor     # row in the padded send buffer; E * EC if dropped
    safe_slot: torch.Tensor  # same, with dropped rows pointed at row 0
    counts: torch.Tensor   # assignments per expert
    keep: torch.Tensor
    expert: torch.Tensor


def route(tokens, router_w, k: int, num_experts: int, ec: int) -> Plan:
    probs = torch.softmax((tokens @ router_w.T).float(), dim=1)
    top_p, top_e = torch.topk(probs, k, dim=1)
    flat_e = top_e.flatten()
    order = torch.argsort(flat_e, stable=True)
    expert = flat_e[order]
    tok = torch.arange(tokens.shape[0], device=tokens.device).repeat_interleave(k)[order]
    starts = torch.searchsorted(expert, torch.arange(num_experts, device=tokens.device))
    pos = torch.arange(expert.numel(), device=tokens.device) - starts[expert]
    keep = pos < ec  # per source GPU and expert, the same limit FlashMoE applies
    slot = torch.where(keep, expert * ec + pos, num_experts * ec)
    weight = (top_p.flatten()[order] * keep).to(tokens.dtype)
    counts = torch.bincount(expert, minlength=num_experts)
    return Plan(tok, weight, slot, torch.where(keep, slot, 0), counts, keep, expert)


def make_experts(n: int, hidden: int, inter: int, device, dtype) -> dict:
    def rand(*shape):
        return torch.empty(*shape, device=device, dtype=dtype).uniform_(-1, 1)
    # gate and up projections in one GEMM, as usual in non-fused stacks
    return dict(w1=rand(n, 2 * inter, hidden), b1=rand(n, 2 * inter), w2=rand(n, hidden, inter), b2=rand(n, hidden))


def mlp(x, w: dict, i: int):
    """(x Wv + bv) * silu(x W + b), then the down projection: FlashMoE's gated math."""
    gate, value = torch.addmm(w["b1"][i], x, w["w1"][i].T).chunk(2, dim=1)
    return torch.addmm(w["b2"][i], F.silu(gate) * value, w["w2"][i].T)


class Padded:
    """Fixed slots: every all-to-all has the same size, so nothing waits on the host."""

    def __init__(self, tokens, num_experts: int, ec: int, world: int):
        self.E, self.ec, self.world, self.nlx = num_experts, ec, world, num_experts // world
        hidden = tokens.shape[1]
        self.send = torch.zeros(num_experts * ec + 1, hidden, device=tokens.device, dtype=tokens.dtype)  # last row: drops
        self.recv = torch.empty(num_experts * ec, hidden, device=tokens.device, dtype=tokens.dtype)
        self.back = torch.empty_like(self.recv)

    def forward(self, plan: Plan, tokens, w: dict, mark) -> torch.Tensor:
        hidden = tokens.shape[1]
        self.send.index_copy_(0, plan.slot, tokens[plan.tok])
        dist.all_to_all_single(self.recv, self.send[:-1])
        x = self.recv.view(self.world, self.nlx, self.ec, hidden).transpose(0, 1).reshape(self.nlx, -1, hidden)
        mark("dispatch")
        y = torch.stack([mlp(x[i], w, i) for i in range(self.nlx)])
        mark("experts")
        y = y.view(self.nlx, self.world, self.ec, hidden).transpose(0, 1).reshape(-1, hidden)
        dist.all_to_all_single(self.back, y)
        mark("return")
        out = torch.zeros_like(tokens)
        out.index_add_(0, plan.tok, self.back[plan.safe_slot] * plan.weight[:, None])
        mark("combine")
        return out


class Dropless:
    """Exact row counts. The splits must reach the host before the all-to-all can start."""

    def __init__(self, tokens, num_experts: int, ec: int, world: int):
        self.E, self.world, self.nlx = num_experts, world, num_experts // world

    def forward(self, plan: Plan, tokens, w: dict, mark) -> torch.Tensor:
        device = tokens.device
        recv_counts = torch.empty_like(plan.counts)
        dist.all_to_all_single(recv_counts, plan.counts)
        by_source = recv_counts.view(self.world, self.nlx)
        sizes = torch.cat((plan.counts.view(self.world, self.nlx).sum(1), by_source.sum(1), by_source.sum(0))).tolist()
        send_split, recv_split = sizes[:self.world], sizes[self.world:2 * self.world]
        per_expert = sizes[2 * self.world:]

        recv = torch.empty(sum(recv_split), tokens.shape[1], device=device, dtype=tokens.dtype)
        dist.all_to_all_single(recv, tokens[plan.tok], output_split_sizes=recv_split, input_split_sizes=send_split)
        local = torch.arange(self.nlx, device=device).repeat(self.world)
        perm = torch.argsort(local.repeat_interleave(recv_counts), stable=True)  # group rows by local expert
        x = recv[perm]
        mark("dispatch")
        y = torch.cat([mlp(part, w, i) for i, part in enumerate(x.split(per_expert))])
        mark("experts")
        unsorted = torch.empty_like(y)
        unsorted[perm] = y
        back = torch.empty(plan.tok.numel(), tokens.shape[1], device=device, dtype=tokens.dtype)
        dist.all_to_all_single(back, unsorted, output_split_sizes=send_split, input_split_sizes=recv_split)
        mark("return")
        out = torch.zeros_like(tokens)
        out.index_add_(0, plan.tok, back * plan.weight[:, None])
        mark("combine")
        return out


def no_mark(_name: str) -> None:
    pass


def time_eager(run, iters: int = 50) -> float:
    for _ in range(5):
        run()
    dist.barrier()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        run()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iters


def time_graph(run, iters: int = 16, launches: int = 8) -> float:
    """CUDA-graph timing, as time_forward in moe_harness.py."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        for _ in range(iters):
            run()
    graph.replay()
    torch.cuda.synchronize()
    dist.barrier()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(launches):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / (iters * launches)


def time_stages(path, plan, tokens, w, iters: int = 20) -> dict:
    """Per-stage time. Events split the pass, so these add up to about one eager forward."""
    totals = dict.fromkeys(STAGES, 0.0)
    for _ in range(iters):
        dist.barrier()
        begin = torch.cuda.Event(enable_timing=True)
        begin.record()
        marks = []

        def mark(name):
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            marks.append((name, ev))

        path.forward(plan, tokens, w, mark)
        torch.cuda.synchronize()
        last = begin
        for name, ev in marks:
            totals[name] += last.elapsed_time(ev)
            last = ev
    return {name: t / iters for name, t in totals.items()}


def check(plan, tokens, full: dict, out, num_experts: int) -> float:
    """Relative error against every expert applied in place, with no exchange at all."""
    ref = torch.zeros_like(tokens)
    for e in range(num_experts):
        rows = (plan.expert == e) & plan.keep
        if rows.any():
            ref.index_add_(0, plan.tok[rows], mlp(tokens[plan.tok[rows]], full, e) * plan.weight[rows, None])
    return ((out.float() - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)).item()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="mixtral-8x7b", choices=sorted(MODELS))
    p.add_argument("--shape", nargs=4, type=int, metavar=("H", "I", "E", "K"), help="override the model's shape, for tests")
    p.add_argument("--tokens-per-rank", type=int, default=1024)
    p.add_argument("--k", type=int)
    p.add_argument("--routing", choices=sorted(ROUTING), default="uniform")
    p.add_argument("--capacity", default="default", help="default, nodrop (EC=S), or an integer EC")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--check", action="store_true", help="also compare with a dense reference; needs every expert on every GPU")
    p.add_argument("--no-graph", action="store_true", help="skip CUDA-graph timing")
    p.add_argument("--out", default="results/baseline_mixtral-8x7b.csv")
    p.add_argument("--repeats", type=int, default=1,
                   help="repeat the measurement N times in this process, each with its own seed (new tokens and "
                        "routing, same weights). Above 1, rows get rep and seed columns")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = MODELS[args.model]
    H, I, E, k = args.shape if args.shape else (cfg["H"], cfg["I"], cfg["E"], cfg["k"])
    k = args.k or k
    S = args.tokens_per_rank
    ec = resolve_capacity(args.capacity, S, E, k)
    gpu = args.device == "cuda"
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"])) if gpu else torch.device("cpu")
    if gpu:
        torch.cuda.set_device(device)
    # object collectives travel over CPU tensors, so GPU runs need gloo alongside NCCL, as in moe_harness.py
    dist.init_process_group("cpu:gloo,cuda:nccl" if gpu else "gloo", rank=rank, world_size=world, **({"device_id": device} if gpu else {}))
    assert E % world == 0, f"E={E} does not divide across {world} GPUs"
    nlx = E // world
    dtype = torch.bfloat16 if gpu else torch.float32

    # one seed per repeat; with --repeats 1 this is the single seed every run used before
    shared = [[random.randint(1, 2**31 - 1) for _ in range(args.repeats)] if rank == 0 else None]
    dist.broadcast_object_list(shared, src=0, device=torch.device("cpu"))
    seeds = shared[0]
    seed = seeds[0]

    torch.manual_seed(seed + rank)
    tokens = torch.empty(S, H, device=device, dtype=dtype).uniform_(-1, 1)
    tokens[:, 0] = 1  # see build_router
    router_w = build_router(E, H, k, args.routing, seed).to(device=device, dtype=dtype)
    if args.check:
        torch.manual_seed(seed)
        full = make_experts(E, H, I, device, dtype)
        w = {name: t[rank * nlx:(rank + 1) * nlx].contiguous() for name, t in full.items()}
    else:
        full, w = None, make_experts(nlx, H, I, device, dtype)

    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        held = torch.cuda.memory_allocated()
        free_before = torch.cuda.mem_get_info()[0]

    fixed = {}  # router and GEMM-alone times don't depend on the seed, so they're measured once
    for rep, seed in enumerate(seeds):
        if rep > 0:  # new tokens and routing; the weights stay, their values don't change timing
            torch.manual_seed(seed + rank)
            tokens.uniform_(-1, 1)
            tokens[:, 0] = 1
            router_w = build_router(E, H, k, args.routing, seed).to(device=device, dtype=dtype)
        plan = route(tokens, router_w, k, E, ec)
        mode = "dropless" if ec >= S else "padded"
        path = (Dropless if mode == "dropless" else Padded)(tokens, E, ec, world)
        out = path.forward(plan, tokens, w, no_mark)

        dropped = (~plan.keep).sum().to(torch.int64)
        routed = torch.tensor(plan.keep.numel(), device=device, dtype=torch.int64)
        totals = torch.stack((dropped, routed))
        dist.all_reduce(totals)
        dropped_n, routed_n = totals.tolist()

        error = ""
        if args.check:
            error = round(check(plan, tokens, full, out, E), 6)
            print(f"rank {rank}: {mode}, relative error {error}, dropped {dropped_n} of {routed_n}")

        row = dict(model=args.model, rank=rank, gpus=world, S=S, H=H, I=I, E=E, k=k, routing=args.routing, capacity=args.capacity,
                   EC=ec, mode=mode, tokens_routed=routed_n, tokens_dropped=dropped_n,
                   dropped_pct=round(100 * dropped_n / routed_n, 3), rel_error=error)
        if args.repeats > 1:  # only then, so single-run CSVs keep their columns
            row.update(rep=rep, seed=seed)
        if gpu and not args.check:
            torch.cuda.synchronize()
            row["peak_extra_bytes"] = torch.cuda.max_memory_allocated() - held  # workspace beyond weights and tokens
            row["reserved_peak_bytes"] = torch.cuda.max_memory_reserved()
            row["device_used_extra_bytes"] = free_before - torch.cuda.mem_get_info()[0]  # adds NCCL and the allocator's slack

            def run():
                path.forward(plan, tokens, w, no_mark)

            row["time_eager_ms"] = round(time_eager(run), 5)
            stages = time_stages(path, plan, tokens, w)
            row.update({f"{name}_ms": round(t, 5) for name, t in stages.items()})
            if not fixed:
                fixed["router_ms"] = round(time_eager(lambda: route(tokens, router_w, k, E, ec)), 5)
                x = torch.empty(S * k // nlx, H, device=device, dtype=dtype).uniform_(-1, 1)
                gemm_ms = time_eager(lambda: [mlp(x, w, i) for i in range(nlx)])
                flops = nlx * x.shape[0] * H * I * 2 * 3  # gate, up and down
                fixed["gemm_alone_ms"] = round(gemm_ms, 5)
                fixed["gemm_tflops"] = round(flops / (gemm_ms / 1e3) / 1e12, 1)
            row.update(fixed)
            row["time_graph_ms"] = ""
            if mode == "padded" and not args.no_graph:
                row["time_graph_ms"] = round(time_graph(run), 5)

        rows = [None] * world
        dist.all_gather_object(rows, row)
        if rank == 0 and gpu and not args.check:
            write_rows(args.out, rows)
            print(f"{args.model} S={S} k={k} EC={ec} {args.routing} {mode}: dropped {row['dropped_pct']}% "
                  f"{f'rep {rep} ' if args.repeats > 1 else ''}graph {row['time_graph_ms']} ms, eager {row['time_eager_ms']} ms, gemm {row['gemm_tflops']} TFLOP/s -> {args.out}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
