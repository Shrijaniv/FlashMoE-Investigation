#!/usr/bin/env python3
"""What if FlashMoE allocated its buffers differently? Replays existing traces and timed runs. No GPU needed.

    python moe_allocator_sim.py mixtral-8x22b [--root DIR] [--charts OUT_DIR]

--root is the folder holding traces/ and results/ (default: this folder). Charts need matplotlib
(`module load python`) and go to ../experiments/<model>/charts unless --charts says otherwise.

MEMORY: four allocators, each keeping the previous one's change, per GPU, data buffers only
(inbox, staging, combine, send regions; the bookkeeping is under 1 MiB):
  current       FlashMoE today: fixed slots of roundEC rows per (source GPU, expert), plus two send regions
  no_send       drop the send regions, which only traffic between nodes uses
  right_sized   each slot holds the rows that actually arrived, rounded up to whole 128-row tiles
  pooled        inbox, staging and combine share one pool: it only has to hold what is live at once
"right_sized" and "pooled" are what a run *needed*, so they're lower bounds for a design that must
guarantee room. With trace repeats, the worst run of N shows how much headroom real routing needs.
"pooled" counts token rows; tile tails add about 2% (see moe_buffers.py).

DROPS: with the *same* memory as today's slots, how many tokens would another capacity rule drop?
  per_slot      today: each (source GPU, expert) slot holds EC rows (the harness's own count)
  per_expert    one expert's slots are pooled across source GPUs: gpus * EC rows per expert
  per_gpu       all slots on a GPU are pooled: experts_per_gpu * gpus * EC rows per GPU
and how much capacity zero drops would need, relative to today's no-drop setting (EC = S).
Expert loads come from expert_totals in the timed CSVs, which count tokens before the capacity cap.

Writes results/<model>_allocator_memory.csv and results/<model>_allocator_drops.csv.
"""
import sys as _sys, pathlib as _pathlib  # make bench/, postprocess/, plots/ and the patched flashmoe/ importable
_FM = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_FM)] + [str(_FM / _d) for _d in ("bench", "postprocess", "plots")]
import argparse
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import moe_timeline as T
from moe_buffers import slot_rows

MIB = 2**20
SCHEMES = ("current", "no_send", "right_sized", "pooled")


def tiles(rows: int, bM: int) -> int:
    return math.ceil(rows / bM) * bM


def memory_one(trace: dict) -> dict:
    """Bytes each allocator needs on this GPU for this forward pass."""
    m = trace["meta"]
    H, I, bM, B = m["H"], m["I"], m["bM"], T.ELEMENT_BYTES
    current = m["heap_bytes"] + m["staging_bytes"]  # heap = inbox + combine + two send regions
    no_send = current - m["heap_bytes"] // 2
    inbox, combine = slot_rows(trace)
    # staging holds GEMM0 output for the same row tiles the inbox received, I wide
    right = sum(tiles(r, bM) for r in inbox) * (H + I) * B + sum(tiles(r, bM) for r in combine) * H * B
    rows, _ = T.summarize(trace)
    pooled = max(r[1] + r[2] + r[3] for r in rows)
    return dict(current=current, no_send=no_send, right_sized=right, pooled=pooled)


def memory(root: Path, model: str) -> list:
    """One row per trace folder (or per repeat folder), averaged over GPUs, in MiB."""
    out = []
    for npz in sorted(glob.glob(str(root / f"traces/{model}_S*/**/rank0.npz"), recursive=True)):
        folder = Path(npz).parent
        per_gpu = []
        for path in sorted(folder.glob("rank*.npz")):
            trace = T.load(str(path))
            if T.summarize(trace)[1]["problems"]:
                continue
            per_gpu.append(memory_one(trace))
            m = trace["meta"]
        if not per_gpu:
            continue
        rel = folder.relative_to(root / "traces")
        config = rel.parts[0].replace(f"{model}_", "")
        row = dict(config=config, repeat=rel.parts[1] if len(rel.parts) > 1 else "", S=m["S"], k=m["k"],
                   routing=m["routing"], capacity=m["capacity"], EC=m["EC"], gpus=len(per_gpu))
        for s in SCHEMES:
            row[f"{s}_mib"] = round(float(np.mean([g[s] for g in per_gpu])) / MIB, 2)
            row[f"{s}_max_gpu_mib"] = round(max(g[s] for g in per_gpu) / MIB, 2)
        out.append(row)
    return out


def drops(root: Path, model: str) -> list:
    """One row per timed run (rank 0 carries the global expert totals)."""
    out = []
    for path in sorted(glob.glob(str(root / f"results/*_{model}*.csv"))):
        name = Path(path).name
        if not (name.startswith("E") or name.startswith("traces_")):
            continue
        for r in csv.DictReader(open(path)):
            if r.get("rank") != "0" or not r.get("expert_totals"):
                continue
            totals = json.loads(r["expert_totals"])
            gpus, ec, S, E = int(r["gpus"]), int(r["EC"]), int(r["S"]), int(r["E"])
            nlx = E // gpus
            routed = sum(totals)
            per_expert = sum(max(0, t - gpus * ec) for t in totals)
            per_gpu_load = [sum(totals[g * nlx:(g + 1) * nlx]) for g in range(gpus)]
            per_gpu = sum(max(0, l - nlx * gpus * ec) for l in per_gpu_load)
            nodrop_rows = E * gpus * S  # today's zero-drop setting, EC = S, in rows per layer
            out.append(dict(
                file=name, rep=r.get("rep", ""), S=S, k=r["k"], routing=r["routing"], capacity=r["capacity"],
                EC=ec, gpus=gpus, imbalance=r["imbalance"],
                per_slot_dropped_pct=round(100 * int(r["tokens_dropped"]) / routed, 3),
                per_expert_dropped_pct=round(100 * per_expert / routed, 3),
                per_gpu_dropped_pct=round(100 * per_gpu / routed, 3),
                # capacity for zero drops, as a share of today's EC = S allocation
                zero_drop_per_expert_pct=round(100 * E * max(totals) / nodrop_rows, 1),
                zero_drop_per_gpu_pct=round(100 * gpus * max(per_gpu_load) / nodrop_rows, 1)))
    return out


def write(path: Path, rows: list) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize_memory(rows: list) -> list:
    """Per configuration: single traces as they are; repeats as median and worst of N."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["config"]].append(r)
    out = []
    for config, rs in groups.items():
        line = dict(config=config, runs=len(rs))
        for s in SCHEMES:
            v = [r[f"{s}_mib"] for r in rs]
            line[s] = float(np.median(v))
            line[f"{s}_worst"] = max(r[f"{s}_max_gpu_mib"] for r in rs)  # worst GPU in the worst run
        out.append(line)
    return out


def summarize_drops(rows: list) -> list:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["routing"], r["capacity"], r["S"], r["k"])].append(r)
    out = []
    for (routing, capacity, S, k), rs in sorted(groups.items()):
        line = dict(routing=routing, capacity=capacity, S=S, k=k, runs=len(rs))
        for f in ("per_slot_dropped_pct", "per_expert_dropped_pct", "per_gpu_dropped_pct",
                  "zero_drop_per_expert_pct", "zero_drop_per_gpu_pct"):
            v = [float(r[f]) for r in rs]
            line[f] = float(np.median(v))
            line[f + "_max"] = max(v)
        out.append(line)
    return out


def charts(model: str, mem: list, drp: list, out: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("charts skipped: no matplotlib (module load python)")
        return
    import moe_plot_model as P
    out.mkdir(parents=True, exist_ok=True)
    if mem:
        rank = {"uniform": 0, "mild": 1, "heavy": 2, "default": 0, "nodrop": 1}

        def order(r):  # config = S<S>_<routing>_<capacity>_k<k>[_x<N>]
            p = r["config"].split("_")
            return rank.get(p[1], 9), rank.get(p[2], 9), p[3] != "kmodel", p[3], int(p[0][1:]), r["config"]
        mem = sorted(mem, key=order)
        fig, ax = plt.subplots(figsize=(11, 0.62 * len(mem) + 2.6), facecolor=P.SURFACE)
        P.style(ax, x_grid=True)
        y = np.arange(len(mem))
        colors = (P.LIGHT, "#c9c8c3", P.MID, P.BLUE)
        labels = ("Today", "Without send regions", "Right-sized slots", "One shared pool")
        for s, c, lab, h in zip(SCHEMES, colors, labels, (0.7, 0.7, 0.7, 0.7)):
            ax.barh(y, [r[s] for r in mem], color=c, height=h, label=lab)
        # NVSHMEM's symmetric heap is the same size on every GPU, so a pool must fit the busiest one
        ax.scatter([r["pooled_worst"] for r in mem], y, marker="|", s=260, color=P.INK, linewidths=2,
                   label="Pool for the busiest GPU", zorder=5)
        for yi, r in zip(y, mem):
            ax.text(r["current"] * 1.01, yi, f"{r['pooled_worst']:.0f} of {r['current']:.0f} MiB "
                    f"({100 * (1 - r['pooled_worst'] / r['current']):.0f}% less)", va="center", fontsize=9, color=P.INK_2)
        names = [r["config"] + (f"  (median of {r['runs']})" if r["runs"] > 1 else "") for r in mem]
        ax.set_yticks(y, names)
        ax.invert_yaxis()
        ax.set_xlim(0, max(r["current"] for r in mem) * 1.32)
        ax.set_xlabel("MiB per GPU for the data buffers, mean over GPUs. Each bar keeps the changes above it",
                      fontsize=10, color=P.INK_2)
        ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
        top = P.heading(fig, f"Memory each allocator would need, {model}",
                        "Replayed from traces; bars are the mean GPU, the tick and label the busiest GPU (worst run). "
                        "Lower bounds for a design.")
        fig.subplots_adjust(left=0.3, right=0.98, top=top - 0.45 / fig.get_figheight(), bottom=0.75 / fig.get_figheight())
        fig.savefig(out / f"allocator_memory_{model}.png", dpi=150, facecolor=P.SURFACE)
        plt.close(fig)
    # the E3 set: S=1024, the model's own k (the most common k among those runs), default capacity
    base = [d for d in drp if d["capacity"] == "default" and d["S"] == 1024]
    ks = [d["k"] for d in base for _ in range(d["runs"])]
    skew = [d for d in base if ks and d["k"] == max(set(ks), key=ks.count)]
    if skew:
        order = {"uniform": 0, "mild": 1, "heavy": 2}
        skew.sort(key=lambda d: order.get(d["routing"], 9))
        fig, ax = plt.subplots(figsize=(11, 4.8), facecolor=P.SURFACE)
        P.style(ax)
        x = np.arange(len(skew))
        for i, (f, c, lab) in enumerate((("per_slot_dropped_pct", P.BLUE, "Today: per (source, expert) slot"),
                                         ("per_expert_dropped_pct", P.ORANGE, "Pooled per expert"),
                                         ("per_gpu_dropped_pct", P.GREEN, "Pooled per GPU"))):
            v = [d[f] for d in skew]
            ax.bar(x + (i - 1) * 0.27, v, width=0.25, color=c, label=lab)
            for xi, vi in zip(x, v):
                ax.text(xi + (i - 1) * 0.27, vi, f"{vi:.1f}", ha="center", va="bottom", fontsize=9, color=P.INK)
        ax.set_xticks(x, [f"{d['routing']} ({d['runs']} runs)" for d in skew])
        ax.set_ylabel("Tokens dropped (%)", fontsize=10, color=P.INK_2)
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        top = P.heading(fig, f"Same memory, different capacity rule: dropped tokens, {model}",
                        "Default capacity, S=1024. Median over runs. Pooled rules computed from each run's expert loads.")
        fig.subplots_adjust(left=0.07, right=0.98, top=top, bottom=0.1)
        fig.savefig(out / f"allocator_drops_{model}.png", dpi=150, facecolor=P.SURFACE)
        plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--root", default=".", help="folder holding traces/ and results/")
    p.add_argument("--charts", help="chart folder (default ../experiments/<model>/charts)")
    a = p.parse_args()
    root = Path(a.root)
    mem, drp = memory(root, a.model), drops(root, a.model)
    if mem:
        write(Path(f"results/{a.model}_allocator_memory.csv"), mem)
        print(f"{'config':<36} {'runs':>4} {'today':>8} {'no send':>8} {'right':>8} {'pooled':>8} {'pooled worst':>12}  saving")
        ms = summarize_memory(mem)
        for r in ms:
            print(f"{r['config']:<36} {r['runs']:>4} {r['current']:>8.1f} {r['no_send']:>8.1f} {r['right_sized']:>8.1f} "
                  f"{r['pooled']:>8.1f} {r['pooled_worst']:>12.1f}  {100 * (1 - r['pooled'] / r['current']):.0f}%")
    if drp:
        write(Path(f"results/{a.model}_allocator_drops.csv"), drp)
        ds = summarize_drops(drp)
        print(f"\n{'routing':<8} {'capacity':<8} {'S':>5} {'k':>2} {'runs':>4} {'slot%':>7} {'expert%':>8} {'gpu%':>7} "
              f"{'0-drop expert':>13} {'0-drop gpu':>10}")
        for d in ds:
            print(f"{d['routing']:<8} {d['capacity']:<8} {d['S']:>5} {d['k']:>2} {d['runs']:>4} {d['per_slot_dropped_pct']:>7.2f} "
                  f"{d['per_expert_dropped_pct']:>8.2f} {d['per_gpu_dropped_pct']:>7.2f} "
                  f"{d['zero_drop_per_expert_pct']:>12.0f}% {d['zero_drop_per_gpu_pct']:>9.0f}%")
    if not mem and not drp:
        print("nothing found")
        return 1
    charts(a.model, summarize_memory(mem) if mem else [], summarize_drops(drp) if drp else [],
           Path(a.charts) if a.charts else Path(f"../experiments/{a.model}/charts"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
