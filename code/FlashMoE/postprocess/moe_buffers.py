#!/usr/bin/env python3
"""Every FlashMoE allocation per GPU, plus capacity padding, from existing traces. No GPU needed.

    python moe_buffers.py mixtral-8x7b

Writes results/<model>_buffers.csv and results/<model>_padding.csv, one set of rows per GPU, and
prints a per-class table for each trace.

Allocated sizes mirror initialize() in bootstrap.cuh. Their sum, without the router's ecGuards,
equals getWorkspaceBytes() in the same header.

How each buffer's live bytes are found:
  traced    inbox, staging, combine: moe_timeline.py's definition
  tasks     task queue: a task is live from being written until its processor starts it
  resident  everything else counts as live for the whole step. These are lookup tables and
            counters that the kernel keeps using, so they have no fill level to track
  untracked send regions: no events, so left blank

Capacity padding is not an allocation. It is the part of inbox, staging and combine that holds no
token, so it must never be added to them. Each slot (one source GPU and one expert) has roundEC rows:
  token      rows holding a routed token
  tile tail  rows up to the next multiple of bM. GEMMs run on whole tiles (M is rounded up in
             subscriber.cuh, and getC has no row mask), so staging and combine tails really are
             written. Dispatch copies only routed tokens, so inbox tails are read but never written
  untouched  rows no step reads or writes
"""
import sys as _sys, pathlib as _pathlib  # make bench/, postprocess/, plots/ and the patched flashmoe/ importable
_FM = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_FM)] + [str(_FM / _d) for _d in ("bench", "postprocess", "plots")]
import csv
import glob
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import moe_timeline as T

TASK_BYTES = 64
WARP = 32
# threads per block by (bM, bN0, bN1). A compile-time value the traces don't store, read from
# tile::suggest_thread_count at sm_80 with bf16 for Mixtral-8x7B.
THREADS = {(128, 128, 128): 128}
HEAP_REGIONS = ("dispatch_send", "dispatch_recv", "combine_send", "combine_recv")


def cdiv(a: int, b: int) -> int:
    return -(-a // b)


def allocations(m: dict) -> list:
    """Return [(class, buffer, bytes)] for one GPU, in bootstrap.cuh's order."""
    key = (m["bM"], m["bN0"], m["bN1"])
    if key not in THREADS:
        raise SystemExit(f"thread count unknown for tiles {key}: read it from tile::suggest_thread_count")
    if m["E"] > 8:
        raise SystemExit("E > 8 can take the multi-block router path, whose ssp and rtp state isn't sized here")
    E, world, H, I = m["E"], m["world"], m["H"], m["I"]
    round_ec, bM = m["roundEC"], m["bM"]
    tiles_m, tiles_n0, tiles_n1 = round_ec // bM, I // m["bN0"], H // m["bN1"]
    subscribers = THREADS[key] - WARP
    processors = m["blocks"] - 1

    dispatch_tasks = cdiv(E, subscribers // WARP) * (cdiv(tiles_m * tiles_n0, WARP) + cdiv(tiles_n0, WARP))
    combine_tasks = cdiv(tiles_m * E, subscribers) * tiles_n1 + cdiv(tiles_m * E * tiles_n1, subscribers)
    primary_queue = (dispatch_tasks + combine_tasks) * subscribers
    secondary_queue = E * tiles_m * tiles_n1

    flag_bits = E * tiles_m * tiles_n1
    width = 32 * subscribers
    consumer_words = flag_bits // width * subscribers + min(flag_bits % width, subscribers)
    region = T.ELEMENT_BYTES * E * round_ec * H

    return [
        ("Dispatch inbox", "dispatch_recv", region),
        ("Combine out", "combine_recv", region),
        ("Send regions", "dispatch_send", region),
        ("Send regions", "combine_send", region),
        ("Expert workspace", "GEMM0Staging", T.ELEMENT_BYTES * E * round_ec * I),
        ("Symmetric/tensor bookkeeping", "signals", 8 * (E + E * tiles_m * tiles_n1)),
        ("Symmetric/tensor bookkeeping", "tokenIndices (TPS)", 8 * E * round_ec),
        ("Symmetric/tensor bookkeeping", "pel", 32 * E),
        ("Symmetric/tensor bookkeeping", "pli", 24 * world),
        ("Symmetric/tensor bookkeeping", "eli", 8 * E),
        ("Symmetric/tensor bookkeeping", "lxi", 4 * (E // world)),
        ("Symmetric/tensor bookkeeping", "ecGuards (router)", 4 * E),
        ("Scheduler metadata", "tQ + pTq (task queues)", TASK_BYTES * (primary_queue + secondary_queue)),
        ("Scheduler metadata", "consumerCombineBitMap", 4 * consumer_words),
        ("Scheduler metadata", "producerCombineBitMap", E * tiles_m * tiles_n1),
        ("Scheduler metadata", "tqs", 8 * processors),
        ("Scheduler metadata", "dispatchSync", 4 * E),
        ("Scheduler metadata", "gTqHeads", 4 * E * tiles_m),
        ("Scheduler metadata", "tileSync", 4 * E * tiles_m),
        ("Scheduler metadata", "statusQueue", 4 * processors),
        ("Scheduler metadata", "stateNumbers", m["blocks"]),
    ]


def task_changes(events, tags, m: dict) -> tuple:
    """Return ([(time_ns, kind, delta_tasks)], [problems]) for the task queues. kind is an event number.

    GEMM0 tasks are written when a slot's signal is seen, GEMM1 tasks when a row tile's last GEMM0
    ends, combine tasks when their tile arrives. All of it is timed on this GPU.
    """
    tiles_n0, tiles_n1, bM = m["I"] // m["bN0"], m["H"] // m["bN1"], m["bM"]
    out, row_tile_end = [], defaultdict(int)
    for ev, tag in zip(events.tolist(), tags.tolist()):
        no, start, end = ev[1], ev[6], ev[7]
        if no == T.INBOX_ARRIVE:
            out.append((start, T.GEMM0, cdiv(tag[2], bM) * tiles_n0))
        elif no == T.COMBINE_ARRIVE:
            out.append((start, T.COMBINE, 1))
        elif no == T.COMBINE_ARRIVE_ROW:
            out.append((start, T.COMBINE, tiles_n1))
        elif no in (T.GEMM0, T.GEMM1, T.COMBINE):
            out.append((start, no, -1))
            if no == T.GEMM0:
                key = tag[0], tag[1] // tiles_n0
                row_tile_end[key] = max(row_tile_end[key], end)
    out.extend((t, T.GEMM1, tiles_n1) for t in row_tile_end.values())
    out.sort(key=lambda c: (c[0], -c[2]))
    problems = []
    if sum(d for _, _, d in out) != 0:
        problems.append(f"tasks written and started differ by {sum(d for _, _, d in out)}")
    if min(np.cumsum([d for _, _, d in out]), default=0) < 0:
        problems.append("a task started before it was written")
    return out, problems


def sweep(changes: list, t0: int, t1: int) -> tuple:
    """Return (peak, time average) of a running total, from [(time, delta)]."""
    live = peak = area = 0
    last = t0
    for t, d in sorted(changes, key=lambda c: c[0]):
        area += live * (t - last)
        last = t
        live += d
        peak = max(peak, live)
    return peak, area / (t1 - t0)


def slot_rows(trace: dict) -> tuple:
    """Rows per slot from the kernel's events: inbox slots on this GPU, then this GPU's own combine slots."""
    e, g = trace["events"], trace["tags"].astype(np.int64)
    inbox = g[e["event_no"] == T.INBOX_ARRIVE][:, 2].tolist()
    combine = defaultdict(int)
    for tag in g[e["event_no"] == T.COMBINE_ARRIVE]:
        if tag[3] & 0xFFFF == 0:  # count each row tile once, at its first column
            combine[int(tag[0])] += int(tag[2])
    for tag in g[e["event_no"] == T.COMBINE_ARRIVE_ROW]:
        combine[int(tag[0])] += int(tag[2])
    return inbox, list(combine.values())


def padding(rows: list, m: dict, width: int) -> dict:
    """Split one buffer into token, tile tail and untouched bytes."""
    row_bytes = width * T.ELEMENT_BYTES
    token = sum(rows)
    tail = sum(cdiv(r, m["bM"]) * m["bM"] - r for r in rows)
    total = m["E"] * m["roundEC"]
    return {"allocated_bytes": total * row_bytes, "token_bytes": token * row_bytes, "tile_tail_bytes": tail * row_bytes,
            "untouched_bytes": (total - token - tail) * row_bytes,
            "rounding_bytes": m["E"] * (m["roundEC"] - m["EC"]) * row_bytes}


def whole_tile_peaks(trace: dict, t0: int, t1: int) -> dict:
    """Peak of staging and combine if tile tails count, since the kernel writes them.

    moe_timeline.py counts token rows. Setting every tile to bM rows gives the rows really written.
    Its inbox totals no longer balance after this, so inbox is not read from the result.
    """
    tags = trace["tags"].copy()
    whole = np.isin(trace["events"]["event_no"], (T.GEMM0, T.GEMM1, T.COMBINE, T.COMBINE_ARRIVE))
    tags[whole, 2] = trace["meta"]["bM"]
    delta, _ = T.changes(trace["events"], tags, trace["meta"])
    return {c: sweep([(t, d) for t, cls, d in delta if cls == c], t0, t1)[0] for c in ("staging", "combine")}


def analyze(trace: dict, folder: str) -> tuple:
    """Return (buffer rows, padding rows, problems) for one GPU."""
    m, e = trace["meta"], trace["events"]
    blocks = e[e["event_no"] == T.BLOCK]
    t0, t1 = int(blocks["start_ns"].min()), int(blocks["end_ns"].max())
    delta, problems = T.changes(e, trace["tags"], m)
    tasks, task_problems = task_changes(e, trace["tags"], m)
    problems = problems + task_problems
    if trace["lost"]:
        problems.append(f"{trace['lost']} events lost")

    per_class = {c: sweep([(t, d) for t, cls, d in delta if cls == c], t0, t1) for c in T.CLASSES}
    task_bytes = [(t, d * TASK_BYTES) for t, _, d in tasks]
    traced = {"dispatch_recv": per_class["inbox"], "combine_recv": per_class["combine"],
              "GEMM0Staging": per_class["staging"], "tQ + pTq (task queues)": sweep(task_bytes, t0, t1)}

    rows, resident = [], 0
    for cls, name, size in allocations(m):
        if name in traced:
            peak, avg = traced[name]
            how = "tasks" if name.startswith("tQ") else "traced"
        elif name in HEAP_REGIONS:
            peak, avg, how = "", "", "untracked"
        else:
            peak, avg, how = size, size, "resident"
            resident += size
        rows.append(dict(folder=folder, rank=m["rank"], buffer_class=cls, buffer=name, allocated_bytes=size,
                         peak_live_bytes=peak, avg_live_bytes=avg if avg == "" else round(avg), how=how))

    # every tracked buffer on one clock, so the peak reflects what is live at the same moment
    peak, avg = sweep([(t, d) for t, _, d in delta] + task_bytes, t0, t1)
    rows.append(dict(folder=folder, rank=m["rank"], buffer_class="All tracked together", buffer="",
                     allocated_bytes=sum(s for _, n, s in allocations(m) if n not in ("dispatch_send", "combine_send")),
                     peak_live_bytes=peak + resident, avg_live_bytes=round(avg + resident), how="sum"))

    inbox, combine = slot_rows(trace)
    whole = whole_tile_peaks(trace, t0, t1)
    pads = []
    for name, slots, width, peak in (("Dispatch inbox", inbox, m["H"], ""),
                                     ("Expert workspace", inbox, m["I"], whole["staging"]),
                                     ("Combine out", combine, m["H"], whole["combine"])):
        pads.append(dict(folder=folder, rank=m["rank"], buffer=name, **padding(slots, m, width), peak_whole_tiles_bytes=peak))
    return rows, pads, problems


def write(path: Path, rows: list) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_summary(folder: str, buffers: list, pads: list) -> None:
    def mib(n):
        return f"{n / 2**20:9.3f}"

    print(f"\n{folder}: MiB per GPU, mean over GPUs")
    print(f"{'class':30} {'allocated':>9} {'peak':>9} {'average':>9}")
    classes = dict.fromkeys(r["buffer_class"] for r in buffers if r["folder"] == folder)
    gpus = len({r["rank"] for r in buffers if r["folder"] == folder})
    for cls in classes:
        rows = [r for r in buffers if r["folder"] == folder and r["buffer_class"] == cls]
        alloc = sum(r["allocated_bytes"] for r in rows) / gpus
        if rows[0]["how"] == "untracked":
            print(f"{cls:30} {mib(alloc)} {'untracked':>9} {'untracked':>9}")
            continue
        # classes hold several buffers, and peaks of resident items add exactly; tasks are the only varying item
        peak = sum(r["peak_live_bytes"] for r in rows) / gpus
        avg = sum(r["avg_live_bytes"] for r in rows) / gpus
        print(f"{cls:30} {mib(alloc)} {mib(peak)} {mib(avg)}")
    print(f"\n{'capacity padding':30} {'token':>9} {'tile tail':>9} {'untouched':>9} {'whole-tile peak':>16}")
    for name in ("Dispatch inbox", "Expert workspace", "Combine out"):
        rows = [r for r in pads if r["folder"] == folder and r["buffer"] == name]
        mean = {k: sum(r[k] for r in rows) / len(rows) for k in ("token_bytes", "tile_tail_bytes", "untouched_bytes")}
        peak = "" if rows[0]["peak_whole_tiles_bytes"] == "" else mib(sum(r["peak_whole_tiles_bytes"] for r in rows) / len(rows))
        print(f"{name:30} {mib(mean['token_bytes'])} {mib(mean['tile_tail_bytes'])} {mib(mean['untouched_bytes'])} {peak:>16}")


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else "mixtral-8x7b"
    buffers, pads, failed = [], [], 0
    for path in sorted(glob.glob(f"traces/{model}_S*/rank*.npz")):
        folder = Path(path).parent.name
        rows, pad, problems = analyze(T.load(path), folder)
        buffers += rows
        pads += pad
        failed += len(problems)
        for p in problems[:10]:
            print(f"PROBLEM {path}: {p}")
    if not buffers:
        print("no traces found")
        return 1
    write(Path(f"results/{model}_buffers.csv"), buffers)
    write(Path(f"results/{model}_padding.csv"), pads)
    for folder in dict.fromkeys(r["folder"] for r in buffers):
        print_summary(folder, buffers, pads)
    print(f"\n{failed} problems -> results/{model}_buffers.csv, results/{model}_padding.csv")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
