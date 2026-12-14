#!/usr/bin/env python3
"""Rebuild live(t) per buffer from a moe_harness.py --trace file.

    python moe_timeline.py traces/mixtral-8x7b_S1024/rank0.npz

Writes <trace>.csv (time_us, inbox, staging, combine, live bytes after each change) and prints
peak and time-averaged utilization. Each buffer's changes are timed on the GPU that owns it,
so ranks never need their clocks compared.

A buffer counts as live:
  inbox    from the dispatch signal until the last GEMM0 of that row tile ends
  staging  from each GEMM0 tile's end until the last GEMM1 of that row tile ends
  combine  from each arrival signal until the combine task for that tile ends

Data lands just before its signal, so inbox and combine starts are slightly late.
"""
import sys as _sys, pathlib as _pathlib  # make bench/, postprocess/, plots/ and the patched flashmoe/ importable
_FM = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_FM)] + [str(_FM / _d) for _d in ("bench", "postprocess", "plots")]
import json
import sys
from collections import defaultdict

import numpy as np

BLOCK, DISPATCH, GEMM0, GEMM1, COMBINE, INBOX_ARRIVE, COMBINE_ARRIVE, COMBINE_ARRIVE_ROW = range(8)
CLASSES = ("inbox", "staging", "combine")
ELEMENT_BYTES = 2


def changes(events, tags, m: dict) -> tuple:
    """Return ([(time_ns, class, delta_bytes)], [problems found])."""
    H, I, bN0, bN1 = m["H"], m["I"], m["bN0"], m["bN1"]
    tiles_n0, tiles_n1 = I // bN0, H // bN1
    out, problems = [], []
    gemm0, gemm1 = defaultdict(list), defaultdict(list)
    arrived, combined = defaultdict(list), defaultdict(list)

    for ev, tag in zip(events.tolist(), tags.tolist()):
        no, start, end = ev[1], ev[6], ev[7]
        if no in (GEMM0, GEMM1, COMBINE) and end == 0:
            problems.append(f"event {no} never ended")
            continue
        if no == INBOX_ARRIVE:
            out.append((start, "inbox", tag[2] * H * ELEMENT_BYTES))
        elif no == GEMM0:
            gemm0[tag[0], tag[1] // tiles_n0].append((end, tag[2]))
        elif no == GEMM1:
            gemm1[tag[0], tag[1] // tiles_n1].append((end, tag[2]))
        elif no == COMBINE:
            combined[tag[0], tag[1], tag[3] & 0xFFFF].append((end, tag[2]))
        elif no == COMBINE_ARRIVE:
            arrived[tag[0], tag[1], tag[3] & 0xFFFF].append((start, tag[2]))
        elif no == COMBINE_ARRIVE_ROW:
            for col in range(tiles_n1):
                arrived[tag[0], tag[1], col].append((start, tag[2]))

    for key, tiles in gemm0.items():
        if len(tiles) != tiles_n0:
            problems.append(f"row tile {key}: {len(tiles)} GEMM0 tasks, expected {tiles_n0}")
        rows = tiles[0][1]
        out.append((max(t for t, _ in tiles), "inbox", -rows * H * ELEMENT_BYTES))
        out.extend((t, "staging", rows * bN0 * ELEMENT_BYTES) for t, _ in tiles)
    for key, tiles in gemm1.items():
        if len(tiles) != tiles_n1:
            problems.append(f"row tile {key}: {len(tiles)} GEMM1 tasks, expected {tiles_n1}")
        # free what GEMM0 actually wrote, so a row tile can't go negative if events were lost
        rows = tiles[0][1]
        written = len(gemm0.get(key, ())) * rows * bN0 * ELEMENT_BYTES
        out.append((max(t for t, _ in tiles), "staging", -written))
    if set(gemm0) != set(gemm1):
        problems.append(f"{len(set(gemm0) ^ set(gemm1))} row tiles missing a GEMM0 or GEMM1 stage")
    for key, tiles in arrived.items():
        for t, rows in tiles:
            out.append((t, "combine", rows * bN1 * ELEMENT_BYTES))
        for t, rows in combined.get(key, ()):
            out.append((t, "combine", -rows * bN1 * ELEMENT_BYTES))
        if len(combined.get(key, ())) != len(tiles):
            problems.append(f"combine tile {key}: {len(tiles)} arrivals, {len(combined.get(key, ()))} tasks")
    if set(combined) - set(arrived):
        problems.append(f"{len(set(combined) - set(arrived))} combine tiles with no arrival")
    return sorted(out, key=lambda c: c[0]), problems


def summarize(trace: dict) -> tuple:
    """Return (rows of time + live bytes per class, summary dict)."""
    m = trace["meta"]
    events, tags = trace["events"], trace["tags"]
    blocks = events[events["event_no"] == BLOCK]
    t0 = int(blocks["start_ns"].min())
    t1 = int(blocks["end_ns"].max())
    delta, problems = changes(events, tags, m)
    if trace["lost"]:
        problems.append(f"{trace['lost']} events lost to a full buffer; raise --trace-events")

    region = m["heap_bytes"] // 4
    allocated = {"inbox": region, "staging": m["staging_bytes"], "combine": region}
    live = dict.fromkeys(CLASSES, 0)
    peak = dict.fromkeys(CLASSES, 0)
    area = dict.fromkeys(CLASSES, 0.0)
    rows, last = [], t0
    for t, cls, d in delta:
        for c in CLASSES:
            area[c] += live[c] * (t - last)
        last = t
        live[cls] += d
        peak[cls] = max(peak[cls], live[cls])
        rows.append(((t - t0) / 1e3, live["inbox"], live["staging"], live["combine"]))
    for c in CLASSES:
        if live[c] != 0:
            problems.append(f"{c} ends at {live[c]} bytes, expected 0")
    step = t1 - t0
    summary = {"step_us": step / 1e3, "problems": problems, "classes": {
        c: {"allocated": allocated[c], "peak": peak[c], "peak_pct": 100 * peak[c] / allocated[c],
            "time_avg_pct": 100 * area[c] / (allocated[c] * step)} for c in CLASSES}}
    return rows, summary


def load(path: str) -> dict:
    with np.load(path) as f:
        return {"events": f["events"], "tags": f["tags"], "lost": int(f["lost"]), "meta": json.loads(str(f["meta"]))}


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    path = sys.argv[1]
    rows, s = summarize(load(path))
    csv_path = path.rsplit(".", 1)[0] + ".csv"
    np.savetxt(csv_path, np.array(rows), delimiter=",", fmt=["%.3f", "%d", "%d", "%d"],
               header="time_us,inbox_bytes,staging_bytes,combine_bytes", comments="")
    print(f"step {s['step_us']:.1f} us (profiling on, so use for order and proportions only)")
    for c, v in s["classes"].items():
        print(f"{c:8} allocated {v['allocated'] / 2**20:8.1f} MiB  peak {v['peak'] / 2**20:8.1f} MiB "
              f"({v['peak_pct']:.1f}%)  time-averaged {v['time_avg_pct']:.1f}%")
    for p in s["problems"][:20]:
        print("PROBLEM:", p)
    print(f"{len(s['problems'])} problems -> {csv_path}")
    return 1 if s["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
