#!/usr/bin/env python3
"""Summarize every trace of a model into results/<model>_timelines.csv, one row per GPU.

    python moe_results.py mixtral-8x7b

Each trace's bytes are also compared with the harness's separate calculation from expert counts, for
the same run in results/harness.csv or results/traces_<model>.csv. bytes_match is True, False or blank
if no matching row exists.
"""
import sys as _sys, pathlib as _pathlib  # make bench/, postprocess/, plots/ and the patched flashmoe/ importable
_FM = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_FM)] + [str(_FM / _d) for _d in ("bench", "postprocess", "plots")]
import csv
import glob
import sys
from pathlib import Path

import numpy as np

import moe_timeline as T


def phases(trace: dict) -> dict:
    e = trace["events"]
    t0 = int(e[e["event_no"] == T.BLOCK]["start_ns"].min())

    def span(no):
        x = e[e["event_no"] == no]
        end = x["end_ns"] if x["end_ns"].any() else x["start_ns"]
        return round((int(x["start_ns"].min()) - t0) / 1e3, 1), round((int(end.max()) - t0) / 1e3, 1)

    out = {}
    for name, no in (("dispatch", T.DISPATCH), ("gemm0", T.GEMM0), ("gemm1", T.GEMM1), ("combine", T.COMBINE)):
        out[f"{name}_start_us"], out[f"{name}_end_us"] = span(no)
    return out


def trace_bytes(trace: dict) -> dict:
    """Total bytes each buffer received, from the kernel's own events."""
    e, g, m = trace["events"], trace["tags"].astype(np.int64), trace["meta"]
    no = e["event_no"]
    return {"filled_dispatch_recv_bytes": int(g[no == T.INBOX_ARRIVE][:, 2].sum()) * m["H"] * T.ELEMENT_BYTES,
            "filled_staging_bytes": int(g[no == T.GEMM0][:, 2].sum()) * m["bN0"] * T.ELEMENT_BYTES,
            "filled_combine_recv_bytes": int(g[no == T.COMBINE_ARRIVE][:, 2].sum()) * m["bN1"] * T.ELEMENT_BYTES}


def harness_rows(model: str) -> dict:
    found = {}
    for path in ("results/harness.csv", f"results/traces_{model}.csv"):
        if Path(path).exists():
            for r in csv.DictReader(open(path)):
                if r["model"] == model and r["time_ms"] == "":
                    found[r["S"], r["k"], r["routing"], r["capacity"], r["rank"]] = r
    return found


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else "mixtral-8x7b"
    rows = []
    harness = harness_rows(model)
    for path in sorted(glob.glob(f"traces/{model}_S*/rank*.npz")):
        trace = T.load(path)
        m = trace["meta"]
        _, s = T.summarize(trace)
        row = dict(folder=Path(path).parent.name, rank=m["rank"], S=m["S"], k=m["k"], routing=m["routing"],
                   capacity=m["capacity"], EC=m["EC"], roundEC=m["roundEC"], step_us=round(s["step_us"], 1),
                   events=len(trace["events"]), lost=trace["lost"], problems=len(s["problems"]))
        for c, v in s["classes"].items():
            row[f"{c}_alloc_mib"] = round(v["allocated"] / 2**20, 2)
            row[f"{c}_peak_mib"] = round(v["peak"] / 2**20, 2)
            row[f"{c}_peak_pct"] = round(v["peak_pct"], 1)
            row[f"{c}_avg_pct"] = round(v["time_avg_pct"], 1)
        row.update(phases(trace))
        ref = harness.get((str(m["S"]), str(m["k"]), m["routing"], m["capacity"], str(m["rank"])))
        row["bytes_match"] = "" if ref is None else all(int(ref[c]) == v for c, v in trace_bytes(trace).items())
        rows.append(row)
    if not rows:
        print("no traces found")
        return 1
    out = Path(f"results/{model}_timelines.csv")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if r["problems"] or r["lost"] or r["bytes_match"] is False]
    print(f"{len(rows)} rows from {len({r['folder'] for r in rows})} traces -> {out}; {len(bad)} rows with problems")
    return 0


if __name__ == "__main__":
    sys.exit(main())
