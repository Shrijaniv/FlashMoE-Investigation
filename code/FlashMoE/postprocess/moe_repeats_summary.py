#!/usr/bin/env python3
"""Distributions over repeats for one model: runtime, drops, imbalance and live memory. No GPU needed.

    python moe_repeats_summary.py mixtral-8x22b

Reads what run_model.sh writes when REPEATS > 1 or TRACE_REPEATS > 1:
  results/<EXP>_<model>_rep.csv        FlashMoE timed repeats, one row per GPU per repeat
  results/baseline_<model>_rep.csv     non-fused baseline repeats, one row per GPU per repeat
  traces/<model>_*_x<N>/rep*/rank*.npz trace repeats
Writes results/<model>_repeats_summary.csv, one row per (source, configuration, metric), and prints it.

Definitions match the single-run reports, so the numbers are comparable:
  time_ms        mean over GPUs within a repeat (moe_plot_summary.py does the same)
  peak_live_mib  per GPU, the peak of inbox + staging + combine on that GPU's clock, then mean over GPUs
  avg_live_mib   per GPU, the time average of that same total, then mean over GPUs
Each repeat uses its own random seed (tokens and routing), so the spread covers routing randomness and
run-to-run noise. All repeats of one configuration run in one process on one node, so differences between
nodes aren't covered; run a configuration as separate jobs for that.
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

CONFIG = ("exp", "S", "k", "routing", "capacity", "gpus")
STATS = ("n", "mean", "std", "min", "p5", "median", "p95", "max")


def stats(values: list) -> dict:
    v = np.asarray(values, dtype=float)
    return dict(n=len(v), mean=v.mean(), std=v.std(ddof=1) if len(v) > 1 else 0.0, min=v.min(),
                p5=np.percentile(v, 5), median=np.median(v), p95=np.percentile(v, 95), max=v.max())


def per_repeat(rows: list, metrics: dict) -> dict:
    """{config: {metric: [one value per repeat]}}; each repeat's value is the mean over its GPUs."""
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = tuple(r.get(c, "") for c in CONFIG)
        for name, pick in metrics.items():
            value = pick(r)
            if value not in ("", None):
                groups[key][(name, r.get("rep", "0"))].append(float(value))
    out = {}
    for key, cells in groups.items():
        out[key] = defaultdict(list)
        for (name, _rep), values in cells.items():
            out[key][name].append(float(np.mean(values)))
    return out


def timed(model: str) -> list:
    found = []
    for path in sorted(glob.glob(f"results/*_{model}_rep.csv")):
        rows = list(csv.DictReader(open(path)))
        if Path(path).name.startswith("baseline_"):
            # the graph time is the like-for-like number; dropless runs only have eager time
            pick = {"time_ms": lambda r: r.get("time_graph_ms") or r.get("time_eager_ms"),
                    "dropped_pct": lambda r: r.get("dropped_pct")}
            for r in rows:
                r.setdefault("exp", "baseline")
            source = "baseline"
        else:
            pick = {"time_ms": lambda r: r.get("time_ms"), "dropped_pct": lambda r: r.get("dropped_pct"),
                    "imbalance": lambda r: r.get("imbalance")}
            source = f"flashmoe:{Path(path).name.split('_')[0]}"  # E1, E2, ... or trace
        for key, metrics in per_repeat(rows, pick).items():
            for name, values in metrics.items():
                found.append(dict(source=source, **dict(zip(CONFIG, key)), metric=name, **stats(values)))
    return found


def traced(model: str) -> list:
    groups = defaultdict(lambda: defaultdict(list))  # folder -> rep -> per-GPU (peak, avg) in MiB
    meta_of = {}
    for path in sorted(glob.glob(f"traces/{model}_*_x*/rep*/rank*.npz")):
        trace = T.load(path)
        rows, s = T.summarize(trace)
        if s["problems"]:
            print(f"skipping {path}: {s['problems'][0]}")
            continue
        t = np.array([r[0] for r in rows])
        total = np.array([r[1] + r[2] + r[3] for r in rows], dtype=float)
        area = (total[:-1] * np.diff(t)).sum() if len(t) > 1 else 0.0
        folder, rep = Path(path).parent.parent.name, Path(path).parent.name
        groups[folder][rep].append((total.max() / 2**20, area / s["step_us"] / 2**20))
        meta_of[folder] = trace["meta"]
    found = []
    for folder, reps in groups.items():
        m = meta_of[folder]
        key = dict(exp="trace", S=m["S"], k=m["k"], routing=m["routing"], capacity=m["capacity"], gpus=m["world"])
        peak = [np.mean([g[0] for g in gpus]) for gpus in reps.values()]
        avg = [np.mean([g[1] for g in gpus]) for gpus in reps.values()]
        found.append(dict(source=f"trace:{folder}", **key, metric="peak_live_mib", **stats(peak)))
        found.append(dict(source=f"trace:{folder}", **key, metric="avg_live_mib", **stats(avg)))
    return found


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else "mixtral-8x22b"
    rows = timed(model) + traced(model)
    if not rows:
        print(f"no repeat results for {model}: run run_model.sh with REPEATS or TRACE_REPEATS above 1")
        return 1
    for r in rows:
        for s in STATS[1:]:
            r[s] = round(r[s], 4)
    out = Path(f"results/{model}_repeats_summary.csv")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'source':<44} {'S':>5} {'k':>2} {'routing':<8} {'capacity':<8} {'metric':<14} "
          f"{'n':>3} {'mean':>9} {'p5':>9} {'median':>9} {'p95':>9}")
    for r in rows:
        print(f"{r['source'][:44]:<44} {r['S']:>5} {r['k']:>2} {r['routing']:<8} {r['capacity']:<8} "
              f"{r['metric']:<14} {r['n']:>3} {r['mean']:>9.3f} {r['p5']:>9.3f} {r['median']:>9.3f} {r['p95']:>9.3f}")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
