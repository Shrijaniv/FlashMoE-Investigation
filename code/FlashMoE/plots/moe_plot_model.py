#!/usr/bin/env python3
"""Summary charts for any model, from whatever results exist. No GPU needed; needs matplotlib.

    module load python
    python moe_plot_model.py mixtral-8x22b [OUT_DIR]

OUT_DIR defaults to ../experiments/<model>/charts. Writes, when the inputs exist:
  e1_memory.png    live vs. allocated per buffer class (results/<model>_buffers.csv, base trace)
  scaling.png      E2 and E5: time and allocated memory against tokens routed
  routing.png      E3: dropped tokens and time by routing level, default vs. no-drop capacity
  baseline.png     FlashMoE vs. the non-fused baseline for every configuration both ran
  memory_use.png   peak and average live memory against allocated, for every single trace

Timed results come from results/<EXP>_<model>_rep.csv when repeats exist, else results/<EXP>_<model>.csv.
A point or bar is the median over runs; a whisker spans p5 to p95 with 5 or more runs, min to max with
2 to 4, and is absent with 1. Every run's value is first averaged over its GPUs.
"""
import sys as _sys, pathlib as _pathlib  # make bench/, postprocess/, plots/ and the patched flashmoe/ importable
_FM = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_FM)] + [str(_FM / _d) for _d in ("bench", "postprocess", "plots")]
import csv
import glob
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import moe_timeline as T

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
LIGHT, MID = "#e6e5e1", "#a9c9ef"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
MIB = 2**20
CONFIG = ("S", "k", "routing", "capacity")


def style(ax, x_grid: bool = False) -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=INK_2, labelsize=10, length=0)
    ax.grid(axis="x" if x_grid else "y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def heading(fig, title: str, note: str) -> float:
    """Title and note at a fixed distance from the top, whatever the figure height. Returns the axes top."""
    h = fig.get_figheight()
    fig.text(0.012, 1 - 0.3 / h, title, fontsize=14, color=INK, va="center")
    fig.text(0.012, 1 - 0.62 / h, note, fontsize=10, color=INK_2, va="center")
    return 1 - 1.05 / h


def mib(v: float) -> str:
    return f"{v:.2f}" if v < 1 else f"{v:.1f}"


def summary(values: list) -> dict:
    v = np.asarray(values, dtype=float)
    if len(v) >= 5:
        lo, hi = np.percentile(v, 5), np.percentile(v, 95)
    elif len(v) > 1:
        lo, hi = v.min(), v.max()
    else:
        lo = hi = v[0]
    return dict(mid=float(np.median(v)), lo=float(lo), hi=float(hi), n=len(v))


def runs(path: Path, pick) -> dict:
    """{config: [one value per run]}. A run is one repeat, or one block of consecutive per-GPU rows."""
    if not path.exists():
        return {}
    rows = list(csv.DictReader(open(path)))
    cells = defaultdict(list)
    block, last = 0, None
    for r in rows:
        key = tuple(r[c] for c in CONFIG)
        rep = r.get("rep")
        if rep is None:  # single runs: a new block starts at rank 0
            if r.get("rank") == "0" or key != last:
                block += 1
            rep = block
        last = key
        value = pick(r)
        if value not in ("", None):
            cells[(key, rep)].append(float(value))
    out = defaultdict(list)
    for (key, _rep), values in cells.items():
        out[key].append(float(np.mean(values)))
    return {k: summary(v) for k, v in out.items()}


def flash(model: str, exp: str, field: str) -> dict:
    rep = Path(f"results/{exp}_{model}_rep.csv")
    path = rep if rep.exists() else Path(f"results/{exp}_{model}.csv")
    return runs(path, lambda r: r.get(field))


def base(model: str, field: str = "time") -> dict:
    rep = Path(f"results/baseline_{model}_rep.csv")
    path = rep if rep.exists() else Path(f"results/baseline_{model}.csv")
    if field == "time":
        return runs(path, lambda r: r.get("time_graph_ms") or r.get("time_eager_ms"))
    return runs(path, lambda r: r.get(field))


def whisker(points: list) -> np.ndarray:
    return np.array([[p["mid"] - p["lo"] for p in points], [p["hi"] - p["mid"] for p in points]])


def e1_memory(model: str, out: Path) -> None:
    path = Path(f"results/{model}_buffers.csv")
    if not path.exists():
        return
    rows = [r for r in csv.DictReader(open(path)) if r["folder"].endswith("_S1024_uniform_default_kmodel")]
    if not rows:
        return
    cls = defaultdict(lambda: defaultdict(list))
    for r in rows:  # sum the buffers of a class on each GPU, then average the GPUs
        for f in ("allocated_bytes", "peak_live_bytes", "avg_live_bytes"):
            if r[f] not in ("", None):
                cls[r["buffer_class"]][(f, r["rank"])].append(float(r[f]))
    names, alloc, peak, avg = [], [], [], []
    for name, cells in cls.items():
        per = defaultdict(list)
        for (f, _rank), v in cells.items():
            per[f].append(sum(v) / MIB)
        names.append(name)
        alloc.append(np.mean(per["allocated_bytes"]))
        peak.append(np.mean(per["peak_live_bytes"]) if per["peak_live_bytes"] else np.nan)
        avg.append(np.mean(per["avg_live_bytes"]) if per["avg_live_bytes"] else np.nan)
    order = np.argsort(alloc)
    fig, ax = plt.subplots(figsize=(11, 0.6 * len(names) + 2.4), facecolor=SURFACE)
    style(ax, x_grid=True)
    y = np.arange(len(names))
    a, p, m = (np.array(v)[order] for v in (alloc, peak, avg))
    ax.barh(y, a, color=LIGHT, height=0.6, label="Allocated")
    ax.barh(y, np.nan_to_num(p), color=MID, height=0.6, label="Peak live")
    ax.barh(y, np.nan_to_num(m), color=BLUE, height=0.6, label="Average live")
    for yi, ai, pi, mi in zip(y, a, p, m):
        note = f"{mib(ai)} MiB" if np.isnan(pi) else f"{mib(mi)} avg · {mib(pi)} peak · {mib(ai)} MiB"
        ax.text(ai + max(a) * 0.01, yi, note, va="center", fontsize=9, color=INK_2)
    ax.set_yticks(y, [names[i] for i in order])
    ax.set_xlim(0, max(a) * 1.45)
    ax.set_xlabel("MiB per GPU, mean over GPUs", fontsize=10, color=INK_2)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    top = heading(fig, f"E1: live vs. allocated memory, {model}",
            "S=1024, model's k, uniform routing, default capacity. One traced forward pass per GPU. "
            "Bars without live data are untracked.")
    fig.subplots_adjust(left=0.24, right=0.98, top=top, bottom=0.75 / fig.get_figheight())
    fig.savefig(out / "e1_memory.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def scaling(model: str, out: Path) -> None:
    sets = []
    for exp, color, marker, label in (("E2", BLUE, "o", "Vary tokens per GPU, S (E2)"),
                                      ("E5", ORANGE, "s", "Vary top-k (E5)")):
        t, a = flash(model, exp, "time_ms"), flash(model, exp, "allocated_total_bytes")
        keys = sorted(set(t) & set(a), key=lambda c: int(c[0]) * int(c[1]))
        if keys:
            sets.append((keys, t, a, color, marker, label))
    if not sets:
        return
    gpus = 4
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), facecolor=SURFACE)
    for ax, which, label in ((axes[0], 1, "Time per forward (ms)"), (axes[1], 2, "Buffers allocated (MiB per GPU)")):
        style(ax)
        for keys, t, a, color, marker, name in sets:
            x = [int(c[0]) * int(c[1]) * gpus for c in keys]
            pts = [t[c] for c in keys] if which == 1 else [dict(a[c], **{k: a[c][k] / MIB for k in ("mid", "lo", "hi")}) for c in keys]
            ax.errorbar(x, [p["mid"] for p in pts], yerr=whisker(pts), color=color, marker=marker, markersize=8,
                        linewidth=2 if marker == "o" else 0, elinewidth=1.5, capsize=4, label=name,
                        markerfacecolor=color if marker == "o" else "none", markeredgewidth=2)
        ax.set_xlabel(f"Total tokens routed across {gpus} GPUs (S × k × {gpus})", fontsize=10, color=INK_2)
        ax.set_title(label, loc="left", fontsize=11, color=INK, pad=10)
        ax.set_ylim(0, None)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    n = max(p["n"] for keys, t, *_ in sets for p in t.values())
    runs_note = "One run per point." if n == 1 else f"Median of up to {n} runs per point; whiskers show p5 to p95."
    top = heading(fig, f"Runtime and memory against tokens routed, {model}",
                  f"Uniform routing, default capacity. Allocated includes send regions. {runs_note}")
    fig.subplots_adjust(left=0.07, right=0.98, top=top, bottom=0.14, wspace=0.25)
    fig.savefig(out / "scaling.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def routing(model: str, out: Path) -> None:
    t, d = flash(model, "E3", "time_ms"), flash(model, "E3", "dropped_pct")
    levels = [r for r in ("uniform", "mild", "heavy") if any(c[2] == r for c in t)]
    if not levels:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), facecolor=SURFACE)
    x = np.arange(len(levels))
    for ax, data, label in ((axes[0], d, "Tokens dropped (%)"), (axes[1], t, "Time per forward (ms)")):
        style(ax)
        for i, (cap, color, name) in enumerate((("default", BLUE, "Default capacity"), ("nodrop", ORANGE, "No-drop capacity"))):
            pts = [next((v for c, v in data.items() if c[2] == r and c[3] == cap), None) for r in levels]
            have = [j for j, p in enumerate(pts) if p]
            if not have:
                continue
            ps = [pts[j] for j in have]
            ax.bar(x[have] + (i - 0.5) * 0.36, [p["mid"] for p in ps], width=0.34, color=color, label=name,
                   yerr=whisker(ps), ecolor=INK_2, capsize=4)
            for j, p in zip(have, ps):
                ax.text(x[j] + (i - 0.5) * 0.36, p["hi"], f"{p['mid']:.2f}", ha="center", va="bottom", fontsize=9, color=INK)
        ax.set_xticks(x, levels)
        ax.set_title(label, loc="left", fontsize=11, color=INK, pad=10)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    top = heading(fig, f"Routing skew: dropped tokens and runtime, {model}",
            "S=1024, model's k. Median over runs; whiskers show p5 to p95 when there are 5 or more runs.")
    fig.subplots_adjust(left=0.07, right=0.98, top=top, bottom=0.1, wspace=0.25)
    fig.savefig(out / "routing.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def baseline(model: str, out: Path) -> None:
    b = base(model)
    if not b:
        return
    f = {}
    for exp in ("E1", "E2", "E3", "E5"):
        for c, v in flash(model, exp, "time_ms").items():
            f.setdefault(c, v)
    keys = [c for c in f if c in b]
    keys.sort(key=lambda c: (c[3], c[2], int(c[1]), int(c[0])))
    if not keys:
        return
    labels = [f"S={c[0]} k={c[1]} {c[2]} {c[3]}" for c in keys]
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(keys) + 2.6), facecolor=SURFACE)
    style(ax, x_grid=True)
    y = np.arange(len(keys))
    fp, bp = [f[c] for c in keys], [b[c] for c in keys]
    ax.barh(y - 0.19, [p["mid"] for p in fp], height=0.36, color=BLUE, label="FlashMoE", xerr=whisker(fp), ecolor=INK_2, capsize=3)
    ax.barh(y + 0.19, [p["mid"] for p in bp], height=0.36, color=ORANGE, label="Non-fused baseline", xerr=whisker(bp), ecolor=INK_2, capsize=3)
    for yi, fi, bi in zip(y, fp, bp):
        ax.text(max(fi["hi"], bi["hi"]) * 1.02, yi, f"{fi['mid'] / bi['mid']:.2f}x", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Time per forward (ms). Label: FlashMoE time ÷ baseline time", fontsize=10, color=INK_2)
    ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    n = max(p["n"] for p in fp + bp)
    runs_note = "One run each." if n == 1 else f"Median of up to {n} runs; whiskers show p5 to p95."
    top = heading(fig, f"FlashMoE vs. non-fused baseline, {model}",
                  f"Router not included. Baseline: CUDA-graph time, or eager where dropless. {runs_note}")
    fig.subplots_adjust(left=0.27, right=0.93, top=top, bottom=0.75 / fig.get_figheight())
    fig.savefig(out / "baseline.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def memory_use(model: str, out: Path) -> None:
    points = []

    def order(d):  # numeric S first, then the rest of the folder name
        rest = Path(d).name[len(model) + 2:]
        return int(rest.split("_")[0]), rest
    for d in sorted(glob.glob(f"traces/{model}_S*/"), key=order):
        if "_x" in Path(d).name:
            continue
        peaks, avgs, alloc = [], [], None
        for path in sorted(glob.glob(f"{d}rank*.npz")):
            trace = T.load(path)
            rows, s = T.summarize(trace)
            t = np.array([r[0] for r in rows])
            total = np.array([r[1] + r[2] + r[3] for r in rows], dtype=float)
            peaks.append(total.max() / MIB)
            avgs.append((total[:-1] * np.diff(t)).sum() / s["step_us"] / MIB)
            # the whole allocation: the three tracked buffers plus two send regions, each the inbox's size
            alloc = (sum(v["allocated"] for v in s["classes"].values()) + 2 * s["classes"]["inbox"]["allocated"]) / MIB
        if peaks:
            points.append((Path(d).name.replace(f"{model}_", ""), np.mean(avgs), np.mean(peaks), alloc))
    if not points:
        return
    fig, ax = plt.subplots(figsize=(11, 0.5 * len(points) + 2.2), facecolor=SURFACE)
    style(ax, x_grid=True)
    y = np.arange(len(points))
    ax.barh(y, [p[3] for p in points], color=LIGHT, height=0.6, label="Allocated (incl. send regions)")
    ax.barh(y, [p[2] for p in points], color=MID, height=0.6, label="Peak live")
    ax.barh(y, [p[1] for p in points], color=BLUE, height=0.6, label="Average live")
    for yi, p in zip(y, points):
        ax.text(p[3] * 1.01, yi, f"{100 * p[1] / p[3]:.0f}% avg · {100 * p[2] / p[3]:.0f}% peak", va="center", fontsize=9, color=INK_2)
    ax.set_yticks(y, [p[0] for p in points])
    ax.invert_yaxis()
    ax.set_xlabel("MiB per GPU, mean over GPUs. Live = inbox + staging + combine", fontsize=10, color=INK_2)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    top = heading(fig, f"Live vs. allocated memory for every trace, {model}",
                  "One traced forward pass per GPU per configuration. Percentages are of the whole allocation.")
    fig.subplots_adjust(left=0.27, right=0.86, top=top, bottom=0.75 / fig.get_figheight())
    fig.savefig(out / "memory_use.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else "mixtral-8x22b"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(f"../experiments/{model}/charts")
    out.mkdir(parents=True, exist_ok=True)
    for chart in (e1_memory, scaling, routing, baseline, memory_use):
        try:
            chart(model, out)
        except Exception as e:  # one chart's missing data shouldn't stop the others
            print(f"{chart.__name__}: skipped ({e})")
    made = sorted(p.name for p in out.glob("*.png"))
    print(f"{model}: {', '.join(made) or 'no charts (no results yet)'} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
