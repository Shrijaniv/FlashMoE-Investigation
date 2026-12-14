#!/usr/bin/env python3
"""Comparison charts across experiments, built from existing results. No GPU needed.

    module load python
    python moe_plot_summary.py

Run moe_results.py first. Writes three charts to results/:
  E2_E5_scaling.png  runtime and allocated memory against total tokens routed
  E3_routing.png     dropped tokens and runtime for each routing level and capacity
  memory_use.png     average and peak live memory against allocated, for every configuration

Runtimes come from the timed runs (results/E*_mixtral-8x7b.csv). Live memory comes from the traces,
which are separate runs with different seeds. Every value is averaged over the 4 GPUs.
"""
import sys as _sys, pathlib as _pathlib  # make bench/, postprocess/, plots/ and the patched flashmoe/ importable
_FM = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_FM)] + [str(_FM / _d) for _d in ("bench", "postprocess", "plots")]
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL = "mixtral-8x7b"
BLUE, ORANGE = "#2a78d6", "#eb6834"
PEAK, NEVER = "#a9c9ef", "#e6e5e1"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
MIB = 2**20
RESULTS = Path("results")


def timed(exp: str) -> list:
    """One dict per configuration, in file order, averaged over the GPUs."""
    groups = {}
    for r in csv.DictReader(open(RESULTS / f"{exp}_{MODEL}.csv")):
        groups.setdefault((r["S"], r["k"], r["routing"], r["capacity"]), []).append(r)
    out = []
    for (s, k, routing, capacity), rows in groups.items():
        assert len(rows) == 4, f"{exp} {s} {k} {routing} {capacity}: {len(rows)} rows, expected 4"
        out.append(dict(S=int(s), k=int(k), routing=routing, capacity=capacity,
                        routed=int(rows[0]["tokens_routed"]),
                        time_ms=np.mean([float(r["time_ms"]) for r in rows]),
                        dropped_pct=float(rows[0]["dropped_pct"]),
                        imbalance=float(rows[0]["imbalance"]),
                        alloc_mib=(int(rows[0]["alloc_heap_bytes"]) + int(rows[0]["alloc_staging_bytes"])) / MIB))
    return out


def live(folder: str, timelines: list) -> dict:
    """Combined live MiB of the three tracked buffers, as moe_plot_e1.py computes it."""
    rows = [r for r in timelines if r["folder"] == folder]
    assert len(rows) == 4 and all(r["problems"] == "0" and r["lost"] == "0" and r["bytes_match"] == "True"
                                  for r in rows), f"{folder}: not usable"
    peaks, means = [], []
    for r in rows:
        d = np.genfromtxt(Path("traces", folder, f"rank{r['rank']}.csv"), delimiter=",", names=True)
        total = (d["inbox_bytes"] + d["staging_bytes"] + d["combine_bytes"]) / MIB
        peaks.append(total.max())
        means.append((total[:-1] * np.diff(d["time_us"])).sum() / float(r["step_us"]))
    assert len(peaks) == 4, folder
    # two send regions, each the size of the inbox: reserved, but nothing writes them on one node
    send = 2 * float(rows[0]["inbox_alloc_mib"])
    tracked = sum(float(rows[0][f"{c}_alloc_mib"]) for c in ("inbox", "staging", "combine"))
    return dict(peak=float(np.mean(peaks)), avg=float(np.mean(means)), tracked=tracked, send=send)


def style(ax, x_grid: bool = False) -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=INK_2, labelsize=10, length=0)
    ax.grid(axis="x" if x_grid else "y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def heading(fig, title: str, note: str, note_y: float = 0.895) -> None:
    fig.text(0.012, 0.955, title, fontsize=14, color=INK, va="center")
    fig.text(0.012, note_y, note, fontsize=10, color=INK_2, va="center")


def scaling() -> None:
    e2, e5 = timed("E2"), timed("E5")
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), facecolor=SURFACE)
    panels = (("time_ms", "Time per forward (ms)", "{:.2f} ms"), ("alloc_mib", "Data buffers allocated (MiB per GPU)", "{:.0f} MiB"))
    for ax, (key, label, fmt) in zip(axes, panels):
        style(ax)
        x2, y2 = [c["routed"] for c in e2], [c[key] for c in e2]
        x5, y5 = [c["routed"] for c in e5], [c[key] for c in e5]
        ax.plot(x2, y2, color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor=SURFACE,
                markeredgewidth=1.5, label="Vary tokens per GPU, S (E2)", zorder=3)
        ax.plot(x5, y5, linestyle="none", marker="s", markersize=13, markerfacecolor="none",
                markeredgecolor=ORANGE, markeredgewidth=2, label="Vary top-k (E5)", zorder=4)
        for x, y in zip(x2, y2):
            ax.annotate(fmt.format(y), (x, y), xytext=(13, -13), textcoords="offset points", ha="left",
                        fontsize=10, color=INK)
        ax.set_xlim(0, 36000)
        ax.set_ylim(0, max(y2) * 1.15)
        ax.set_xticks(x2, [f"{v:,}" for v in x2])
        ax.set_xlabel("Total tokens routed across 4 GPUs (S × k × 4)", fontsize=10, color=INK_2)
        ax.set_title(label, loc="left", fontsize=11, color=INK, pad=10)
    heading(fig, "Runtime and memory follow tokens routed, whether S or k changes",
            "Mixtral-8x7B, 4 GPUs, uniform routing, default capacity. Each point is one timed run on a 40 GB A100.")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.87), ncol=2, frameon=False,
               fontsize=10, labelcolor=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.8), w_pad=3)
    save(fig, "E2_E5_scaling.png")


def routing() -> None:
    e3 = timed("E3")
    order = ("uniform", "mild", "heavy")
    get = {(c["routing"], c["capacity"]): c for c in e3}
    alloc = {cap: get["uniform", cap]["alloc_mib"] for cap in ("default", "nodrop")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), facecolor=SURFACE)
    panels = (("dropped_pct", "Tokens dropped (%)", "{:.1f}%"), ("time_ms", "Time per forward (ms)", "{:.2f}"))
    series = (("default", f"Default capacity ({alloc['default']:.0f} MiB per GPU)", BLUE),
              ("nodrop", f"No-drop capacity ({alloc['nodrop']:.0f} MiB per GPU)", ORANGE))
    width = 0.34
    for ax, (key, label, fmt) in zip(axes, panels):
        style(ax)
        for i, (cap, name, color) in enumerate(series):
            xs = np.arange(len(order)) + (i - 0.5) * (width + 0.03)
            ys = [get[r, cap][key] for r in order]
            ax.bar(xs, ys, width=width, color=color, label=name, zorder=3)
            for x, y in zip(xs, ys):
                ax.annotate(fmt.format(y), (x, y), xytext=(0, 4), textcoords="offset points", ha="center",
                            fontsize=10, color=INK)
        ticks = []
        for r in order:
            low, high = sorted(get[r, c]["imbalance"] for c in ("default", "nodrop"))
            span = f"{low:.2f}" if f"{low:.2f}" == f"{high:.2f}" else f"{low:.2f}–{high:.2f}"
            ticks.append(f"{r.capitalize()}\nimbalance {span}")
        ax.set_xticks(range(len(order)), ticks)
        ax.set_ylim(0, max(c[key] for c in e3) * 1.15)
        ax.set_title(label, loc="left", fontsize=11, color=INK, pad=10)
    heading(fig, "Skew costs dropped tokens at default capacity, and runtime without drops",
            "Mixtral-8x7B, S=1024, k=2, 4 GPUs. Default-capacity times stay near 6 ms even with up to 45% of tokens dropped.")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.87), ncol=2, frameon=False,
               fontsize=10, labelcolor=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.8), w_pad=3)
    save(fig, "E3_routing.png")


def memory() -> None:
    timelines = list(csv.DictReader(open(RESULTS / f"{MODEL}_timelines.csv")))
    base = f"{MODEL}_S{{}}_{{}}_{{}}_k{{}}"
    groups = (
        ("E2: tokens per GPU", [(f"S={s}", base.format(s, "uniform", "default", "model")) for s in (512, 1024, 2048, 4096)]),
        ("E3: routing and capacity", [(f"{r.capitalize()}, {'no-drop' if c == 'nodrop' else 'default'}",
                                       base.format(1024, r, c, "model"))
                                      for c in ("default", "nodrop") for r in ("uniform", "mild", "heavy")]),
        ("E5: top-k", [(f"k={k}", base.format(1024, "uniform", "default", "model" if k == 2 else k)) for k in (1, 2, 4)]),
    )
    fig, ax = plt.subplots(figsize=(11, 7.4), facecolor=SURFACE)
    style(ax, x_grid=True)
    y, ticks, labels = 0, [], []
    for title, rows in groups:
        ax.text(-0.012, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=10.5,
                color=INK, fontweight="bold")
        y += 1
        for name, folder in rows:
            m = live(folder, timelines)
            total = m["tracked"] + m["send"]
            ax.barh(y, m["avg"], color=BLUE, height=0.68, edgecolor=SURFACE, linewidth=1.5,
                    label="Live on average" if y == 1 else None, zorder=3)
            ax.barh(y, m["peak"] - m["avg"], left=m["avg"], color=PEAK, height=0.68, edgecolor=SURFACE, linewidth=1.5,
                    label="Extra at peak" if y == 1 else None, zorder=3)
            ax.barh(y, m["tracked"] - m["peak"], left=m["peak"], color=NEVER, height=0.68, edgecolor=SURFACE,
                    linewidth=1.5, label="Never live" if y == 1 else None, zorder=3)
            ax.barh(y, m["send"], left=m["tracked"], color=SURFACE, height=0.68, edgecolor=INK_2, linewidth=0.8,
                    hatch="////", label="Send regions, unused on one node" if y == 1 else None, zorder=3)
            ax.annotate(f"peak {m['peak']:.0f}, average {m['avg']:.0f} of {total:.0f} MiB", (total, y), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=9.5, color=INK)
            ticks.append(y)
            labels.append(name)
            y += 1
        y += 0.5
    ax.set_yticks(ticks, labels, fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 660)
    ax.set_xticks(range(0, 500, 100))
    ax.set_xlabel("MiB per GPU, averaged over 4 GPUs. Bookkeeping and scheduler buffers (under 1.1 MiB) not shown", fontsize=10, color=INK_2, loc="left")
    heading(fig, "Live memory averages about a third of the allocation or less",
            "Mixtral-8x7B, 4 GPUs, one traced forward pass each. S=1024, k=2, uniform, default is the same trace in all three groups.",
            note_y=0.915)
    fig.legend(loc="upper left", bbox_to_anchor=(0.005, 0.898), ncol=4, frameon=False, fontsize=10, labelcolor=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    save(fig, "memory_use.png")


def save(fig, name: str) -> None:
    out = RESULTS / name
    fig.savefig(out, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    scaling()
    routing()
    memory()
