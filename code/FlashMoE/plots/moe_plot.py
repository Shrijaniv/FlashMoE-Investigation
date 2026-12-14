#!/usr/bin/env python3
"""Plot live(t) from moe_timeline.py output, one panel per GPU.

    module load python
    python moe_plot.py traces/mixtral-8x7b_S1024

Reads rank*.csv and rank*.npz in the folder and writes two charts there. Every panel's time starts
at that GPU's own first event, because GPU clocks aren't synchronized.
  live_memory_stacked.png  live MiB per buffer, stacked, averaged over short time bins
  live_memory.png          each buffer's live share of its own allocation, as lines
"""
import sys as _sys, pathlib as _pathlib  # make bench/, postprocess/, plots/ and the patched flashmoe/ importable
_FM = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_FM)] + [str(_FM / _d) for _d in ("bench", "postprocess", "plots")]
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SERIES = (("inbox", "Dispatch inbox", "#2a78d6"), ("staging", "Expert staging", "#eb6834"),
          ("combine", "Combine output", "#1baf7a"))
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"


def load_rank(csv_path: Path) -> tuple:
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    with np.load(csv_path.with_suffix(".npz")) as f:
        meta = json.loads(str(f["meta"]))
    region = meta["heap_bytes"] // 4
    allocated = {"inbox": region, "staging": meta["staging_bytes"], "combine": region}
    return data, allocated, meta


def bin_means(t_ms, values, edges):
    """Exact mean of a step function over each bin."""
    area = np.concatenate(([0.0], np.cumsum(values[:-1] * np.diff(t_ms))))
    return np.diff(np.interp(edges, t_ms, area)) / np.diff(edges)


def stacked_chart(paths: list, folder: Path, bins: int = 30) -> Path:
    loaded = [load_rank(p) for p in paths]
    end = max(d["time_us"][-1] for d, _, _ in loaded) / 1e3
    edges = np.linspace(0, end, bins + 1)
    width = edges[1] - edges[0]
    columns = min(2, len(paths))
    grid_rows = math.ceil(len(paths) / columns)
    fig, axes = plt.subplots(grid_rows, columns, figsize=(11, 3.1 * grid_rows + 1.1), sharex=True, sharey=True,
                             squeeze=False, facecolor=SURFACE)
    for ax, path, (data, allocated, meta) in zip(axes.flat, paths, loaded):
        t = data["time_us"] / 1e3
        bottom = np.zeros(bins)
        for key, label, color in SERIES:
            mib = bin_means(t, data[f"{key}_bytes"] / 2**20, edges)
            ax.bar(edges[:-1], mib, width=width, bottom=bottom, align="edge", color=color, label=label,
                   edgecolor=SURFACE, linewidth=0.8)
            bottom += mib
        total = sum(allocated.values()) / 2**20
        ax.axhline(total, color=INK_2, linewidth=1.2)
        send = meta["heap_bytes"] / 2 / 2**20
        ax.annotate(f"Tracked allocation: {total:.0f} MiB (+{send:.0f} MiB send regions, not tracked)", (end, total),
                    xytext=(0, 4), textcoords="offset points",
                    ha="right", fontsize=9, color=INK)
        ax.set_title(f"GPU {path.stem[4:]}", loc="left", fontsize=11, color=INK)
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_2, labelsize=9, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    for ax in axes.flat[len(paths):]:
        ax.set_visible(False)
    axes[0][0].set_xlim(0, end)
    axes[0][0].set_ylim(0, total * 1.15)
    for ax in axes[-1]:
        ax.set_xlabel("Time since this GPU's first event (ms, with recording on)", fontsize=9, color=INK_2)
    for row in axes:
        row[0].set_ylabel("Live memory (MiB)", fontsize=9, color=INK_2)
    fig.suptitle(f"Live memory in one forward pass: {meta['model']}, S={meta['S']}, k={meta['k']}, "
                 f"{meta['routing']} routing, {meta['capacity']} capacity",
                 x=0.012, y=0.985, ha="left", fontsize=13, color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=3, frameon=False,
               fontsize=10, labelcolor=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out = folder / "live_memory_stacked.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    folder = Path(sys.argv[1])
    paths = sorted(folder.glob("rank*.csv"), key=lambda p: int(p.stem[4:]))
    if not paths:
        print(f"no rank*.csv in {folder}; run moe_timeline.py first")
        return 1

    print(stacked_chart(paths, folder))
    columns = min(2, len(paths))
    grid_rows = math.ceil(len(paths) / columns)
    fig, axes = plt.subplots(grid_rows, columns, figsize=(11, 3.1 * grid_rows + 1.1), sharex=True, sharey=True,
                             squeeze=False, facecolor=SURFACE)
    meta = None
    for ax, path in zip(axes.flat, paths):
        data, allocated, meta = load_rank(path)
        t = data["time_us"] / 1e3
        for key, label, color in SERIES:
            pct = 100 * data[f"{key}_bytes"] / allocated[key]
            ax.step(t, pct, where="post", color=color, linewidth=1.6, label=label, solid_joinstyle="round")
            peak = int(np.argmax(pct))
            ax.plot(t[peak], pct[peak], "o", color=color, markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5)
            ax.annotate(f"{pct[peak]:.0f}%", (t[peak], pct[peak]), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)
        ax.set_title(f"GPU {path.stem[4:]}", loc="left", fontsize=11, color=INK)
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_2, labelsize=9, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    for ax in axes.flat[len(paths):]:
        ax.set_visible(False)
    axes[0][0].set_ylim(0, None)
    top = axes[0][0].get_ylim()[1]
    axes[0][0].set_ylim(0, top * 1.12)  # room for the peak labels
    axes[0][0].set_xlim(0, None)
    for ax in axes[-1]:
        ax.set_xlabel("Time since this GPU's first event (ms, with recording on)", fontsize=9, color=INK_2)
    for row in axes:
        row[0].set_ylabel("Live share of allocation (%)", fontsize=9, color=INK_2)

    fig.suptitle(f"Live memory in one forward pass: {meta['model']}, S={meta['S']}, k={meta['k']}, "
                 f"{meta['routing']} routing, {meta['capacity']} capacity",
                 x=0.012, y=0.985, ha="left", fontsize=13, color=INK)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=3, frameon=False,
               fontsize=10, labelcolor=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    out = folder / "live_memory.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
