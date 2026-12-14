#!/usr/bin/env python3
"""E1 chart: live vs. allocated memory per buffer, averaged over the 4 GPUs.

    module load python
    python moe_plot_e1.py

Reads the base Mixtral-8x7B trace and writes results/E1_mixtral-8x7b.png. Each bar's full length is
that buffer's allocation. The send regions aren't tracked by the trace, so they're drawn as reserved.
Small bookkeeping and scheduler buffers aren't included.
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

FOLDER = Path("traces/mixtral-8x7b_S1024_uniform_default_kmodel")
BUFFERS = (("staging", "Expert staging"), ("inbox", "Dispatch inbox"), ("combine", "Combine output"))
AVG, PEAK, NEVER = "#2a78d6", "#a9c9ef", "#e6e5e1"
SURFACE, INK, INK_2 = "#fcfcfb", "#0b0b0b", "#52514e"


def together(rows: list) -> tuple:
    """Peak and time-averaged MiB of the three buffers combined, averaged over GPUs.

    The average is over the whole step, as for each buffer, not just from first to last change.
    """
    peaks, means = [], []
    for r in rows:
        d = np.genfromtxt(FOLDER / f"rank{r['rank']}.csv", delimiter=",", names=True)
        total = (d["inbox_bytes"] + d["staging_bytes"] + d["combine_bytes"]) / 2**20
        peaks.append(total.max())
        means.append((total[:-1] * np.diff(d["time_us"])).sum() / float(r["step_us"]))
    return float(np.mean(peaks)), float(np.mean(means))


def main() -> None:
    rows = [r for r in csv.DictReader(open("results/mixtral-8x7b_timelines.csv")) if r["folder"] == FOLDER.name]
    assert len(rows) == 4 and all(r["problems"] == "0" and r["lost"] == "0" and r["bytes_match"] == "True" for r in rows)

    def mean(name):
        return float(np.mean([float(r[name]) for r in rows]))

    fig, ax = plt.subplots(figsize=(11, 4.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    labels, tracked_alloc = [], 0.0
    for y, (key, label) in enumerate(BUFFERS):
        alloc = mean(f"{key}_alloc_mib")
        peak = mean(f"{key}_peak_mib")
        avg = alloc * mean(f"{key}_avg_pct") / 100
        tracked_alloc += alloc
        ax.barh(y, avg, color=AVG, edgecolor=SURFACE, linewidth=1.5, height=0.62,
                label="Live on average" if y == 0 else None)
        ax.barh(y, peak - avg, left=avg, color=PEAK, edgecolor=SURFACE, linewidth=1.5, height=0.62,
                label="Extra at peak" if y == 0 else None)
        ax.barh(y, alloc - peak, left=peak, color=NEVER, edgecolor=SURFACE, linewidth=1.5, height=0.62,
                label="Never live" if y == 0 else None)
        ax.annotate(f"{alloc:.0f} MiB allocated, peak {peak:.1f}, average {avg:.1f}", (alloc, y), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9.5, color=INK)
        labels.append(label)
    region = mean("inbox_alloc_mib")
    y = len(BUFFERS)
    ax.barh(y, 2 * region, color=SURFACE, edgecolor=INK_2, linewidth=0.8, hatch="////", height=0.62,
            label="Reserved, not tracked")
    ax.annotate(f"{2 * region:.0f} MiB allocated, no code path writes here on one node", (2 * region, y), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=9.5, color=INK)
    labels.append("Send regions (2)")

    ax.set_yticks(range(len(labels)), labels, fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("MiB per GPU, averaged over 4 GPUs. Bookkeeping and scheduler buffers (0.47 MiB) not shown", fontsize=9, color=INK_2)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.tick_params(axis="y", colors=INK)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)

    peak_all, mean_all = together(rows)
    total = tracked_alloc + 2 * region
    fig.suptitle("E1: live vs. allocated memory, Mixtral-8x7B", x=0.012, y=0.975, ha="left", fontsize=13, color=INK)
    fig.text(0.012, 0.875, f"S=1024, k=2, uniform routing, default capacity. Live memory in total peaks at {peak_all:.1f} MiB "
             f"and averages {mean_all:.1f} MiB, of {total:.0f} MiB allocated.",
             fontsize=9.5, color=INK_2)
    fig.legend(loc="upper left", bbox_to_anchor=(0.005, 0.87), ncol=4, frameon=False, fontsize=10, labelcolor=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.81))
    out = Path("results/E1_mixtral-8x7b.png")
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    print(out, f"together peak {peak_all:.1f} avg {mean_all:.1f} of {total:.0f}")


if __name__ == "__main__":
    main()
