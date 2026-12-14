#!/usr/bin/env python3
"""FlashMoE vs. the non-fused baseline, per configuration. No GPU needed.

    module load python
    cd ../report_mixtral-7B_files && python ../FlashMoE/moe_plot_baseline.py

Reads results/E2, E3, E5 and results/baseline_mixtral-8x7b.csv, and writes results/baseline_comparison.png.
Default-capacity baselines use CUDA-graph time, as FlashMoE does. No-drop baselines can't be captured,
so they use eager time.
"""
import sys as _sys, pathlib as _pathlib  # make bench/, postprocess/, plots/ and the patched flashmoe/ importable
_FM = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_FM)] + [str(_FM / _d) for _d in ("bench", "postprocess", "plots")]
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE = "#2a78d6", "#eb6834"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
GROUPS = (("Tokens per GPU, E2", "E2", [("512", "2", "uniform", "default", "S=512"), ("1024", "2", "uniform", "default", "S=1024"),
                                        ("2048", "2", "uniform", "default", "S=2048"), ("4096", "2", "uniform", "default", "S=4096")]),
          ("Top-k, E5", "E5", [("1024", "1", "uniform", "default", "k=1"), ("1024", "4", "uniform", "default", "k=4")]),
          ("Default capacity, E3", "E3", [("1024", "2", r, "default", r.capitalize()) for r in ("uniform", "mild", "heavy")]),
          ("No-drop capacity, E3", "E3", [("1024", "2", r, "nodrop", r.capitalize()) for r in ("uniform", "mild", "heavy")]))


def rows(path: str) -> dict:
    out = {}
    for r in csv.DictReader(open(path)):
        out.setdefault((r["S"], r["k"], r["routing"], r["capacity"]), []).append(r)
    return out


def mean(group: list, *names) -> float:
    return float(np.mean([float(next(r[n] for n in names if r.get(n))) for r in group]))


def main() -> None:
    base = rows("results/baseline_mixtral-8x7b.csv")
    fig, ax = plt.subplots(figsize=(11, 7.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    y, ticks, labels, first = 0.0, [], [], True
    for title, exp, configs in GROUPS:
        flash = rows(f"results/{exp}_mixtral-8x7b.csv")
        ax.text(-0.012, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=10.5,
                color=INK, fontweight="bold")
        y += 0.9
        for s, k, routing, capacity, name in configs:
            f = mean(flash[s, k, routing, capacity], "time_ms")
            b = mean(base[s, k, routing, capacity], "time_graph_ms", "time_eager_ms")
            ax.barh(y - 0.2, f, height=0.36, color=BLUE, label="FlashMoE" if first else None, zorder=3)
            ax.barh(y + 0.2, b, height=0.36, color=ORANGE, label="Non-fused baseline" if first else None, zorder=3)
            ax.annotate(f"{f:.2f} ms", (f, y - 0.2), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9.5, color=INK)
            ax.annotate(f"{b:.2f} ms ({f / b:.2f}× faster)", (b, y + 0.2), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9.5, color=INK)
            ticks.append(y)
            labels.append(name)
            first = False
            y += 1
        y += 0.4
    ax.set_yticks(ticks, labels, fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, 30)
    ax.set_xlabel("Time per forward (ms), router not included. No-drop baselines are eager time, the rest CUDA-graph time",
                  fontsize=9.5, color=INK_2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, labelsize=10, length=0)
    ax.tick_params(axis="y", colors=INK)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.text(0.012, 0.965, "The non-fused baseline beat FlashMoE in every configuration", fontsize=14, color=INK, va="center")
    fig.text(0.012, 0.93, "Mixtral-8x7B shapes, one MoE layer, 1 node with 4 A100s (40 GB). One run of each configuration.",
             fontsize=10, color=INK_2, va="center")
    fig.legend(loc="upper left", bbox_to_anchor=(0.005, 0.915), ncol=2, frameon=False, fontsize=10, labelcolor=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.875))
    fig.savefig("results/baseline_comparison.png", dpi=170, facecolor=SURFACE)
    print("results/baseline_comparison.png")


if __name__ == "__main__":
    main()
