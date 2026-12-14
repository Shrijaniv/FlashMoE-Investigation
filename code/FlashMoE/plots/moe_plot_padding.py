#!/usr/bin/env python3
"""Explain FlashMoE's padded tiles in four charts, from the team's five-model scenario table. No GPU needed.

    module load python
    python moe_plot_padding.py [SCENARIO_CSV] [OUT_DIR]

Defaults: ../experiments/five-model-comparison/scenario_data.csv and ../experiments/five-model-comparison/results_all_models_files/charts/.
Writes:
  padded_tiles_A_slots.png       one (source GPU, expert) slot at several fill levels, labelled with model, E, k, EC, winner
  padded_tiles_B_qwen_k.png      Qwen3-30B as k doubles: real rows double, FlashMoE's computed rows and time barely move
  padded_tiles_C_fit.png         all models: FlashMoE time against the rows it computes (real + padding), with a fit
  padded_tiles_D_cost.png        base setting: time per real token row for both implementations; the shorter bar wins

Rows per slot use uniform routing: min(EC, S*k/E). Heavy-skew rows are left out of chart C, because skew piles tiles
onto one GPU and the uniform estimate doesn't hold there.
"""
import sys as _sys, pathlib as _pathlib  # make bench/, postprocess/, plots/ and the patched flashmoe/ importable
_FM = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_FM)] + [str(_FM / _d) for _d in ("bench", "postprocess", "plots")]
import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

REAL, PAD = "#2a78d6", "#d9d7d1"
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
FLASH, BASE, WIN_F, WIN_B = "#2a78d6", "#eb6834", "#1f6fc4", "#c4511f"
# Okabe-Ito colors (colorblind-safe) plus a distinct marker per model, so models stay apart in print and grayscale
MODEL_COLOR = {"mixtral-8x7b": "#0072B2", "mixtral-8x22b": "#D55E00", "moonlight-16b": "#009E73",
               "qwen3-30b": "#CC79A7", "qwen3-235b": "#E69F00"}
MODEL_MARKER = {"mixtral-8x7b": "o", "mixtral-8x22b": "s", "moonlight-16b": "^", "qwen3-30b": "D", "qwen3-235b": "v"}
SHAPES = {"mixtral-8x7b": (4096, 14336, 8), "mixtral-8x22b": (6144, 16384, 8), "moonlight-16b": (2048, 1408, 64),
          "qwen3-30b": (2048, 768, 128), "qwen3-235b": (4096, 1536, 128)}  # H, I, E
NAME = {"mixtral-8x7b": "Mixtral-8x7B", "mixtral-8x22b": "Mixtral-8x22B", "moonlight-16b": "Moonlight-16B",
        "qwen3-30b": "Qwen3-30B", "qwen3-235b": "Qwen3-235B"}
TILE, GPUS = 128, 4
FOOT = ("Data: experiments/five-model-comparison/scenario_data.csv (team12). Mixtral-8x7B is single-seed; "
        "the others are medians of 20 to 50 runs.")


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=INK_2, labelsize=9.5, length=0)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def heading(fig, title, note, s=1.0):
    """Title, note and footer; s scales sizes and offsets (s=1.6 gives 16 pt note text)."""
    h = fig.get_figheight()
    fig.text(0.015, 1 - 0.32 * s / h, title, fontsize=14 * s, color=INK, va="center")
    fig.text(0.015, 1 - 0.66 * s / h, note, fontsize=10 * s, color=INK_2, va="center")
    fig.text(0.015, 0.22 * s / h, FOOT, fontsize=7.5 * s, color=INK_2, va="center")


def load(path):
    out = []
    for r in csv.DictReader(open(path)):
        m = r["model"]
        if m not in SHAPES:
            continue
        H, I, E = SHAPES[m]
        S, k = int(float(r["tokens_per_gpu"])), int(float(r["routed_k"]))
        ec = S if r["capacity"].startswith("no") else math.ceil(S / E) * k
        per_slot = min(ec, S * k / E)
        tiles = GPUS * (E // GPUS) * math.ceil(per_slot / TILE)  # touched tiles per GPU
        out.append(dict(model=m, scenario=r["scenario"], routing=r["routing"], S=S, k=k, ec=ec, per_slot=per_slot,
                        tiles=tiles, computed=tiles * TILE * H * I / 1e9, real=S * k * H * I / 1e9,
                        flash=float(r["flash_ms"]), base=float(r["baseline_ms"])))
    return out


def ratio(data, model, scenario):
    d = next((x for x in data if x["model"] == model and x["scenario"] == scenario), None)
    return None if d is None else d["flash"] / d["base"]


def verdict(r):
    if r is None:
        return "no data", INK_2
    return (f"FlashMoE wins ({r:.2f}×)", WIN_F) if r < 1 else (f"baseline wins ({r:.2f}×)", WIN_B)


def chart_a(data, out):
    """One slot per fill level, labelled with model, E, k, EC and the winner (FlashMoE ÷ baseline time)."""
    slots = [  # rows, tiles, [(model, scenario, k)], E, EC
        (32, 1, [("qwen3-30b", "E5_half_top_k", 4)], 128, 32),
        (48, 1, [("moonlight-16b", "E5_half_top_k", 3)], 64, 48),
        (64, 1, [("qwen3-30b", "E1_base", 8), ("qwen3-235b", "E1_base", 8)], 128, 64),
        (96, 1, [("moonlight-16b", "E1_base", 6)], 64, 96),
        (128, 1, [("qwen3-30b", "E5_double_top_k", 16)], 128, 128),
        (256, 2, [("mixtral-8x7b", "E1_base", 2), ("mixtral-8x22b", "E1_base", 2)], 8, 256),
    ]
    n = len(slots)
    fig = plt.figure(figsize=(22, 12.5), facecolor=SURFACE)
    heading(fig, "FlashMoE rounds every slot up to whole 128-row tiles and computes every row of them",
            "Each bar is one (source GPU, expert) slot at S = 1,024 tokens per GPU, uniform routing, default capacity. "
            "Ratios are FlashMoE time ÷ baseline time.", s=1.6)
    # shared x layout: a gutter on the left for row names, then one column per slot
    xmin, xmax = -1.4, n * 1.2 - 0.25
    ax = fig.add_axes([0.03, 0.44, 0.95, 0.41])
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(0, 2.3)
    ax.axis("off")
    for i, (rows, cap, runs, E, ec) in enumerate(slots):
        x = i * 1.2
        for t in range(cap):
            real = max(0, min(TILE, rows - t * TILE))
            ax.add_patch(Rectangle((x, t), 0.8, real / TILE, facecolor=REAL, edgecolor="none"))
            ax.add_patch(Rectangle((x, t + real / TILE), 0.8, 1 - real / TILE, facecolor=PAD, edgecolor="none"))
            ax.add_patch(Rectangle((x, t), 0.8, 1, facecolor="none", edgecolor=INK, lw=1.2))
        ax.text(x + 0.4, cap + 0.06, f"{100 * rows / (cap * TILE):.0f}% real", ha="center", fontsize=17, color=INK)
    ax.text(-0.15, 0.5, "one 128-row\ntile", ha="right", va="center", fontsize=16, color=INK_2)
    ax.add_patch(Rectangle((-1.35, 2.1), 0.14, 0.12, facecolor=REAL))
    ax.text(-1.15, 2.16, "real tokens", va="center", fontsize=16, color=INK)
    ax.add_patch(Rectangle((-1.35, 1.88), 0.14, 0.12, facecolor=PAD))
    ax.text(-1.15, 1.94, "padding (still computed)", va="center", fontsize=16, color=INK)

    lab = fig.add_axes([0.03, 0.05, 0.95, 0.37])
    lab.set_xlim(xmin, xmax)
    lab.set_ylim(0, 1)
    lab.axis("off")
    rows_y = [("Rows per slot", 0.94), ("Model", 0.80), ("Experts (E)", 0.64), ("Top-k (k)", 0.55),
              ("Capacity (EC)", 0.46), ("Winner", 0.33)]
    for name, y in rows_y:
        lab.text(xmin + 0.05, y, name, ha="left", va="center", fontsize=16, color=INK_2, weight="bold")
    lab.plot([xmin, xmax], [0.875, 0.875], color=GRID, lw=0.8)
    for i, (rows, cap, runs, E, ec) in enumerate(slots):
        x = i * 1.2 + 0.4
        lab.text(x, 0.94, f"{rows}", ha="center", va="center", fontsize=18, color=INK, weight="bold")
        lab.text(x, 0.80, "\n".join(NAME[m] for m, _, _ in runs), ha="center", va="center", fontsize=16, color=INK,
                 linespacing=1.2)
        lab.text(x, 0.64, f"E = {E}", ha="center", va="center", fontsize=16, color=INK)
        lab.text(x, 0.55, f"k = {runs[0][2]}", ha="center", va="center", fontsize=16, color=INK)
        lab.text(x, 0.46, f"EC = {ec}", ha="center", va="center", fontsize=16, color=INK)
        for j, (m, scen, _) in enumerate(runs):
            text, color = verdict(ratio(data, m, scen))
            if len(runs) > 1:
                text = f"{NAME[m].split('-')[-1]}: " + text.replace(" wins", "")
            lab.text(x, 0.33 - j * 0.09, text, ha="center", va="center", fontsize=16, color=color)
    fig.savefig(out / "padded_tiles_A_slots.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def chart_b(data, out):
    q = sorted([d for d in data if d["model"] == "qwen3-30b" and d["S"] == 1024 and d["routing"] == "uniform"
                and d["ec"] == math.ceil(1024 / 128) * d["k"]], key=lambda d: d["k"])
    fig = plt.figure(figsize=(20, 9.6), facecolor=SURFACE)
    heading(fig, "Qwen3-30B: doubling k doubles the real rows, but FlashMoE's work and time barely move",
            "S = 1,024, E = 128. Every slot stays one 128-row tile from k = 4 to k = 16, so FlashMoE computes the same rows; "
            "the baseline computes only real tokens.", s=1.6)
    x = np.arange(len(q))
    axb = fig.add_axes([0.07, 0.24, 0.38, 0.58])
    style(axb); axb.tick_params(labelsize=16)
    axb.grid(axis="y", color=GRID, lw=0.8)
    axb.set_axisbelow(True)
    real_rows = [d["per_slot"] for d in q]
    comp_rows = [math.ceil(d["per_slot"] / TILE) * TILE for d in q]
    axb.bar(x, comp_rows, width=0.6, color=PAD, label="rows FlashMoE computes")
    axb.bar(x, real_rows, width=0.6, color=REAL, label="real rows")
    for xi, r, c in zip(x, real_rows, comp_rows):
        axb.text(xi, c + 3, f"{100 * r / c:.0f}% real", ha="center", fontsize=17, color=INK)
    axb.set_xticks(x, [f"k = {d['k']}\nEC = {d['ec']}" for d in q])
    axb.set_ylim(0, 150)
    axb.set_title("Rows per slot", loc="left", fontsize=19, color=INK, pad=8)
    axb.legend(frameon=False, fontsize=16, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=2)

    axt = fig.add_axes([0.57, 0.24, 0.38, 0.58])
    style(axt); axt.tick_params(labelsize=16)
    axt.grid(axis="y", color=GRID, lw=0.8)
    axt.set_axisbelow(True)
    axt.plot(x, [d["flash"] for d in q], color=FLASH, marker="o", lw=2.4, label="FlashMoE")
    axt.plot(x, [d["base"] for d in q], color=BASE, marker="o", lw=2.4, label="Baseline")
    for xi, d in zip(x, q):
        hi = d["flash"] >= d["base"]
        axt.text(xi, d["flash"] + (0.14 if hi else -0.32), f"{d['flash']:.2f}", ha="center", fontsize=16, color=FLASH)
        axt.text(xi, d["base"] + (-0.32 if hi else 0.14), f"{d['base']:.2f}", ha="center", fontsize=16, color=BASE)
    # winner goes in the tick label, coloured by who wins, so it never overlaps the lines
    verdicts = [verdict(d["flash"] / d["base"]) for d in q]
    axt.set_xticks(x, [f"k = {d['k']}\n" + t.replace(" (", "\n(") for d, (t, _) in zip(q, verdicts)])
    for lbl, (_, color) in zip(axt.get_xticklabels(), verdicts):
        lbl.set_color(color)
    axt.set_xlim(-0.45, len(q) - 0.55)
    axt.set_ylim(0, 4.3)
    axt.set_title("Time per forward (ms)", loc="left", fontsize=19, color=INK, pad=8)
    axt.legend(frameon=False, fontsize=16, loc="upper left")
    fig.savefig(out / "padded_tiles_B_qwen_k.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def chart_c(data, out):
    pts = [d for d in data if d["routing"] != "heavy"]
    xs = np.array([d["computed"] for d in pts])
    ys = np.array([d["flash"] for d in pts])
    A = np.vstack([xs, np.ones_like(xs)]).T
    (c1, c0), *_ = np.linalg.lstsq(A, ys, rcond=None)
    r2 = 1 - ((ys - A @ np.array([c1, c0])) ** 2).sum() / ((ys - ys.mean()) ** 2).sum()
    fig = plt.figure(figsize=(11, 6.6), facecolor=SURFACE)
    heading(fig, "All five models: FlashMoE's time follows the rows it computes, padding included",
            f"Each point is one setting. Fit: time ≈ {c0:.1f} ms + {c1 * 1000:.0f} µs × computed work "
            f"(R² = {r2:.2f}, {len(pts)} settings). Heavy skew is left out.")
    ax = fig.add_axes([0.08, 0.13, 0.88, 0.7])
    style(ax)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for m in SHAPES:
        sel = [d for d in pts if d["model"] == m]
        ax.scatter([d["computed"] for d in sel], [d["flash"] for d in sel], s=70, color=MODEL_COLOR[m],
                   marker=MODEL_MARKER[m], label=NAME[m], zorder=3, edgecolor="white", lw=0.8, alpha=0.9)
    gx = np.linspace(0, xs.max() * 1.03, 50)
    ax.plot(gx, c1 * gx + c0, color=INK_2, lw=1.5, ls="--", zorder=2, label="Fit")
    ax.set_xlabel("Work FlashMoE computes per GPU: touched tiles × 128 rows × H × I (billions)", fontsize=10, color=INK_2)
    ax.set_ylabel("FlashMoE time per forward (ms)", fontsize=10, color=INK_2)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    fig.savefig(out / "padded_tiles_C_fit.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return c0, c1, r2


def chart_d(data, out):
    base = {d["model"]: d for d in data if d["scenario"] == "E1_base"}
    order = [m for m in ("mixtral-8x22b", "mixtral-8x7b", "qwen3-235b", "moonlight-16b", "qwen3-30b") if m in base]
    ref = np.median([base[m]["base"] / base[m]["real"] for m in ("mixtral-8x7b", "mixtral-8x22b") if m in base])
    flash_cost = [base[m]["flash"] / base[m]["real"] / ref for m in order]
    base_cost = [base[m]["base"] / base[m]["real"] / ref for m in order]
    fig = plt.figure(figsize=(11.5, 6.2), facecolor=SURFACE)
    heading(fig, "Base setting: cost per real token row decides the winner (shorter bar wins)",
            "Time ÷ (real tokens × expert size), scaled so the baseline on Mixtral = 1. FlashMoE's bar grows with padding; "
            "the baseline's grows as experts get smaller.")
    ax = fig.add_axes([0.2, 0.13, 0.77, 0.7])
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    y = np.arange(len(order))
    ax.barh(y + 0.19, flash_cost, height=0.36, color=FLASH, label="FlashMoE")
    ax.barh(y - 0.19, base_cost, height=0.36, color=BASE, label="Non-fused baseline")
    for yi, m in zip(y, order):
        pad = base[m]["computed"] / base[m]["real"]
        ax.text(flash_cost[yi] + 0.1, yi + 0.19, f"{flash_cost[yi]:.2f} · " +
                (f"{pad:.1f}× rows computed per real row" if pad > 1.01 else "no padding"),
                va="center", fontsize=9, color=FLASH)
        text, color = verdict(base[m]["flash"] / base[m]["base"])
        ax.text(base_cost[yi] + 0.1, yi - 0.19, f"{base_cost[yi]:.2f} · {text}", va="center", fontsize=9, color=color)
    ax.set_yticks(y, [f"{NAME[m]}\nE = {SHAPES[m][2]}, k = {base[m]['k']}, EC = {base[m]['ec']}" for m in order])
    ax.set_xlim(0, max(flash_cost + base_cost) * 1.75)
    ax.set_xlabel("Time per real token row, relative to the baseline on Mixtral (= 1)", fontsize=10, color=INK_2)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right")
    fig.savefig(out / "padded_tiles_D_cost.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    here = Path(__file__).resolve().parents[1]
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "experiments/five-model-comparison/scenario_data.csv"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else here.parent / "experiments/five-model-comparison/results_all_models_files/charts"
    out.mkdir(parents=True, exist_ok=True)
    data = load(src)
    chart_a(data, out)
    chart_b(data, out)
    c0, c1, r2 = chart_c(data, out)
    chart_d(data, out)
    print(f"fit {c0:.2f} ms + {c1 * 1000:.1f} us/unit, R^2 {r2:.3f} -> {out}/padded_tiles_[A-D]_*.png")


if __name__ == "__main__":
    main()
