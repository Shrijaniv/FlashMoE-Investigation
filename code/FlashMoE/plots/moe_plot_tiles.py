#!/usr/bin/env python3
"""Adaptive-tile results and what still limits FlashMoE, as charts for RESULTS_ALL_MODELS.md. No GPU needed.

    module load python
    python moe_plot_tiles.py [OUT_DIR]

Reads results/tile_<model>.csv (run_tile_sweep.sh), results/baseline_mixtral-*_rep.csv, and the team's
scenario table for baseline times. Writes to ../results_all_models_files/charts/ by default:
  tiles_A_floor.png     FlashMoE time against rows computed per slot, with a straight-line fit and the baseline
  tiles_B_ratio.png     FlashMoE ÷ baseline before (128-row tiles) and after (tile = EC)
  why_C_limits.png      what still limits FlashMoE: Mixtral's GEMM speed, Qwen3-235B's weight re-reads
"""
import sys as _sys, pathlib as _pathlib  # make bench/, postprocess/, plots/ and the patched flashmoe/ importable
_FM = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_FM)] + [str(_FM / _d) for _d in ("bench", "postprocess", "plots")]
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from moe_plot_padding import SURFACE, INK, INK_2, GRID, FLASH, BASE, WIN_F, WIN_B, MODEL_COLOR, NAME, SHAPES, style

HERE = Path(__file__).resolve().parents[1]
SCEN = HERE.parent / "experiments/five-model-comparison/scenario_data.csv"
GPUS = 4
HBM = 1.555e12  # A100 40 GB HBM2 bytes/s
PEAK_TFLOPS = 312  # A100 dense bf16
SETTING = {("1024", "8"): "base", ("1024", "4"): "half top-k", ("512", "8"): "512 tokens", ("1024", "16"): "double top-k"}
SCEN_KEY = {"base": "E1_base", "half top-k": "E5_half_top_k", "512 tokens": "E2_512_tokens", "double top-k": "E5_double_top_k"}
MODELS = ("qwen3-30b", "qwen3-235b")
plt.rcParams.update({"font.size": 14})


def foot(fig, text):
    fig.text(0.015, 0.02, text, fontsize=10.5, color=INK_2, va="bottom")


def heading(fig, title, note):
    fig.text(0.015, 0.965, title, fontsize=19, color=INK, va="top")
    fig.text(0.015, 0.905, note, fontsize=13.5, color=INK_2, va="top")


def tile_runs(model):
    """{(setting, tile_rows): median ms} for single-tile-per-slot runs, plus the split-slot runs separately."""
    g = defaultdict(list)
    for r in csv.DictReader(open(HERE / f"results/tile_{model}.csv")):
        s = SETTING.get((r["S"], r["k"]))
        if s:
            g[(s, int(r["EC"]), int(r["roundEC"]), r["tile"])].append(float(r["time_ms"]))
    single, split = {}, {}
    for (s, ec, round_ec, tile), v in g.items():
        rows = round_ec if tile == "default" else int(tile)  # tile height = rows computed per tile
        (single if rows >= ec else split)[(s, rows)] = st.median(v)
    return single, split


def baselines(model):
    out = {}
    for r in csv.DictReader(open(SCEN)):
        if r["model"] == model:
            for s, key in SCEN_KEY.items():
                if r["scenario"] == key:
                    out[s] = float(r["baseline_ms"])
    return out


def fit(single):
    x = np.array([rows for (_, rows) in single])
    y = np.array(list(single.values()))
    b, a = np.polyfit(x, y, 1)
    return a, b


def chart_floor(out):
    fig, axes = plt.subplots(1, 2, figsize=(17, 7.6), facecolor=SURFACE)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.78, bottom=0.17, wspace=0.18)
    heading(fig, "FlashMoE's time = a fixed floor + a cost per row it computes; smaller tiles only cut the second part",
            "Each point is one setting at one tile height, with every slot fitting in one tile. "
            "Dashed lines: the baseline for that setting. FlashMoE wins below its line.")
    marker = {"base": "o", "half top-k": "D", "512 tokens": "^", "double top-k": "s"}
    for ax, model in zip(axes, MODELS):
        style(ax)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        single, _ = tile_runs(model)
        base = baselines(model)
        a, b = fit(single)
        xs = np.linspace(0, 136, 50)
        ax.plot(xs, a + b * xs, color=MODEL_COLOR[model], lw=2, alpha=0.6, zorder=1)
        ax.axhline(a, color=INK_2, lw=1, ls=":", zorder=1)
        ax.text(2, a - 0.02 * a, f"floor ≈ {a:.2f} ms", va="top", fontsize=13, color=INK_2)
        for (s, rows), ms in sorted(single.items()):
            dx = {"512 tokens": 2.5, "half top-k": -2.5}.get(s, 0)  # these two overlap otherwise
            ax.scatter(rows + dx, ms, s=110, marker=marker[s], color=MODEL_COLOR[model], edgecolor="white", lw=1, zorder=3,
                       label=s)
        shown = sorted({s for (s, _) in single})
        groups = []  # settings whose baselines are within 0.05 ms share one line and one label
        for s in sorted((s for s in shown if s in base), key=lambda s: base[s]):
            if groups and abs(base[s] - base[groups[-1][0]]) < 0.05:
                groups[-1].append(s)
            else:
                groups.append([s])
        for g in groups:
            v = base[g[0]]
            ax.axhline(v, color=BASE, lw=1.4, ls="--", zorder=0)
            ax.text(135, v, f"baseline, {' / '.join(g)}: {v:.2f}", ha="right", va="bottom", fontsize=12, color=BASE)
        ax.set_xlim(0, 138)
        ax.set_xticks([0, 32, 64, 96, 128])
        top = max(max(single.values()), max(base[s] for s in shown if s in base))
        ax.set_ylim(0, top * 1.15)
        ax.set_xlabel("Rows FlashMoE computes per slot (tile height)", fontsize=14, color=INK_2)
        ax.set_ylabel("FlashMoE time per forward (ms)", fontsize=14, color=INK_2)
        ax.set_title(f"{NAME[model]}: {a:.2f} ms + {b * 1000:.1f} µs per row", loc="left", fontsize=16, color=INK,
                     pad=10)
        h, l = ax.get_legend_handles_labels()
        uniq = dict(zip(l, h))
        ax.legend(uniq.values(), uniq.keys(), frameon=False, fontsize=12.5, loc="lower right")
    foot(fig, "Data: FlashMoE/results/tile_qwen3-30b.csv (10 seeds × 4 GPUs) and tile_qwen3-235b.csv (5 × 4), medians; "
              "baseline from scenario_data.csv. 2026-12-06, one node, 4× A100 40 GB.")
    fig.savefig(out / "tiles_A_floor.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def chart_ratio(out):
    rows = []
    for model in MODELS:
        single, _ = tile_runs(model)
        base = baselines(model)
        for s in ("half top-k", "512 tokens", "base"):
            before = single.get((s, 128))
            after = min((ms for (ss, r), ms in single.items() if ss == s and r < 128), default=None)
            if before and after and s in base:
                tile = min(r for (ss, r), ms in single.items() if ss == s and ms == after)
                rows.append((model, s, before / base[s], after / base[s], tile))
    fig, ax = plt.subplots(figsize=(14, 7.2), facecolor=SURFACE)
    fig.subplots_adjust(left=0.27, right=0.96, top=0.8, bottom=0.17)
    heading(fig, "Matching the tile to the slot turns Qwen3-30B's losses into wins and narrows Qwen3-235B's",
            "FlashMoE time ÷ baseline time, below 1 means FlashMoE wins. Grey: 128-row tiles (today). Colour: tile = EC.")
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    y = np.arange(len(rows))[::-1]
    for yi, (model, s, before, after, tile) in zip(y, rows):
        c = MODEL_COLOR[model]
        ax.plot([before, after], [yi, yi], color=GRID, lw=5, solid_capstyle="round", zorder=1)
        ax.scatter(before, yi, s=140, color="#a9a7a1", zorder=2)
        ax.scatter(after, yi, s=160, color=c, zorder=3)
        ax.annotate("", xy=(after + (0.03 if after < before else -0.03), yi), xytext=(before, yi),
                    arrowprops=dict(arrowstyle="->", color=c, lw=1.6), zorder=2)
        ax.text(before + 0.04, yi + 0.18, f"{before:.2f}", fontsize=12.5, color=INK_2, ha="left")
        verdict = "FlashMoE wins" if after < 1 else "baseline wins"
        ax.text(after - 0.04, yi + 0.18, f"{after:.2f} ({tile}-row tiles) · {verdict}", fontsize=12.5,
                color=WIN_F if after < 1 else WIN_B, ha="right")
    ax.axvline(1, color=INK, lw=1.2)
    ax.text(1.005, y.max() + 0.6, "tie", fontsize=12, color=INK, va="bottom")
    ax.set_yticks(y, [f"{NAME[m]}, {s}" for m, s, *_ in rows], fontsize=14)
    ax.set_xlim(0.45, 2.45)
    ax.set_ylim(-0.6, y.max() + 1.1)
    ax.set_xlabel("FlashMoE ÷ baseline", fontsize=14, color=INK_2)
    foot(fig, "Data: FlashMoE/results/tile_*.csv (FlashMoE, 2026-12-06) and scenario_data.csv (baseline). "
              "Rows: Qwen3-30B at 10 seeds, Qwen3-235B at 5; medians over 4 GPUs.")
    fig.savefig(out / "tiles_B_ratio.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def mixtral_rates():
    """(model, cuBLAS TFLOPS alone, FlashMoE effective TFLOPS, baseline ms, GEMM ms) at S=1024, k=2."""
    out = []
    scen = {r["model"]: r for r in csv.DictReader(open(SCEN)) if r["scenario"] == "E1_base"}
    for model in ("mixtral-8x7b", "mixtral-8x22b"):
        H, I, E = SHAPES[model]
        rows = [r for r in csv.DictReader(open(HERE / f"results/baseline_{model}_rep.csv"))
                if r["S"] == "1024" and r["k"] == "2" and r["routing"] == "uniform" and r["capacity"] == "default"]
        cublas = st.median(float(r["gemm_tflops"]) for r in rows)
        gemm_ms = st.median(float(r["gemm_alone_ms"]) for r in rows)
        flops = 1024 * 2 * 3 * H * I * 2  # tokens × k rows, three H×I matmuls (gate, up, down), 2 flops per MAC
        flash_ms = float(scen[model]["flash_ms"])
        out.append((model, cublas, flops / flash_ms / 1e9, float(scen[model]["baseline_ms"]), gemm_ms, flash_ms))
    return out


def chart_limits(out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(18, 8), facecolor=SURFACE, gridspec_kw={"width_ratios": [1, 1.15]})
    fig.subplots_adjust(left=0.06, right=0.98, top=0.76, bottom=0.2, wspace=0.28)
    heading(fig, "Why Mixtral and Qwen3-235B still lose: two different limits, neither of them padding",
            "Left: Mixtral's slots are already full, but FlashMoE's tile matrix multiplies run at about half cuBLAS's speed. "
            "Right: FlashMoE reads each expert's\nweights once per source GPU (4× on 4 GPUs), the baseline once; "
            "with large experts that floor sits above the baseline's whole forward pass.")
    # left: GEMM throughput
    style(a1)
    a1.grid(axis="y", color=GRID, lw=0.8)
    a1.set_axisbelow(True)
    rates = mixtral_rates()
    x = np.arange(len(rates))
    w = 0.34
    for i, (model, cublas, flash, base_ms, gemm_ms, flash_ms) in enumerate(rates):
        a1.bar(i - w / 2, cublas, w, color=BASE, label="baseline: cuBLAS GEMMs alone" if i == 0 else None)
        a1.bar(i + w / 2, flash, w, color=FLASH, label="FlashMoE: whole forward, effective" if i == 0 else None)
        a1.text(i - w / 2, cublas + 5, f"{cublas:.0f}", ha="center", fontsize=14, color=BASE)
        a1.text(i + w / 2, flash + 5, f"{flash:.0f}", ha="center", fontsize=14, color=FLASH)
    a1.axhline(PEAK_TFLOPS, color=INK_2, lw=1, ls=":")
    a1.text(-0.45, PEAK_TFLOPS + 4, f"A100 bf16 peak {PEAK_TFLOPS}", fontsize=12.5, color=INK_2)
    a1.set_xticks(x, [f"{NAME[m]}\nGEMMs = {100 * g / b:.0f}% of baseline time\nbest case at cuBLAS speed: {g / b:.2f}×"
                      for m, _, _, b, g, _ in rates], fontsize=13)
    for lbl in a1.get_xticklabels():
        lbl.set_linespacing(1.4)
    a1.set_ylim(0, 345)
    a1.set_ylabel("Expert GEMM throughput (TFLOPS)", fontsize=14, color=INK_2)
    a1.set_title("Mixtral (S = 1024, k = 2): FlashMoE's GEMMs are slower", loc="left", fontsize=16, color=INK, pad=10)
    a1.legend(frameon=False, fontsize=12.5, loc="upper right", bbox_to_anchor=(1.0, 0.93))

    # right: floor vs baseline, with the weight re-read estimate inside the floor
    style(a2)
    a2.grid(axis="x", color=GRID, lw=0.8)
    a2.set_axisbelow(True)
    yl = []
    yi = 0
    for model in MODELS:
        H, I, E = SHAPES[model]
        single, _ = tile_runs(model)
        a, b = fit(single)
        base = baselines(model)
        local_bytes = (E // GPUS) * 3 * H * I * 2
        reread_ms = GPUS * local_bytes / HBM * 1e3
        once_ms = local_bytes / HBM * 1e3
        y = len(MODELS) - 1 - yi
        a2.barh(y, a, height=0.5, color=MODEL_COLOR[model], alpha=0.35)
        a2.barh(y, reread_ms, height=0.5, color=MODEL_COLOR[model],
                label="weight reads, once per source GPU (estimate)" if yi == 0 else None)
        a2.barh(y - 0.36, once_ms, height=0.16, color=INK_2,
                label="the same weights read once (baseline)" if yi == 0 else None)
        reads = f"{GPUS} × {local_bytes / 1e9:.2f} GB = {reread_ms:.1f} ms"
        if reread_ms > 1.5:
            a2.text(a + 0.06, y + 0.02, f"floor {a:.2f} ms", va="center", fontsize=13.5, color=INK)
            a2.text(reread_ms / 2, y, reads.replace(" = ", "\n= "), ha="center", va="center", fontsize=12,
                    color="white", weight="bold")
        else:  # bar too short for text inside
            a2.text(a + 0.06, y + 0.02, f"floor {a:.2f} ms\nweight reads {reads}", va="center", fontsize=13,
                    color=INK, linespacing=1.35)
        for s, mk in (("half top-k", "D"), ("base", "o")):
            if s in base:
                a2.scatter(base[s], y + 0.36, marker=mk, s=110, color=BASE, zorder=3,
                           label=f"baseline, {s}" if yi == 0 else None)
                a2.text(base[s], y + 0.5, f"{base[s]:.2f}", ha="center", fontsize=12, color=BASE)
        yl.append((y, NAME[model]))
        yi += 1
    a2.set_yticks([y for y, _ in yl], [n for _, n in yl], fontsize=15)
    a2.set_ylim(-0.75, len(MODELS) - 0.2)
    a2.set_xlim(0, 5.6)
    a2.set_xlabel("ms per forward", fontsize=14, color=INK_2)
    a2.set_title("Qwen3: FlashMoE's floor vs the baseline", loc="left", fontsize=16, color=INK, pad=10)
    a2.legend(frameon=False, fontsize=12, loc="upper left", bbox_to_anchor=(0.0, -0.11), ncol=2)
    foot(fig, "Left: baseline_mixtral-*_rep.csv (gemm_tflops, 50 repeats) and scenario_data.csv; FlashMoE rate = "
              "3 × S·k × H × I × 2 flops ÷ its whole forward time, so it includes non-GEMM work. Right: floor = intercept "
              "of the fits in tiles_A_floor.png;\nweight reads = local experts × 3 × H × I × 2 bytes at 1.555 TB/s (A100 40 GB), "
              "an estimate that ignores L2 reuse.")
    fig.savefig(out / "why_C_limits.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "experiments/five-model-comparison/results_all_models_files/charts"
    out.mkdir(parents=True, exist_ok=True)
    for model in MODELS:
        single, split = tile_runs(model)
        a, b = fit(single)
        print(f"{model}: {a:.3f} ms + {b * 1000:.2f} us/row; split-slot runs {split}")
    for m in mixtral_rates():
        print("mixtral", m)
    chart_floor(out)
    chart_ratio(out)
    chart_limits(out)
    print(f"-> {out}/tiles_A_floor.png, tiles_B_ratio.png, why_C_limits.png")


if __name__ == "__main__":
    main()
