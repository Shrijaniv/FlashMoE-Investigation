#!/usr/bin/env python3
"""Token flow and small-buffer charts for one trace folder.

    module load python
    python moe_plot_flow.py traces/mixtral-8x7b_S1024_uniform_default_kmodel

Writes three charts to the folder:
  token_flow.png      tokens from source GPU to expert and back, with drops
  token_timeline.png  each 128-row tile's path through time, one panel per GPU
  extra_buffers.png   task queues over time, small buffers, capacity padding per slot

The trace records tiles, not single tokens, so a tile is the finest unit shown. Every timeline panel
uses that GPU's own clock, because GPU clocks aren't synchronized.
"""
import sys as _sys, pathlib as _pathlib  # make bench/, postprocess/, plots/ and the patched flashmoe/ importable
_FM = _pathlib.Path(__file__).resolve().parents[1]
_sys.path[:0] = [str(_FM)] + [str(_FM / _d) for _d in ("bench", "postprocess", "plots")]
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath

import moe_buffers as B
import moe_timeline as T

SURFACE, INK, INK_2, GRID, WAIT = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#d6d5cf"
# colored by the buffer each stage drains, as in moe_plot.py: inbox, staging, combine
STAGES = ((T.GEMM0, "GEMM0 (drains inbox)", "#2a78d6"), (T.GEMM1, "GEMM1 (drains staging)", "#eb6834"),
          (T.COMBINE, "Combine (drains combine output)", "#1baf7a"))
STAGE_COLOR = {no: color for no, _, color in STAGES}
SOURCE_COLORS = ("#eda100", "#e87ba4", "#008300", "#6250d6")  # other hues, so a GPU never reads as a stage


def load(folder: Path) -> list:
    return [T.load(str(p)) for p in sorted(folder.glob("rank*.npz"), key=lambda p: int(p.stem[4:]))]


def routing(traces: list) -> np.ndarray:
    """Rows held per slot, as [source GPU, expert], from each owner's arrival events."""
    m = traces[0]["meta"]
    nlx = m["E"] // m["world"]
    rows = np.zeros((m["world"], m["E"]), dtype=int)
    for rank, tr in enumerate(traces):
        for tag in tr["tags"][tr["events"]["event_no"] == T.INBOX_ARRIVE].astype(int):
            rows[tag[1], rank * nlx + tag[0]] = tag[2]
    return rows


def style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def ribbon(ax, x0, y0, x1, y1, width, color) -> None:
    mid = (x0 + x1) / 2
    verts = [(x0, y0), (mid, y0), (mid, y1), (x1, y1), (x1, y1 + width), (mid, y1 + width), (mid, y0 + width),
             (x0, y0 + width), (x0, y0)]
    codes = [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4, MPath.LINETO, MPath.CURVE4, MPath.CURVE4,
             MPath.CURVE4, MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=color, edgecolor="none", alpha=0.5))


def flow_chart(traces: list, folder: Path) -> Path:
    m = traces[0]["meta"]
    rows = routing(traces)
    world, experts = rows.shape
    nlx = experts // world
    assigned = m["S"] * m["k"]
    dropped = assigned - rows.sum(axis=1)
    node, gap = 26, 150
    xs = (0, 1000, 1000 + node + 974)  # source, expert, return

    fig, ax = plt.subplots(figsize=(13, 7.6), facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ax.axis("off")

    # node positions, all in token units so widths compare across columns
    source_y = np.arange(world) * (assigned + gap)
    expert_y, y = [], 0.0
    for e in range(experts):
        expert_y.append(y)
        y += rows[:, e].sum() + (gap * 1.6 if (e + 1) % nlx == 0 else gap * 0.35)
    expert_bottom = y
    return_y = source_y.copy().astype(float)
    drop_y = expert_bottom + 60

    in_expert = list(expert_y)
    drop_cursor = drop_y
    for s in range(world):
        cursor = source_y[s]
        back = return_y[s]
        for e in range(experts):
            r = rows[s, e]
            ribbon(ax, xs[0] + node, cursor, xs[1], in_expert[e], r, SOURCE_COLORS[s])
            ribbon(ax, xs[1] + node, in_expert[e], xs[2], back, r, SOURCE_COLORS[s])
            cursor += r
            back += r
            in_expert[e] += r
        ribbon(ax, xs[0] + node, cursor, xs[1], drop_cursor, dropped[s], SOURCE_COLORS[s])
        ax.add_patch(Rectangle((xs[0], source_y[s]), node, assigned, color=SOURCE_COLORS[s]))
        ax.add_patch(Rectangle((xs[2], return_y[s]), node, rows[s].sum(), color=SOURCE_COLORS[s]))
        ax.text(xs[0] - 14, source_y[s] + assigned / 2, f"GPU {s}\n{m['S']:,} tokens\n{assigned:,} assignments",
                ha="right", va="center", fontsize=10, color=INK)
        ax.text(xs[2] + node + 14, return_y[s] + rows[s].sum() / 2, f"GPU {s}\n{rows[s].sum():,} expert results\n"
                f"combined into {m['S']:,} outputs", ha="left", va="center", fontsize=10, color=INK)
        drop_cursor += dropped[s]
    for e in range(experts):
        ax.add_patch(Rectangle((xs[1], expert_y[e]), node, rows[:, e].sum(), color=INK_2))
        ax.text(xs[1] + node / 2, expert_y[e] + rows[:, e].sum() / 2, f"Expert {e} (GPU {e // nlx})\n{rows[:, e].sum():,}",
                ha="center", va="center", fontsize=9, color=INK,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=SURFACE, edgecolor=GRID, linewidth=0.8))
    ax.add_patch(Rectangle((xs[1], drop_y), node, dropped.sum(), color=INK))
    ax.text(xs[1] + node + 14, drop_y + dropped.sum() / 2,
            f"Dropped over capacity: {dropped.sum()} of {world * assigned:,} ({100 * dropped.sum() / (world * assigned):.2f}%)",
            ha="left", va="center", fontsize=10, color=INK)

    top = -330
    for x, text in ((xs[0] + node / 2, "Router picks k=2 experts"), ((xs[0] + xs[1]) / 2 + 60, "Dispatch"),
                    (xs[1] + node / 2, "GEMM0, GEMM1"), ((xs[1] + xs[2]) / 2 + 60, "Results return"),
                    (xs[2] + node / 2, "Combine")):
        ax.text(x, top, text, ha="center", va="center", fontsize=11, color=INK_2)
    ax.set_xlim(-520, xs[2] + 560)
    ax.set_ylim(drop_y + dropped.sum() + 120, top - 1050)
    ax.text(-520, top - 950, "How tokens moved through one MoE layer", fontsize=14, color=INK, va="center")
    ax.text(-520, top - 520, f"{m['model']}, one forward pass, {m['routing']} routing, EC={m['EC']}. Ribbon width is tokens, "
            "color is the GPU the token started on. Counts come from kernel events.", fontsize=10, color=INK_2, va="center")
    out = folder / "token_flow.png"
    fig.savefig(out, dpi=170, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out


def tile_paths(trace: dict) -> tuple:
    """Return expert-side and return-side tile lifetimes in ms from this GPU's first event."""
    e, g, m = trace["events"], trace["tags"].astype(np.int64), trace["meta"]
    t0 = int(e[e["event_no"] == T.BLOCK]["start_ns"].min())
    nlx, tiles_m = m["E"] // m["world"], m["roundEC"] // m["bM"]
    ms = lambda ns: (int(ns) - t0) / 1e6

    arrival = {}
    for ev, tag in zip(e[e["event_no"] == T.INBOX_ARRIVE], g[e["event_no"] == T.INBOX_ARRIVE]):
        arrival[int(tag[1]) * nlx + int(tag[0])] = ms(ev["start_ns"])

    def spans(no, key):
        out = defaultdict(list)
        mask = e["event_no"] == no
        for ev, tag in zip(e[mask], g[mask]):
            out[key(tag)].append((ms(ev["start_ns"]), ms(ev["end_ns"]) if ev["end_ns"] else ms(ev["start_ns"])))
        return {k: (min(a for a, _ in v), max(b for _, b in v)) for k, v in out.items()}

    gemm0, gemm1 = spans(T.GEMM0, lambda t: int(t[0])), spans(T.GEMM1, lambda t: int(t[0]))
    expert_side = sorted(((arrival[k // tiles_m], gemm0[k], gemm1[k]) for k in gemm0), key=lambda r: (r[1][0], r[0]))
    tile = lambda t: (int(t[0]), int(t[1]))
    came, combined = spans(T.COMBINE_ARRIVE, tile), spans(T.COMBINE, tile)
    return_side = sorted(((came[k][0], combined[k]) for k in combined), key=lambda r: r[1][0])
    return expert_side, return_side


def timeline_chart(traces: list, folder: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.4), sharex=True, facecolor=SURFACE)
    end = 0.0
    for ax, trace in zip(axes.flat, traces):
        expert_side, return_side = tile_paths(trace)
        for y, (arrived, g0, g1) in enumerate(expert_side):
            ax.barh(y, g1[1] - arrived, left=arrived, color=WAIT, height=0.72)
            ax.barh(y, g0[1] - g0[0], left=g0[0], color=STAGE_COLOR[T.GEMM0], height=0.72)
            ax.barh(y, g1[1] - g1[0], left=g1[0], color=STAGE_COLOR[T.GEMM1], height=0.72)
            end = max(end, g1[1])
        offset = len(expert_side) + 1.6
        for y, (arrived, c) in enumerate(return_side, start=0):
            ax.barh(y + offset, c[1] - arrived, left=arrived, color=WAIT, height=0.72)
            ax.barh(y + offset, c[1] - c[0], left=c[0], color=STAGE_COLOR[T.COMBINE], height=0.72)
            end = max(end, c[1])
        ax.set_yticks([(len(expert_side) - 1) / 2, offset + (len(return_side) - 1) / 2],
                      ["Tiles this GPU\nworks on as an expert", "This GPU's own\ntokens coming back"], fontsize=9, color=INK)
        ax.set_ylim(offset + len(return_side), -1)
        ax.axhline(len(expert_side) + 0.3, color=GRID, linewidth=1)
        ax.set_title(f"GPU {trace['meta']['rank']}", loc="left", fontsize=11, color=INK)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        style(ax)
    axes[0][0].set_xlim(0, end * 1.01)
    for ax in axes[-1]:
        ax.set_xlabel("Time since this GPU's first event (ms, with recording on)", fontsize=9, color=INK_2)
    m = traces[0]["meta"]
    fig.suptitle(f"Each row is one {m['bM']}-row tile moving through the layer", x=0.012, y=0.985, ha="left", fontsize=14, color=INK)
    fig.text(0.012, 0.942, "Bars run from a stage's first task start to its last task end. "
             "Gray is time the tile is in memory with no stage running on it.", fontsize=10, color=INK_2)
    handles = [Rectangle((0, 0), 1, 1, color=WAIT)] + [Rectangle((0, 0), 1, 1, color=c) for _, _, c in STAGES]
    fig.legend(handles, ["Waiting in a buffer"] + [label for _, label, _ in STAGES], loc="upper left",
               bbox_to_anchor=(0.005, 0.935), ncol=4, frameon=False, fontsize=10, labelcolor=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.915))
    out = folder / "token_timeline.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def queue_series(trace: dict) -> tuple:
    """Waiting tasks per kind over time, as (ms, {kind: KiB})."""
    m, e = trace["meta"], trace["events"]
    t0 = int(e[e["event_no"] == T.BLOCK]["start_ns"].min())
    changes, _ = B.task_changes(e, trace["tags"], m)
    times = np.array([(t - t0) / 1e6 for t, _, _ in changes])
    series = {no: np.cumsum([d if k == no else 0 for _, k, d in changes]) * B.TASK_BYTES / 1024 for no, _, _ in STAGES}
    return times, series


def extra_chart(traces: list, folder: Path) -> Path:
    m = traces[0]["meta"]
    sizes = {name: size for _, name, size in B.allocations(m)}
    queue_kib = sizes["tQ + pTq (task queues)"] / 1024
    fig = plt.figure(figsize=(13, 8.6), facecolor=SURFACE)
    grid = fig.add_gridspec(1, 4, wspace=0.12, left=0.075, right=0.985, top=0.83, bottom=0.53)
    lower = fig.add_gridspec(1, 2, wspace=0.26, width_ratios=(1, 1.1), left=0.115, right=0.985, top=0.42, bottom=0.08)

    first = None
    for i, trace in enumerate(traces):
        ax = fig.add_subplot(grid[0, i], sharey=first, sharex=first)
        first = first or ax
        t, series = queue_series(trace)
        ax.stackplot(t, [series[no] for no, _, _ in STAGES], colors=[c for _, _, c in STAGES],
                     labels=[f"{label.split(' ')[0]} tasks" for _, label, _ in STAGES], step="post", edgecolor="none")
        ax.axhline(queue_kib, color=INK_2, linewidth=1.2)
        ax.set_title(f"GPU {trace['meta']['rank']}", loc="left", fontsize=11, color=INK)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        style(ax)
        ax.set_xlabel("ms, this GPU's clock, recording on", fontsize=8.5, color=INK_2)
        if i:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("Tasks waiting (KiB)", fontsize=9, color=INK_2)
            ax.annotate(f"Allocated: {queue_kib:.0f} KiB", (0, queue_kib), xytext=(2, -11), textcoords="offset points",
                        fontsize=9, color=INK)
    first.set_ylim(0, queue_kib * 1.08)
    first.set_xlim(0, None)
    handles, labels = first.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.915), ncol=3, frameon=False,
               fontsize=10, labelcolor=INK_2)

    # every small buffer, grouped
    groups = (("Task queues", sizes["tQ + pTq (task queues)"], "#2a78d6"),
              ("Token indices", sizes["tokenIndices (TPS)"], "#eb6834"),
              ("Signals", sizes["signals"], "#eb6834"),
              ("Per-block state", sizes["tqs"] + sizes["statusQueue"] + sizes["stateNumbers"], "#2a78d6"),
              ("Combine bitmaps", sizes["consumerCombineBitMap"] + sizes["producerCombineBitMap"], "#2a78d6"),
              ("Lookup tables", sizes["pel"] + sizes["pli"] + sizes["eli"] + sizes["lxi"], "#eb6834"),
              ("Counters", sizes["gTqHeads"] + sizes["tileSync"] + sizes["dispatchSync"], "#2a78d6"),
              ("Router guards", sizes["ecGuards (router)"], "#eb6834"))
    ax = fig.add_subplot(lower[0, 0])
    names, values, colors = zip(*groups)
    y = np.arange(len(groups))
    ax.barh(y, np.array(values) / 1024, color=colors, height=0.62)
    for yi, v in zip(y, values):
        ax.annotate(f"{v / 1024:,.1f} KiB" if v >= 1024 else f"{v:,} B", (v / 1024, yi), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, names, fontsize=9.5, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, queue_kib * 1.2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    ax.set_xlabel("KiB allocated per GPU", fontsize=9, color=INK_2)
    ax.set_title(f"All small buffers: {sum(values) / 2**20:.2f} MiB per GPU", loc="left", fontsize=11, color=INK)
    ax.legend([Rectangle((0, 0), 1, 1, color="#2a78d6"), Rectangle((0, 0), 1, 1, color="#eb6834")],
              ["Scheduler metadata", "Symmetric/tensor bookkeeping"], loc="center right", frameon=False, fontsize=10, labelcolor=INK_2)

    # capacity padding: free rows in each slot
    ax = fig.add_subplot(lower[0, 1])
    rows = routing(traces)
    free = m["roundEC"] - rows
    ax.imshow(free, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("free", ("#f2f6fc", "#2a78d6")),
              aspect="auto", vmin=0, vmax=max(free.max(), 1))
    for (r, c), v in np.ndenumerate(free):
        ax.text(c, r, str(v), ha="center", va="center", fontsize=10, color="#ffffff" if v > 0.75 * free.max() else INK)
    ax.set_xticks(range(rows.shape[1]), [f"E{e}" for e in range(rows.shape[1])], fontsize=9.5, color=INK)
    ax.set_yticks(range(rows.shape[0]), [f"GPU {g}" for g in range(rows.shape[0])], fontsize=9.5, color=INK)
    ax.set_xticks(np.arange(-0.5, rows.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, rows.shape[0]), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Expert", fontsize=9, color=INK_2)
    ax.set_ylabel("Source GPU", fontsize=9, color=INK_2)
    ax.set_title(f"Capacity padding: free rows of {m['roundEC']} in each slot. 0 means at the cap",
                 loc="left", fontsize=11, color=INK)

    fig.text(0.012, 0.965, "The buffers beyond inbox, staging and combine", fontsize=14, color=INK, va="center")
    fig.text(0.012, 0.93, f"{m['model']}, S={m['S']}, k={m['k']}, {m['routing']} routing, EC={m['EC']}. Task queues are sized for the "
             "worst case, so most stay empty.", fontsize=10, color=INK_2, va="center")
    out = folder / "extra_buffers.png"
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return out


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    folder = Path(sys.argv[1])
    traces = load(folder)
    if not traces:
        print(f"no rank*.npz in {folder}")
        return 1
    for chart in (flow_chart, timeline_chart, extra_chart):
        print(chart(traces, folder))
    return 0


if __name__ == "__main__":
    sys.exit(main())
