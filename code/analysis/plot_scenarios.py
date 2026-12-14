"""Create comparable plots for the proposal's measured Perlmutter scenarios."""
import argparse
import csv
import math
import statistics as stat
import shutil
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import blended_transform_factory
from matplotlib.colors import TwoSlopeNorm

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--team-root", type=Path, default=Path(__file__).resolve().parents[1],
                    help="Team 12 root containing FlashMoE and model result directories")
parser.add_argument("--out", type=Path, default=Path.cwd() / "comparison-current")
parser.add_argument("--qwen235-results", type=Path, help="Override Qwen3-235B results directory")
parser.add_argument("--scenario-csv", type=Path, help="Plot an exported scenario CSV without raw run files")
args = parser.parse_args()
team, out = args.team_root.resolve(), args.out.resolve()
team_results = team / "FlashMoE/results"
moon_results = team / "moonlight-results/routed-only"
rows = {}
models = {"mixtral-8x7b": ("Mixtral 8×7B", 2), "mixtral-8x22b": ("Mixtral 8×22B", 2),
          "moonlight-16b": ("Moonlight", 6), "qwen3-30b": ("Qwen3 30B", 8), "qwen3-235b": ("Qwen3 235B", 8)}
blue, orange, green = "#256399", "#BC542C", "#257A66"
scenarios = [
    ("E1_base", 1024, 1, "uniform", "default"),
    ("E2_512_tokens", 512, 1, "uniform", "default"),
    ("E2_2048_tokens", 2048, 1, "uniform", "default"),
    ("E2_4096_tokens", 4096, 1, "uniform", "default"),
    ("E3_mild_default", 1024, 1, "mild", "default"),
    ("E3_heavy_default", 1024, 1, "heavy", "default"),
    ("E3_uniform_no_drop", 1024, 1, "uniform", "nodrop"),
    ("E3_mild_no_drop", 1024, 1, "mild", "nodrop"),
    ("E3_heavy_no_drop", 1024, 1, "heavy", "nodrop"),
    ("E5_half_top_k", 1024, .5, "uniform", "default"),
    ("E5_double_top_k", 1024, 2, "uniform", "default"),
]

def read(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))

def config(row):
    return int(row["S"]), int(row["k"]), row["routing"], row["capacity"]

def model_case(model, scenario):
    _, tokens, multiplier, routing, capacity = scenario
    return tokens, int(multiplier * models[model][1]), routing, capacity

def load_repeat(model, directory):
    source = read(directory / f"{model}_repeats_summary.csv")
    allocation = {}
    for path in sorted(directory.glob(f"E[1235]_{model}_rep.csv")):
        for entry in read(path):
            if entry["gpus"] == "4":
                allocation[config(entry)] = float(entry["allocated_total_bytes"]) / 2**20
    for case in scenarios:
        k = model_case(model, case)
        candidates = [r for r in source if config(r) == k and r["gpus"] == "4"]
        measurements = {}
        if k in allocation:
            measurements["alloc"] = allocation[k]
        for tag, metric, field in [
            ("flashmoe:", "time_ms", "flash"), ("baseline", "time_ms", "baseline"),
            ("flashmoe:", "dropped_pct", "drops"), ("baseline", "dropped_pct", "baseline_drops"),
            ("trace:", "peak_live_mib", "peak"),
            ("trace:", "avg_live_mib", "live")]:
            subset = [r for r in candidates if r["source"].startswith(tag) and r["metric"] == metric
                      and not r["source"].startswith("flashmoe:traces")]
            if subset:
                pick = next((r for r in subset if r["exp"] == case[0][:2]), subset[0])
                measurements[field + "_n"] = int(pick["n"])
                measurements[field] = float(pick["median"])
                if field in ("flash","baseline"):
                    measurements[field+"_range"] = (float(pick["p5"]), float(pick["p95"]))
        rows[model, k] = measurements

def load_mixtral7():
    model = "mixtral-8x7b"
    archives = (team/"report_mixtral-7B_files/results", team_results)

    def source(filename):
        for archive in archives:
            path = archive/filename
            if path.is_file():
                return path
        raise FileNotFoundError(filename)

    timings = [r for exp in (1, 2, 3, 5) for r in read(source(f"E{exp}_{model}.csv")) if r["gpus"] == "4"]
    baseline = read(source(f"baseline_{model}.csv"))
    for case in scenarios:
        k = model_case(model,case)
        fs = [r for r in timings if config(r) == k]
        bs = [r for r in baseline if config(r) == k and r["gpus"] == "4"]
        assert fs and bs
        rows[model,k] = {"flash":stat.mean(float(r["time_ms"]) for r in fs),
                         "baseline":stat.mean(float(r["time_graph_ms"] or r["time_eager_ms"]) for r in bs),
                         "drops":stat.mean(float(r["dropped_pct"]) for r in fs),
                         "baseline_drops":stat.mean(float(r["dropped_pct"]) for r in bs),
                         "alloc":int(fs[0]["allocated_total_bytes"])/2**20,
                         "flash_n": sum(r["rank"] == "0" for r in fs),
                         "baseline_n": sum(r["rank"] == "0" for r in bs)}

def load_qwen(model, directory):
    load_repeat(model, directory)
    memory = read(directory / f"{model}_allocator_memory.csv")
    timelines = read(directory / f"{model}_timelines.csv")
    for case in scenarios:
        k = model_case(model, case)
        alloc = [r for r in memory if config(r) == k and r["gpus"] == "4"]
        ranks = [r for r in timelines if config(r) == k and r["lost"] == "0"
                 and r["problems"] == "0" and r["bytes_match"].lower() != "false"]
        complete = {}
        for rank in ranks:
            complete.setdefault(rank["folder"], set()).add(rank["rank"])
        valid = {folder for folder, ids in complete.items() if ids == {"0", "1", "2", "3"}}
        ranks = [r for r in ranks if r["folder"] in valid]
        r = rows[model, k]
        if not alloc or not ranks:
            warnings.warn(f"{model} {k}: no valid four-rank live-memory trace")
            r.update(peak=math.nan, live=math.nan, peak_n=0, live_n=0)
            continue
        r.setdefault("alloc", stat.median(float(x["current_mib"]) for x in alloc))
        # The allocator replay's pooled minimum is the peak of the simultaneous live sum.
        r.setdefault("peak", stat.median(float(x["pooled_mib"]) for x in alloc))
        r["live"] = stat.mean(sum(float(x[f"{b}_alloc_mib"]) * float(x[f"{b}_avg_pct"]) / 100
                                 for b in ("inbox", "staging", "combine")) for x in ranks)
        r["peak_n"] = len(alloc)
        r["live_n"] = len(valid)

def trace_memory(directory):
    totals = []
    for path in sorted(directory.glob("rank*.npz")):
        trace = timeline.load(str(path))
        points, summary = timeline.summarize(trace)
        assert not summary["problems"], path
        time = np.asarray([p[0] for p in points])
        live = np.asarray([sum(p[1:4]) for p in points])
        meta = trace["meta"]
        totals.append(((meta["heap_bytes"]+meta["staging_bytes"])/2**20, live.max()/2**20,
                       np.dot(live[:-1],np.diff(time))/summary["step_us"]/2**20))
    assert len(totals) == 4, directory
    return dict(zip(("alloc","peak","live"),map(stat.mean,zip(*totals))))

def load_export(path):
    fields = {
        "flash": "flash_ms", "baseline": "baseline_ms", "drops": "dropped_pct",
        "baseline_drops": "baseline_dropped_pct", "alloc": "allocated_mib",
        "peak": "peak_live_mib", "live": "mean_live_mib",
    }
    for entry in read(path):
        model = entry["model"]
        case = (int(entry["tokens_per_gpu"]), int(entry["routed_k"]),
                entry["routing"], entry["capacity"])
        key = model, case
        if key in rows:
            raise ValueError(f"Duplicate model and configuration: {key}")
        rows[key] = {
            field: float(entry[column]) if entry[column] else math.nan
            for field, column in fields.items()
        }
    expected = {(model, model_case(model, case)) for model in models for case in scenarios}
    if rows.keys() != expected:
        raise ValueError(f"Unexpected or missing configurations: {rows.keys() ^ expected}")


if args.scenario_csv:
    source = args.scenario_csv.resolve()
    load_export(source)
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "scenario_data.csv"
    if source != destination:
        shutil.copyfile(source, destination)
else:
    sys.path.insert(0, str(team / "FlashMoE/postprocess"))
    import moe_timeline as timeline

    load_mixtral7()
    load_repeat("mixtral-8x22b", team_results)
    load_repeat("moonlight-16b", moon_results)
    load_qwen("qwen3-30b", team / "qwen-30b-results")
    try:
        load_qwen("qwen3-235b", args.qwen235_results or team / "qwen-235b-results")
    except (FileNotFoundError, PermissionError) as error:
        warnings.warn(f"Qwen3-235B measurements unavailable: {error}")
        models.pop("qwen3-235b")
        rows = {key: value for key, value in rows.items() if key[0] != "qwen3-235b"}

    for model in ("mixtral-8x7b", "mixtral-8x22b"):
        native = models[model][1]
        for case in scenarios:
            k = model_case(model, case)
            tokens, top_k, route, cap = k
            folder = f"{model}_S{tokens}_{route}_{cap}_k{'model' if top_k == native else top_k}"
            if model == "mixtral-8x7b":
                path = team / ("FlashMoE/traces/rerun_base" if case == scenarios[0] else f"FlashMoE/traces/{folder}")
            else:
                path = team / "FlashMoE/traces" / folder
            r = rows[model, k]
            if any(field not in r for field in ("alloc", "peak", "live")):
                for field, value in trace_memory(path).items():
                    if field not in r:
                        r[field] = value
                        r[field + "_n"] = 1

    metrics=("flash","baseline","drops","alloc","peak","live","baseline_drops")
    for (model,case), entries in rows.items():
        assert all(field in entries for field in metrics), (model,case,entries)
        if math.isfinite(entries["peak"]):
            assert 0 <= entries["live"] <= entries["peak"] <= entries["alloc"], (model, case)
        else:
            assert math.isnan(entries["live"]), (model, case)
    out.mkdir(parents=True,exist_ok=True)
    with (out/"scenario_data.csv").open("w",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["scenario","model","tokens_per_gpu","routed_k","routing","capacity",
                         "flash_ms","baseline_ms","dropped_pct","allocated_mib","peak_live_mib","mean_live_mib",
                         "baseline_dropped_pct",
                         "baseline_over_flash","peak_utilization_pct","mean_utilization_pct","flash_n","baseline_n",
                         "peak_n","live_n"])
        for case in scenarios:
            for model in models:
                k = model_case(model,case)
                measured = rows[model,k]
                csv_number = lambda value: value if math.isfinite(value) else ""
                writer.writerow([case[0],model,*k,*[csv_number(measured[f]) for f in metrics],
                                 measured["baseline"]/measured["flash"],
                                 *[csv_number(100*measured[f]/measured["alloc"]) for f in ("peak", "live")],
                                 *[measured.get(field + "_n", "") for field in ("flash", "baseline", "peak", "live")]])

plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                     "figure.facecolor":"#FCFCFB","axes.labelcolor":"#243549"})
def board(title, subtitle, columns, panels=1, height=4.6):
    fig, axes = plt.subplots(panels,columns,figsize=(4.05*columns,height),layout="constrained",squeeze=False)
    fig.suptitle(title+"\n"+subtitle,fontsize=12,fontweight="bold")
    for ax in axes.flat:
        ax.grid(axis="y",alpha=.25)
        ax.set_axisbelow(True)
    return fig,list(axes.flat)

def save(fig, subfolder, name):
    dest=out/subfolder
    dest.mkdir(exist_ok=True)
    fig.savefig(dest/f"{name}.png",dpi=165)
    plt.close(fig)

def xmodels(ax, case):
    ax.set_xticks(range(len(models)),[f"{label}\nk={model_case(m,case)[1]}" for m,(label,_) in models.items()])

def timing_plot(ax, rs, x):
    for idx,(field,color,label) in enumerate([("flash",blue,"FlashMoE"),("baseline",orange,"Non-fused")]):
        centers=x+(idx-.5)*.32
        values=[r[field] for r in rs]
        ax.bar(centers,values,.30,color=color,label=label)
        for center,value,r in zip(centers,values,rs):
            if field+"_range" in r:
                low,high=r[field+"_range"]
                ax.errorbar(center,value,yerr=[[max(0,value-low)],[max(0,high-value)]],fmt="none",ecolor="#263746",capsize=2)
    ax.set_ylabel("Forward time (ms)")
    ax.legend(frameon=False,fontsize=8)

def memory_plot(ax, rs, x):
    for field,color,kind,label in [("alloc","#CED6DE","bar","Reserved"),("peak",blue,"scatter","Peak live"),
                                  ("live",green,"scatter","Mean live")]:
        values=[r[field] for r in rs]
        if kind=="bar": ax.bar(x,values,.6,color=color,label=label)
        else: ax.scatter(x,values,color=color,label=label,zorder=3)
    for center, r in zip(x, rs):
        if not math.isfinite(r["peak"]):
            ax.annotate("Live trace\ninvalid", (center, r["alloc"]), xytext=(0, -13),
                        textcoords="offset points", ha="center", va="top", fontsize=8)
    ax.set_yscale("log")
    ax.set_ylabel("Workspace (MiB/GPU, log scale)")
    ax.legend(frameon=False,fontsize=8)

for case in scenarios:
    name,tokens,multiplier,routing,cap=case
    rs=[rows[m,model_case(m,case)] for m in models]
    cap_label="no-drop" if cap=="nodrop" else "default"
    title=f"{name[:2]} · {tokens:,} tokens/GPU · {routing} routing · {cap_label} capacity"
    subtitle="Native routed top-k" if multiplier==1 else ("Half" if multiplier==.5 else "Double")+" each model’s native routed top-k"
    if cap=="nodrop": subtitle+=" · non-fused baseline uses eager timing"
    subtitle += f" · {len(models)} models"
    fig,axes=board(title,subtitle,3)
    x=np.arange(len(models))
    timing_plot(axes[0],rs,x)
    memory_plot(axes[1],rs,x)
    bars=axes[2].bar(x,[r["drops"] for r in rs],.55,color=orange)
    axes[2].bar_label(bars,fmt="%.1f%%",padding=3)
    axes[2].set(ylabel="Dropped assignments (%)",ylim=(0,max(5,1.25*max(r["drops"] for r in rs))))
    for ax in axes:xmodels(ax,case)
    save(fig,"scenarios",name)

fig,axes=board("E1 · Base-case workspace and runtime","1,024 tokens/GPU · native top-k · default capacity",2)
base=scenarios[0]
rs=[rows[m,model_case(m,base)] for m in models]
x=np.arange(len(models))
memory_plot(axes[0],rs,x)
timing_plot(axes[1],rs,x)
for ax in axes:xmodels(ax,base)
save(fig,"experiments","E1_live_workspace")

colors=("#355C7D","#955470","#177B69","#B45B28","#6854A0")
for exp, selected, labels, label, title in [
    ("E2",[scenarios[i] for i in (1,0,2,3)],["512","1,024","2,048","4,096"],"Tokens per GPU","Scaling the token count"),
    ("E5",[scenarios[i] for i in (9,0,10)],["Half","Native","Double"],"Routed top-k relative to model default","Scaling routed experts per token"),
]:
    fig,axes=board(f"{exp} · {title}","Uniform routing · default capacity · FlashMoE routed branch",3)
    for (model,(name,_)), color in zip(models.items(),colors):
        rs=[rows[model,model_case(model,c)] for c in selected]
        for ax,field,ylab in zip(axes,("flash","alloc","peak"),("Forward time (ms)","Allocated (MiB/GPU)","Peak live (MiB/GPU)")):
            ax.plot(range(len(rs)),[r[field] for r in rs],marker="o",color=color,label=name)
            ax.set(xlabel=label,ylabel=ylab,xticks=range(len(labels)),xticklabels=labels)
    axes[0].legend(frameon=False,fontsize=8)
    save(fig,"experiments",f"{exp}_scaling")

fig,axes=board("E3 · Routing skew and capacity across models","1,024 tokens/GPU · native top-k · dashed lines use no-drop capacity",3)
for (model,(name,_)),color in zip(models.items(),colors):
    for indexes,linestyle in [((0,4,5),"-"),((6,7,8),"--")]:
        series=[rows[model,model_case(model,scenarios[i])] for i in indexes]
        for ax,field,ylabel in zip(axes,("drops","flash","alloc"),("Dropped assignments (%)","FlashMoE forward (ms)","Allocated (MiB/GPU)")):
            ax.plot(range(3),[r[field] for r in series],linestyle=linestyle,marker="o",color=color,
                    label=name if linestyle=="-" else None)
            ax.set(xticks=range(3),xticklabels=["Uniform","Mild","Heavy"],ylabel=ylabel)
axes[1].legend(frameon=False,fontsize=8)
save(fig,"experiments","E3_routing_skew")

fig,axes=board("E4 · One node versus two nodes","Mixtral-8×7B shapes · two A100s total · measured timings from the team handoff",2)
for ax,s,one,two,flash,status in zip(axes,(1024,4096),(4.24,15.58),(4.68,17.42),(6.02,24.11),
                                      ("NVSHMEM\nstartup failed","FlashMoE\ncase not run")):
    x=np.arange(2)
    ax.bar(x-.17,[one,two],.32,color=orange,label="Non-fused")
    ax.bar(x[0]+.17,flash,.32,color=blue,label="FlashMoE")
    ax.text(1.16, .07,status, ha="center", fontsize=8,wrap=True,
            transform=blended_transform_factory(ax.transData, ax.transAxes))
    ax.set(title=f"{s:,} tokens per GPU",ylabel="Forward time (ms)",xticks=x,xticklabels=["1 node · NVLink","2 nodes · Slingshot"])
    ax.set_xlim(-.5,1.65)
axes[0].legend(frameon=False,fontsize=8)
save(fig,"experiments","E4_node_placement")

# Ratios retain the direction of the comparison while removing model size from the axis.
scenario_names = ["Base", "512 tokens", "2,048 tokens", "4,096 tokens", "Mild skew",
                  "Heavy skew", "Uniform, no drop", "Mild, no drop", "Heavy, no drop",
                  "Half top-k", "Double top-k"]
model_names = [label for label, _ in models.values()]
grid = [[rows[model, model_case(model, case)] for case in scenarios] for model in models]

def heatmap(name, title, subtitle, data, labels, cmap, colorbar, norm=None):
    fig, (ax,) = board(title, subtitle, 1)
    fig.set_size_inches(13, 3.7 if len(models) == 4 else 4.3)
    palette = matplotlib.colormaps[cmap].with_extremes(bad="#E3E6E9")
    image = ax.imshow(np.ma.masked_invalid(data), cmap=palette, norm=norm, aspect="auto")
    ax.set_xticks(range(len(scenarios)), scenario_names, rotation=28, ha="right")
    ax.set_yticks(range(len(models)), model_names)
    ax.grid(False)
    for (i, j), value in np.ndenumerate(data):
        rgb = palette(image.norm(value))[:3] if math.isfinite(value) else (.89, .90, .91)
        luminance = sum(channel * weight for channel, weight in zip(rgb, (.2126, .7152, .0722)))
        color = "white" if luminance < .43 else "#17273A"
        ax.text(j, i, labels[i][j], ha="center", va="center", color=color)
    fig.colorbar(image, ax=ax, shrink=.8, label=colorbar, pad=.015)
    save(fig, "insights", name)

speedup = np.array([[cell["baseline"] / cell["flash"] for cell in series] for series in grid])
log_speedup = np.log2(speedup)
limit = max(.01, float(np.abs(log_speedup).max()))
heatmap("speedup_by_scenario", "Where FlashMoE wins",
        "Larger than 1× favors FlashMoE · the no-drop baseline uses eager timing",
        log_speedup, [[f"{v:.2f}×" for v in series] for series in speedup],
        "RdBu", "log₂(baseline time / FlashMoE time)", TwoSlopeNorm(0, -limit, limit))

utilization = np.array([[100 * r["peak"] / r["alloc"] for r in series] for series in grid])
heatmap("peak_workspace_utilization", "How much reserved workspace is alive at peak",
        "Each cell divides peak live data by allocated data buffers, including send regions",
        utilization, [[f"{v:.1f}%" if math.isfinite(v) else "N/A" for v in series] for series in utilization],
        "YlGnBu", "Peak live / allocated (%)", matplotlib.colors.Normalize(0, 100))

fig, axes = board("The cost of eliminating drops under heavy skew",
                  "1,024 tokens per GPU · native top-k · baseline switches from CUDA graph to eager in no-drop",
                  3, height=5.3)
fig.set_size_inches(14.3, 5.3)
flash_color, baseline_color = "#2874C7", "#EE642B"  # midpoint poster comparison colors
x = np.arange(len(models))
default = [rows[m, model_case(m, scenarios[5])] for m in models]
no_drop = [rows[m, model_case(m, scenarios[8])] for m in models]


def draw_tradeoff(ax, values, positions, width, color, label, fmt, label_padding=3):
    bars = ax.bar(positions, values, width, color=color, label=label)
    ax.bar_label(bars, labels=[fmt.format(v) for v in values],
                 padding=label_padding, fontsize=7.5)


for i, (label, time_field, drop_field, color) in enumerate([
    ("FlashMoE", "flash", "drops", flash_color),
    ("Non-fused baseline", "baseline", "baseline_drops", baseline_color),
]):
    positions = x + (i - .5) * .43
    drop_delta = [d[drop_field] - n[drop_field] for d, n in zip(default, no_drop)]
    time_ratio = [n[time_field] / d[time_field] for d, n in zip(default, no_drop)]
    draw_tradeoff(axes[0], drop_delta, positions, .37, color, label, "{:.1f}", 3 + 4*i)
    draw_tradeoff(axes[2], time_ratio, positions, .37, color, label, "{:.2f}×", 3 + 4*i)

allocation_ratio = [n["alloc"] / d["alloc"] for d, n in zip(default, no_drop)]
draw_tradeoff(axes[1], allocation_ratio, x, .55, flash_color, "FlashMoE", "{:.2f}×")

for ax, title, unit in zip(axes, ("Drops eliminated", "FlashMoE buffer reservation", "Runtime multiplier"),
                           ("Percentage points", "No-drop / default", "No-drop / default")):
    ax.set(title=title, ylabel=unit, xticks=x, xticklabels=model_names)
    ax.tick_params(axis="x", labelrotation=24)
    for label in ax.get_xticklabels():
        label.set_ha("right")
        label.set_rotation_mode("anchor")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)
for ax in axes[1:]:
    ax.axhline(1, linewidth=1, color="#505B67", linestyle="--")
axes[0].legend(frameon=False, fontsize=8, loc="upper right")
save(fig, "insights", "heavy_skew_no_drop_tradeoff")

fig, axes = board("Do tokens and top-k predict the same scaling?",
                  "Uniform routing, default capacity · matched assignment counts share an x-coordinate",
                  3 if len(models) > 4 else 2, 2, 7)
for ax, (model, (label, _)), color in zip(axes, models.items(), colors):
    for ids, marker, task in (((1,0,2,3),"o","E2 · vary tokens"), ((9,0,10),"s","E5 · vary top-k")):
        cases = [model_case(model, scenarios[i]) for i in ids]
        ax.plot([s*k for s,k,_,_ in cases], [rows[model,c]["flash"] for c in cases],
                marker=marker, color=color, markerfacecolor="white" if marker=="s" else color,
                linestyle="--" if marker=="s" else "-", label=task)
    ax.set(title=label, xlabel="Attempted assignments per GPU", ylabel="FlashMoE forward (ms)")
for ax in axes[len(models):]:
    ax.axis("off")
axes[0].legend(frameon=False,fontsize=8)
save(fig, "insights", "matched_assignment_scaling")

print(f"Rendered {len(models)} models: {', '.join(models)}")
