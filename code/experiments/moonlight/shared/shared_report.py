"""Summarize complete rank measurements into a paired shared-expert comparison."""
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

work = Path(sys.argv[1])
out = Path(sys.argv[2])
full = "--full" in sys.argv
expected = {(1024, 6, "uniform", "default")}
if full:
    expected |= {(s, 6, "uniform", "default") for s in (512, 2048, 4096)}
    expected |= {(1024, 6, r, c) for r in ("uniform", "mild", "heavy") for c in ("default", "nodrop")}
    expected |= {(1024, k, "uniform", "default") for k in (3, 12)}


def load(filename, baseline):
    samples = defaultdict(dict)
    with (work / filename).open() as stream:
        for row in csv.DictReader(stream):
            key = int(row["S"]), int(row["k"]), row["routing"], row["capacity"]
            pair = int(row["rep"]), int(row["rank"])
            if pair in samples[key]:
                raise ValueError(f"Duplicate rank/repeat {key} {pair}")
            if baseline:
                times = row["time_graph_ms"] or row["time_eager_ms"], row["combined_graph_ms"] or row["combined_eager_ms"]
            else:
                times = row["time_ms"], row["combined_ms"]
            times = tuple(map(float, times))
            if any(not math.isfinite(value) or value <= 0 for value in times):
                raise ValueError(f"Invalid times {times}")
            samples[key][pair] = (*times, int(row["shared_peak_bytes"]) / 2**20)
    if set(samples) != expected:
        raise ValueError(f"Unexpected configuration set in {filename}: {set(samples) ^ expected}")
    results = {}
    for key, values in samples.items():
        if set(values) != {(rep, rank) for rep in range(5) for rank in range(4)}:
            raise ValueError(f"Incomplete ranks/repeats: {filename} {key}")
        results[key] = tuple(map(statistics.mean, zip(*values.values())))
    return results


flash = load("flashmoe.csv", False)
baseline = load("baseline.csv", True)
lines = [
    "# Moonlight with two shared experts",
    "",
    f"Perlmutter four-A100 run. This report covers {len(expected)} configurations, with five timing repeats per implementation and four ranks per repeat.",
    "",
    "Both implementations run the 64-expert routed branch followed by a local BF16 gated SiLU MLP with width 2,816 and a final output addition. The shared branch uses synthetic weights and is replicated on every GPU, at 33 MiB of weights per GPU. Routing is outside the timed region. These measurements use serial execution of the two branches.",
    "",
    "| Tokens per GPU | Routed k | Routing | Capacity | FlashMoE routed ms | FlashMoE combined ms | Baseline routed ms | Baseline combined ms | Shared activation peak MiB per GPU |",
    "|---:|---:|---|---|---:|---:|---:|---:|---:|",
]
for key in sorted(expected):
    s, k, route, cap = key
    fr, fc, mem = flash[key]
    br, bc, _ = baseline[key]
    lines.append(f"| {s} | {k} | {route} | {cap} | {fr:.3f} | {fc:.3f} | {br:.3f} | {bc:.3f} | {mem:.2f} |")
base = (1024, 6, "uniform", "default")
fr, fc, mem = flash[base]
br, bc, _ = baseline[base]
lines += [
    "",
    f"At the base setting, including the shared experts increased FlashMoE runtime by {fc-fr:+.3f} ms and baseline runtime by {bc-br:+.3f} ms. The FlashMoE-to-baseline speedup changed from {br/fr:.2f}× to {bc/fc:.2f}×.",
    "",
    "Shared activation peak is the incremental PyTorch allocation during the standalone shared stage and final addition, with routed output already allocated. It excludes weights, CUDA allocator reserve, and FlashMoE NVSHMEM memory. The original routed traces describe the buffers inside FlashMoE. A single microsecond-resolved waveform for the combined layer was not measured.",
    "",
    "Default-capacity timing uses CUDA graphs for both implementations. The no-drop baseline uses eager timing because its dispatch sizes require a host synchronization. The combined FlashMoE correctness check compares against the native routed reference plus the sum of two explicit FP32 shared MLPs.",
]
out.write_text("\n".join(lines) + "\n")

if "--plot" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keys = sorted(expected)
    positions = list(range(len(keys)))
    labels = [f"S={s}, k={k} · {route}/{cap}" for s, k, route, cap in keys]
    fig, (timing, memory) = plt.subplots(1, 2, figsize=(12, 6), sharey=True, layout="constrained")
    for stats, name, color, offset in [
        (flash, "FlashMoE", "#225d9c", -0.15),
        (baseline, "Non-fused", "#bd551f", 0.15),
    ]:
        for i, key in enumerate(keys):
            routed, combined, _ = stats[key]
            timing.plot([routed, combined], [i + offset] * 2, color=color, linewidth=1.5)
            timing.scatter(routed, i + offset, facecolor="white", edgecolor=color, zorder=3)
            timing.scatter(combined, i + offset, color=color, zorder=3, label=name if i == 0 else None)
    memory.barh(positions, [flash[k][2] for k in keys], color="#348577", height=0.55)
    timing.set_yticks(positions, labels)
    timing.invert_yaxis()
    timing.set_xlabel("Mean forward time (ms)")
    memory.set_xlabel("Shared activation peak (MiB per GPU)")
    timing.set_title("Routed only (open) and combined (filled)", fontsize=10)
    timing.legend(frameon=False)
    for axis in (timing, memory):
        axis.grid(axis="x", alpha=.22)
        axis.set_axisbelow(True)
    fig.suptitle("Moonlight shared experts on four Perlmutter A100s")
    fig.savefig(out.with_name("shared_expert_comparison.png"), dpi=165)
    plt.close(fig)
    with out.open("a") as stream:
        stream.write("\n![Shared-expert comparison](shared_expert_comparison.png)\n")
