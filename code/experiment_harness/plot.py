"""Save allocation and measured live-memory figures without a display server."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit("Plotting requires matplotlib: python -m pip install -r experiment_harness/requirements-analysis.txt")
    summary = json.loads((args.run / "summary.json").read_text())
    timeline = json.loads((args.run / "timeline.json").read_text())
    out = args.run / "figures"
    out.mkdir(exist_ok=True)
    fixture = " [SYNTHETIC FIXTURE]" if summary["data_kind"] == "synthetic_fixture" else ""
    ranks = sorted(summary["capacity_bytes_by_rank_and_scope"], key=int)
    scopes = sorted({s for v in summary["capacity_bytes_by_rank_and_scope"].values() for s in v})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottom = [0.] * len(ranks)
    for scope in scopes:
        values = [summary["capacity_bytes_by_rank_and_scope"][r].get(scope, 0) / 2**20 for r in ranks]
        ax.bar(ranks, values, bottom=bottom, label=scope)
        bottom = [a + b for a, b in zip(bottom, values)]
    ax.set(xlabel="GPU rank", ylabel="Allocated payload capacity (MiB)", title=summary["experiment"] + fixture)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "allocated_by_scope.png", dpi=160)
    plt.close(fig)
    workspace = summary["workspace_capacity_bytes_by_rank_and_class"]
    if workspace:
        classes = sorted({name for values in workspace.values() for name in values})
        fig, ax = plt.subplots(figsize=(9, 5))
        bottom = [0.] * len(ranks)
        for name in classes:
            values = [workspace.get(r, {}).get(name, 0) / 2**20 for r in ranks]
            ax.bar(ranks, values, bottom=bottom, label=name)
            bottom = [a + b for a, b in zip(bottom, values)]
        ax.set(xlabel="GPU rank", ylabel="Workspace payload capacity (MiB)", title="FlashMoE workspace by purpose" + fixture)
        ax.legend(fontsize="small")
        fig.tight_layout()
        fig.savefig(out / "workspace_by_class.png", dpi=160)
        plt.close(fig)
    for rank, step in sorted({(p["rank"], p["step"]) for p in timeline}):
        points = [p for p in timeline if (p["rank"], p["step"]) == (rank, step)]
        origin = points[0]["ts_ns"]
        times = [(p["ts_ns"] - origin) / 1000 for p in points]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.step(times, [p["allocated_bytes"] / 2**20 for p in points], where="post", label="Tracked capacity", color="black", linestyle="--")
        names = sorted(points[0]["by_class"])
        ax.stackplot(times, *[[p["by_class"][name] / 2**20 for p in points] for name in names], labels=names, step="post")
        ax.set(xlabel="Time within step (microseconds)", ylabel="MiB", title=f"Rank {rank}, step {step}: tracked live bytes{fixture}")
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(out / f"live.rank{rank}.step{step}.png", dpi=160)
        plt.close(fig)
    print(f"Saved figures to {out}; lifetime status: {summary['live_memory_status']}")


if __name__ == "__main__":
    main()
