"""Validate organized run data and produce per-run JSON plus a combined CSV."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from common import load_config, percentile, read_jsonl, write_json
from memory_analysis import analyze_memory


def summarize_run(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    config = load_config(directory / "config.json")
    world = manifest["expected_ranks"]
    expected = config["execution"]["nodes"] * config["execution"]["gpus_per_node"]
    if type(world) is not int or world != expected:
        raise ValueError("Manifest world size does not match configuration")
    missing = [rank for rank in range(world) if not (directory / f"status.rank{rank}.json").exists()]
    if missing or manifest["status"] != "complete":
        raise ValueError(f"Run incomplete/failed; manifest status={manifest['status']}, missing rank statuses={missing}")
    allocations, capacities, routes, timing_rows, memory, timelines, checks = [], {}, [], {}, [], [], []
    workspace_classes = {}
    missing_lifetimes = []
    for rank in range(world):
        status = json.loads((directory / f"status.rank{rank}.json").read_text())
        if status["status"] != "complete":
            raise ValueError(f"Rank {rank} failed")
        rows = read_jsonl(directory / f"allocations.rank{rank}.jsonl")
        if not rows:
            raise ValueError(f"Empty allocation inventory on rank {rank}")
        seen = set()
        for row in rows:
            if row.get("rank") != rank or row.get("schema_version") != 1:
                raise ValueError("Allocation rank/schema mismatch")
            if row["allocation_id"] in seen or type(row["bytes"]) is not int or row["bytes"] < 0:
                raise ValueError("Duplicate allocation ID or invalid allocation size")
            seen.add(row["allocation_id"])
            scope = row["scope"]
            capacities.setdefault(rank, {}).setdefault(scope, 0)
            capacities[rank][scope] += row["bytes"]
            if scope == "flashmoe_workspace":
                by_class = workspace_classes.setdefault(rank, {})
                by_class[row["buffer_class"]] = by_class.get(row["buffer_class"], 0) + row["bytes"]
        allocations.extend(rows)
        route = json.loads((directory / f"routing.rank{rank}.json").read_text())
        tokens = config["workload"]["global_tokens"] // world
        expected_count = tokens * config["model"]["top_k"]
        counts = route["counts"]
        if (len(counts) != config["model"]["num_experts"]
                or any(type(c) is not int or c < 0 or c > tokens for c in counts)
                or sum(counts) != expected_count or route["assignment_count"] != expected_count
                or route["expected_assignments"] != expected_count or route["dropped_assignments"] != 0):
            raise ValueError(f"Invalid/dropped routing assignments on rank {rank}")
        routes.append(route)
        check = json.loads((directory / f"correctness.rank{rank}.json").read_text())
        if check["passed"] is False:
            raise ValueError(f"Correctness failed on rank {rank}")
        if config["execution"]["mode"] == "check" and check["passed"] is not True:
            raise ValueError("Check mode requires an explicit successful reference comparison")
        checks.append(check["passed"])
        path = directory / f"timings.rank{rank}.jsonl"
        samples = read_jsonl(path) if path.exists() else []
        required = {(r, i) for r in range(config["execution"]["repetitions"])
                    for i in range(config["execution"]["iterations"])} if config["execution"]["mode"] == "benchmark" else set()
        pairs = set()
        for sample in samples:
            duration = sample["duration_ms"]
            pair = (sample["repetition"], sample["iteration"])
            if (sample["rank"] != rank or type(duration) not in (float, int)
                    or not math.isfinite(duration) or duration <= 0 or pair in pairs):
                raise ValueError("Invalid or duplicate timing sample")
            pairs.add(pair)
            timing_rows.setdefault(pair, []).append(duration)
        if pairs != required:
            raise ValueError(f"Missing/unexpected timing samples on rank {rank}")
        metadata_path = directory / f"memory_trace.rank{rank}.json"
        events_path = directory / f"events.rank{rank}.jsonl"
        if metadata_path.exists() != events_path.exists():
            raise ValueError("Memory events and trace metadata must be supplied together")
        if metadata_path.exists():
            results, points = analyze_memory(rows, read_jsonl(events_path), json.loads(metadata_path.read_text()), rank)
            memory.extend(results)
            timelines.extend(points)
        else:
            missing_lifetimes.append(rank)
    # Max rank duration for each matched iteration; do not average away stragglers.
    critical = [max(values) for _, values in sorted(timing_rows.items())]
    global_counts = [sum(r["counts"][e] for r in routes) for e in range(config["model"]["num_experts"])]
    average_count = sum(global_counts) / len(global_counts)
    summary = {
        "schema_version": 1, "run_id": manifest["run_id"], "data_kind": manifest["data_kind"],
        "experiment": config["experiment"], "model": config["model"]["name"], "world_size": world,
        "global_tokens": config["workload"]["global_tokens"], "top_k": config["model"]["top_k"],
        "phase": config["workload"]["phase"], "seed": config["execution"]["seed"],
        "profile_enabled": config["execution"].get("profile", False),
        "routing_mode": config["workload"]["routing"], "capacity_policy": config["workload"]["capacity_policy"],
        "nodes": config["execution"]["nodes"], "gpus_per_node": config["execution"]["gpus_per_node"],
        "mode": config["execution"]["mode"], "reference_check": "passed" if all(c is True for c in checks) else "not_run",
        "timing": {"samples": len(critical), "median_ms": statistics.median(critical) if critical else None,
                   "p95_ms": percentile(critical, .95), "min_ms": min(critical) if critical else None,
                   "max_ms": max(critical) if critical else None,
                   "mean_ms": statistics.mean(critical) if critical else None},
        "capacity_bytes_by_rank_and_scope": capacities,
        "workspace_capacity_bytes_by_rank_and_class": workspace_classes,
        "global_expert_counts": global_counts, "expert_imbalance_ratio": max(global_counts) / average_count,
        "live_memory_status": "available" if not missing_lifetimes else ("partial_ranks" if memory else "unavailable"),
        "missing_lifetime_ranks": missing_lifetimes, "memory_steps": memory,
        "note": "Allocation sizes are payload capacities; live-memory metrics use only explicitly traced scopes. Cross-GPU peak live sums require aligned clocks.",
    }
    write_json(directory / "summary.json", summary)
    write_json(directory / "timeline.json", timelines)
    return summary


def collect(root):
    root = Path(root)
    directories = [root] if (root / "manifest.json").exists() else sorted({p.parent for p in root.rglob("manifest.json")})
    if not directories:
        raise ValueError(f"No run manifests found beneath {root}")
    summaries, errors = [], []
    for directory in directories:
        try:
            summaries.append(summarize_run(directory))
        except (ValueError, KeyError, OSError, TypeError) as error:
            errors.append({"run": str(directory), "error": str(error)})
    return summaries, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--include-fixtures", action="store_true", help="Include clearly labeled synthetic fixtures in the CSV")
    args = parser.parse_args()
    summaries, errors = collect(args.results)
    destination = args.results
    rows = []
    for item in summaries:
        if item["data_kind"] == "synthetic_fixture" and not args.include_fixtures:
            continue
        rows.append({key: item[key] for key in ("run_id", "data_kind", "experiment", "model", "mode", "world_size", "nodes",
                    "gpus_per_node", "global_tokens", "phase", "seed", "profile_enabled", "top_k", "routing_mode", "expert_imbalance_ratio", "reference_check", "live_memory_status")}
                    | {"median_ms": item["timing"]["median_ms"], "p95_ms": item["timing"]["p95_ms"],
                       "max_rank_workspace_bytes": max(v.get("flashmoe_workspace", 0) for v in item["capacity_bytes_by_rank_and_scope"].values()),
                       "max_rank_step_tracked_peak_live_bytes": max((s["peak_live_bytes"] for s in item["memory_steps"]), default=None),
                       "max_rank_step_tracked_gap_bytes": max((s["max_gap_bytes"] for s in item["memory_steps"]), default=None),
                       "trace_coverage": ";".join(sorted({s["coverage"] for s in item["memory_steps"]})) or "unavailable"})
    fields = list(rows[0]) if rows else ["run_id", "data_kind"]
    with (destination / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(destination / "analysis_errors.json", errors)
    print(f"Validated {len(summaries)} run(s); CSV includes {len(rows)}; rejected {len(errors)}")
    if errors:
        for error in errors:
            print(f"REJECTED {error['run']}: {error['error']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
