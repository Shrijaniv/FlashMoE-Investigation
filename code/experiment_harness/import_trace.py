"""Attach existing SM-profiler/Perfetto or normalized memory events to a run."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

from common import read_jsonl, write_json
from memory_analysis import analyze_memory


def inspect_perfetto(payload):
    events = payload if isinstance(payload, list) else payload["traceEvents"]
    if not isinstance(events, list):
        raise ValueError("Expected Chrome Trace JSON traceEvents array")
    durations = {}
    for event in events:
        if event.get("ph") == "X":
            ts, duration = event["ts"], event["dur"]
            if not all(type(v) in (int, float) and math.isfinite(v) for v in (ts, duration)) or duration < 0:
                raise ValueError("Invalid Perfetto timestamp/duration")
            name = event.get("name", "unnamed")
            durations[name] = durations.get(name, 0) + duration
    return {"event_count": len(events), "complete_event_duration_sum_us_by_name": durations,
            "note": "Durations summed across lanes can overlap; not wall time, SM utilization, or live bytes"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--kind", choices=("sm", "memory"), required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, help="Required for normalized memory traces")
    args = parser.parse_args()
    manifest = json.loads((args.run / "manifest.json").read_text())
    if args.rank < 0 or args.rank >= manifest["expected_ranks"]:
        raise SystemExit("Rank is outside this run")
    if args.kind == "memory":
        if args.metadata is None:
            parser.error("--metadata is required for memory traces")
        events, metadata = read_jsonl(args.source), json.loads(args.metadata.read_text())
        allocations = read_jsonl(args.run / f"allocations.rank{args.rank}.jsonl")
        analyze_memory(allocations, events, metadata, args.rank)
        targets = [args.run / f"events.rank{args.rank}.jsonl", args.run / f"memory_trace.rank{args.rank}.json"]
        sources = [args.source, args.metadata]
    else:
        inspection = inspect_perfetto(json.loads(args.source.read_text()))
        targets = [args.run / "traces" / f"sm.rank{args.rank}.json", args.run / "traces" / f"sm.rank{args.rank}.summary.json"]
        sources = [args.source]
    provenance = args.run / "traces" / f"{args.kind}.rank{args.rank}.provenance.json"
    if any(p.exists() for p in targets + [provenance]):
        raise SystemExit("Trace already attached; refusing to overwrite existing measurements")
    for target in targets + [provenance]:
        target.parent.mkdir(parents=True, exist_ok=True)
    for source, target in zip(sources, targets):
        shutil.copy2(source, target)
    if args.kind == "sm":
        write_json(targets[1], inspection)
    write_json(provenance, {"source": str(args.source.resolve()), "sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
                            "metadata_source": str(args.metadata.resolve()) if args.metadata else None})
    print(f"Attached {args.kind} trace for rank {args.rank}; rerun analyze.py")


if __name__ == "__main__":
    main()
