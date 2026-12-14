"""Create clearly labeled synthetic files to exercise analysis without a GPU."""
import argparse
import copy
from pathlib import Path

from common import append_jsonl, load_config, write_json


def create_fixture(root):
    out = Path(root) / "SYNTHETIC-FIXTURE"
    out.mkdir(parents=True, exist_ok=False)
    config = load_config(Path(__file__).parent / "configs/smoke.json")
    config = copy.deepcopy(config)
    config["execution"].update(mode="benchmark", iterations=3, repetitions=1)
    config["experiment"] = "SYNTHETIC-FIXTURE-NOT-GPU-DATA"
    write_json(out / "config.json", config)
    write_json(out / "manifest.json", {"schema_version": 1, "run_id": out.name, "status": "complete",
                                      "data_kind": "synthetic_fixture", "expected_ranks": 1})
    allocations = [
        {"allocation_id": "workspace", "buffer_class": "expert_workspace", "bytes": 1024, "scope": "flashmoe_workspace"},
        {"allocation_id": "heap", "buffer_class": "dispatch_combine_heap", "bytes": 2048, "scope": "flashmoe_workspace"},
        {"allocation_id": "weights", "buffer_class": "weights", "bytes": 4096, "scope": "model_weights"},
    ]
    for row in allocations:
        append_jsonl(out / "allocations.rank0.jsonl", {**row, "rank": 0, "schema_version": 1, "source": "synthetic_fixture"})
    write_json(out / "routing.rank0.json", {"counts": [32] * 8, "assignment_count": 256,
               "expected_assignments": 256, "dropped_assignments": 0})
    write_json(out / "correctness.rank0.json", {"passed": None, "note": "synthetic fixture"})
    write_json(out / "status.rank0.json", {"status": "complete"})
    for i, duration in enumerate((1.0, 1.2, 1.1)):
        append_jsonl(out / "timings.rank0.jsonl", {"rank": 0, "repetition": 0, "iteration": i, "duration_ms": duration})
    write_json(out / "memory_trace.rank0.json", {"schema_version": 1, "rank": 0,
        "clock_id": "synthetic-clock-rank0", "complete": True, "overflow": False,
        "tracked_allocation_ids": ["workspace", "heap"],
        "steps": [{"step": 0, "start_ns": 0, "end_ns": 10000}]})
    specs = [(1000, "live", "heap", "a", 512), (2000, "live", "workspace", "b", 1024),
             (6000, "dead", "heap", "a", 512), (8000, "dead", "workspace", "b", 1024)]
    for seq, (ts, kind, allocation, region, size) in enumerate(specs):
        append_jsonl(out / "events.rank0.jsonl", {"schema_version": 1, "rank": 0, "step": 0, "seq": seq,
            "clock_id": "synthetic-clock-rank0", "ts_ns": ts, "event": kind,
            "allocation_id": allocation, "region_id": region, "generation": 0, "offset": 0, "bytes": size})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(create_fixture(args.output))


if __name__ == "__main__":
    main()
