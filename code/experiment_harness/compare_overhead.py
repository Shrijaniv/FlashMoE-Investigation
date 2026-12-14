"""Compare matched uninstrumented and profiled runs; refuse unrelated workloads."""
import argparse
import json
from pathlib import Path

from analyze import summarize_run
from common import load_config, write_json


def compare(baseline, profiled):
    baseline, profiled = Path(baseline), Path(profiled)
    left, right = load_config(baseline / "config.json"), load_config(profiled / "config.json")
    if left["execution"].get("profile", False) or not right["execution"].get("profile", False):
        raise ValueError("Expected uninstrumented baseline and profiling-enabled run")
    for config in (left, right):
        config["execution"].pop("profile", None)
    if left != right:
        raise ValueError("Configurations differ beyond instrumentation flag")
    a, b = summarize_run(baseline), summarize_run(profiled)
    if a["data_kind"] != "gpu_measurement" or b["data_kind"] != "gpu_measurement":
        raise ValueError("Overhead must use actual GPU measurements")
    reference = a["timing"]["median_ms"]
    if reference is None:
        raise ValueError("Benchmark mode is required")
    traced = []
    for rank in range(b["world_size"]):
        am = json.loads((baseline / f"manifest.rank{rank}.json").read_text())
        bm = json.loads((profiled / f"manifest.rank{rank}.json").read_text())
        for key in ("gpu", "source_sha256", "torch_cuda"):
            if am[key] != bm[key]:
                raise ValueError(f"Environment differs: {key}")
        traced.append(json.loads((profiled / f"profiling.rank{rank}.json").read_text())["traced_forward_ms"])
    traced_ms = max(traced)
    return {"baseline_run": a["run_id"], "profiled_run": b["run_id"], "baseline_median_ms": reference,
            "instrumented_recording_disabled_median_ms": b["timing"]["median_ms"],
            "instrumented_recording_enabled_ms": traced_ms,
            "observed_overhead_percent": (traced_ms / reference - 1) * 100,
            "limitations": "One captured step versus baseline median; repeat independent matched runs for a stable overhead estimate"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--profiled", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.baseline, args.profiled)
    write_json(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
