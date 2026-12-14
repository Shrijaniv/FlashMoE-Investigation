import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze import summarize_run, collect
from common import load_config, make_routes, read_jsonl, validate_config, write_json
from demo import create_fixture
from import_trace import inspect_perfetto
from make_matrix import generate
from memory_analysis import analyze_memory
from submit import make_command

HERE = Path(__file__).resolve().parents[1]


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = create_fixture(self.temp.name)
        self.allocations = read_jsonl(self.run / "allocations.rank0.jsonl")
        self.events = read_jsonl(self.run / "events.rank0.jsonl")
        self.meta = json.loads((self.run / "memory_trace.rank0.json").read_text())

    def test_known_memory_integral(self):
        rows, _ = analyze_memory(self.allocations, self.events, self.meta, 0)
        result = rows[0]
        self.assertEqual(result["peak_live_bytes"], 1536)
        self.assertEqual(result["tracked_allocated_bytes"], 3072)
        self.assertAlmostEqual(result["average_live_bytes"], (512 * 5000 + 1024 * 6000) / 10000)
        self.assertEqual(result["max_gap_bytes"], 3072)
        self.assertEqual(result["by_class"]["expert_workspace"]["region_lifetimes_ns"], [6000])
        self.assertEqual(result["coverage"], "tracked_subset")

    def test_overflow_rejected(self):
        self.meta["overflow"] = True
        with self.assertRaisesRegex(ValueError, "overflow"):
            analyze_memory(self.allocations, self.events, self.meta, 0)

    def test_overlapping_physical_regions_rejected(self):
        bad = copy.deepcopy(self.events[0])
        bad.update(region_id="another", seq=10, ts_ns=1500)
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            analyze_memory(self.allocations, self.events + [bad], self.meta, 0)

    def test_dead_requires_live(self):
        with self.assertRaisesRegex(ValueError, "without matching"):
            analyze_memory(self.allocations, self.events[1:], self.meta, 0)

    def test_unclosed_and_capacity_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unclosed"):
            analyze_memory(self.allocations, self.events[:-1], self.meta, 0)
        self.events[0]["bytes"] = 9000
        with self.assertRaisesRegex(ValueError, "exceeds"):
            analyze_memory(self.allocations, self.events, self.meta, 0)

    def test_clock_mismatch_rejected(self):
        self.events[0]["clock_id"] = "different-gpu"
        with self.assertRaisesRegex(ValueError, "clock mismatch"):
            analyze_memory(self.allocations, self.events, self.meta, 0)

    def test_fixture_summary_is_labeled(self):
        summary = summarize_run(self.run)
        self.assertEqual(summary["data_kind"], "synthetic_fixture")
        self.assertEqual(summary["timing"]["median_ms"], 1.1)
        self.assertEqual(summary["expert_imbalance_ratio"], 1)

    def test_missing_trace_is_not_zero_live_memory(self):
        (self.run / "events.rank0.jsonl").unlink()
        (self.run / "memory_trace.rank0.json").unlink()
        summary = summarize_run(self.run)
        self.assertEqual(summary["live_memory_status"], "unavailable")
        self.assertEqual(summary["memory_steps"], [])

    def test_missing_iteration_rejected(self):
        (self.run / "timings.rank0.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "timing samples"):
            summarize_run(self.run)

    def test_failed_run_is_rejected(self):
        write_json(self.run / "status.rank0.json", {"status": "failed"})
        summaries, errors = collect(self.run)
        self.assertFalse(summaries)
        self.assertEqual(len(errors), 1)

    def test_distributed_timing_uses_matching_max_rank(self):
        config = load_config(self.run / "config.json")
        config["execution"]["gpus_per_node"] = 2
        config["workload"]["global_tokens"] = 256
        write_json(self.run / "config.json", config)
        manifest = json.loads((self.run / "manifest.json").read_text())
        manifest["expected_ranks"] = 2
        write_json(self.run / "manifest.json", manifest)
        from common import append_jsonl
        for row in self.allocations:
            append_jsonl(self.run / "allocations.rank1.jsonl", {**row, "rank": 1})
        for i, value in enumerate((2.0, 2.2, 2.1)):
            append_jsonl(self.run / "timings.rank1.jsonl", {"rank": 1, "repetition": 0, "iteration": i, "duration_ms": value})
        for kind in ("routing", "correctness", "status"):
            write_json(self.run / f"{kind}.rank1.json", json.loads((self.run / f"{kind}.rank0.json").read_text()))
        summary = summarize_run(self.run)
        self.assertEqual(summary["timing"]["median_ms"], 2.1)
        self.assertEqual(summary["live_memory_status"], "partial_ranks")
        self.assertEqual(summary["missing_lifetime_ranks"], [1])

    def test_equal_timestamp_reuse_has_explicit_sequence(self):
        first = copy.deepcopy(self.events[0])
        last = copy.deepcopy(self.events[2])
        again = {**first, "ts_ns": last["ts_ns"], "seq": 5, "generation": 1}
        final = {**last, "ts_ns": 9000, "seq": 6, "generation": 1}
        results, _ = analyze_memory(self.allocations, self.events + [again, final], self.meta, 0)
        self.assertEqual(results[0]["peak_live_bytes"], 1536)

    def test_window_boundary_events_do_not_invent_an_empty_interval(self):
        meta = copy.deepcopy(self.meta)
        meta["tracked_allocation_ids"] = ["workspace"]
        begin = {**self.events[1], "ts_ns": 0, "seq": 0}
        end = {**self.events[3], "ts_ns": 10000, "seq": 1}
        results, _ = analyze_memory(self.allocations, [begin, end], meta, 0)
        self.assertEqual(results[0]["max_gap_bytes"], 0)
        self.assertEqual(results[0]["average_utilization"], 1)

    def test_matrix_fixed_global_work_and_valid_experts(self):
        cases = generate(load_config(HERE / "configs/mixtral.json"))
        self.assertEqual(len(cases), 22)
        placements = [c for c in cases if c["experiment"].startswith("E4-placement")]
        self.assertEqual({c["execution"]["nodes"] * c["execution"]["gpus_per_node"] for c in placements}, {4})
        for case in cases:
            validate_config(case)

    def test_routing_distinct_reproducible_and_skewed(self):
        for mode in ("uniform", "mild_skew", "heavy_skew"):
            routes, counts = make_routes(1024, 8, 2, mode, 5470)
            self.assertEqual((routes, counts), make_routes(1024, 8, 2, mode, 5470))
            self.assertTrue(all(len(set(row)) == 2 for row in routes))
            self.assertEqual(sum(counts), 2048)
        _, balanced = make_routes(1024, 8, 2, "uniform", 5470)
        _, skewed = make_routes(1024, 8, 2, "heavy_skew", 5470)
        self.assertEqual(len(set(balanced)), 1)
        self.assertGreater(max(skewed), 3 * max(balanced))

    def test_invalid_config(self):
        config = load_config(HERE / "configs/mixtral.json")
        config["execution"].update(nodes=4, gpus_per_node=4)
        with self.assertRaisesRegex(ValueError, "divisible"):
            validate_config(config)

    def test_slurm_resources_match_config(self):
        command = make_command(HERE / "configs/mixtral.json", self.temp.name, "m4999", "gpu&hbm40g", "00:30:00")
        self.assertIn("--gpus-per-node=1", command)
        self.assertIn("--nodes=1", command)

    def test_perfetto_durations_are_labeled(self):
        result = inspect_perfetto({"traceEvents": [{"ph": "X", "ts": 0, "dur": 10, "name": "gemm"},
                                                   {"ph": "X", "ts": 2, "dur": 10, "name": "gemm"}]})
        self.assertEqual(result["complete_event_duration_sum_us_by_name"]["gemm"], 20)
        with self.assertRaises(ValueError):
            inspect_perfetto([{ "ph": "X", "ts": 0, "dur": float("nan")}])


if __name__ == "__main__":
    unittest.main()
