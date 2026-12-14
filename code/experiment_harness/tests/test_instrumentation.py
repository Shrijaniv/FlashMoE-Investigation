from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from instrumentation import prepare_overlay, replace_once
from memory_analysis import analyze_memory
from trace_conversion import convert_staging_trace


class InstrumentationTests(unittest.TestCase):
    def setUp(self):
        self.allocations = [{"allocation_id": "gemm0_staging", "buffer_class": "expert_workspace", "bytes": 64}]
        self.layout = {"gemm0_staging_address": 1000}
        self.raw = {"overflow": False, "start_ns": 0, "end_ns": 100,
                    "records": [
                        {"kind": 0, "base": 1000, "tile": 0, "rows": 2, "tile_m": 2, "tile_n": 2, "begin_ns": 10, "end_ns": 20},
                        {"kind": 0, "base": 1000, "tile": 1, "rows": 2, "tile_m": 2, "tile_n": 2, "begin_ns": 12, "end_ns": 25},
                        {"kind": 1, "base": 1000, "tile": 0, "rows": 2, "tile_m": 2, "tile_n": 2, "begin_ns": 30, "end_ns": 50},
                        {"kind": 1, "base": 1000, "tile": 1, "rows": 2, "tile_m": 2, "tile_n": 2, "begin_ns": 32, "end_ns": 60},
                    ]}

    def convert(self):
        return convert_staging_trace(self.raw, self.layout, self.allocations, 4, 4, 2, 0, "test-clock")

    def test_producer_final_consumer_reconstruction(self):
        events, metadata = self.convert()
        summaries, _ = analyze_memory(self.allocations, events, metadata, 0)
        self.assertEqual(summaries[0]["peak_live_bytes"], 16)
        self.assertEqual({e["ts_ns"] for e in events if e["event"] == "dead"}, {60})
        self.assertEqual({e["offset"] for e in events}, {0, 4, 8, 12})
        self.assertEqual(summaries[0]["average_live_bytes"], (8 * 40 + 8 * 35) / 100)

    def test_missing_consumer_rejected(self):
        self.raw["records"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            self.convert()

    def test_early_consumer_rejected(self):
        self.raw["records"][-1]["begin_ns"] = 15
        with self.assertRaisesRegex(ValueError, "before all producer"):
            self.convert()

    def test_overflow_rejected(self):
        self.raw["overflow"] = True
        with self.assertRaisesRegex(ValueError, "overflow"):
            self.convert()

    def test_unmapped_address_rejected(self):
        self.layout["gemm0_staging_address"] = 2000
        with self.assertRaisesRegex(ValueError, "offset"):
            self.convert()

    def test_anchor_refuses_ambiguous_or_missing_source(self):
        for text in ("nothing", "same same"):
            with self.assertRaises(ValueError):
                replace_once(text, "same", "replacement")

    def single_gpu_heap_fixture(self):
        self.layout["sym_heap_address"] = 2000
        self.allocations.append({"allocation_id": "sym_heap", "buffer_class": "dispatch_combine_heap", "bytes": 256})
        for record in self.raw["records"]:
            record.update(input_base=2000 if record["kind"] == 0 else 1000,
                          output_base=1000 if record["kind"] == 0 else 2100)
        self.raw["records"].append({"kind": 3, "base": 2000, "rows": 2, "begin_ns": 5, "end_ns": 8})
        for column in (0, 1):
            self.raw["records"].append({"kind": 2, "base": 2100, "tile": column, "rows": 2,
                                       "tile_m": 2, "tile_n": 2, "begin_ns": 65, "end_ns": 90})

    def test_single_gpu_heap_lifetimes(self):
        self.single_gpu_heap_fixture()
        events, metadata = convert_staging_trace(self.raw, self.layout, self.allocations, 4, 4, 2, 0,
                                                 "test-clock", include_heap=True)
        summaries, _ = analyze_memory(self.allocations, events, metadata, 0)
        self.assertEqual(metadata["tracked_allocation_ids"], ["gemm0_staging", "sym_heap"])
        self.assertEqual({e["logical_role"] for e in events if e["allocation_id"] == "sym_heap"},
                         {"dispatch_inbox", "expert_output"})
        self.assertEqual(summaries[0]["peak_live_bytes"], 24)
        self.assertAlmostEqual(summaries[0]["average_live_bytes"], 14.32)

    def test_single_gpu_missing_dispatch_rejected(self):
        self.single_gpu_heap_fixture()
        self.raw["records"] = [r for r in self.raw["records"] if r["kind"] != 3]
        with self.assertRaisesRegex(ValueError, "no local dispatch"):
            convert_staging_trace(self.raw, self.layout, self.allocations, 4, 4, 2, 0, "clock", include_heap=True)

    def test_single_gpu_missing_combine_rejected(self):
        self.single_gpu_heap_fixture()
        self.raw["records"].pop()
        with self.assertRaisesRegex(ValueError, "no matching combine"):
            convert_staging_trace(self.raw, self.layout, self.allocations, 4, 4, 2, 0, "clock", include_heap=True)

    def test_overlay_does_not_modify_upstream(self):
        root = Path(__file__).resolve().parents[1] / "vendor" / "FlashMoE"
        before = (root / "csrc/include/flashmoe/processor.cuh").read_text()
        with tempfile.TemporaryDirectory() as destination:
            out = prepare_overlay(root, Path(destination) / "overlay")
            generated = (out / "flashmoe/processor.cuh").read_text()
            self.assertEqual(generated.count("harness_task_end("), 3)
            self.assertIn("harness_phase_begin(3)", (out / "flashmoe/moe.cuh").read_text())
        self.assertEqual(before, (root / "csrc/include/flashmoe/processor.cuh").read_text())


if __name__ == "__main__":
    unittest.main()
