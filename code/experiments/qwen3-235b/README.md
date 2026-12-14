# Qwen3-235B

- [Measured CSVs](../../measurement-csvs.tar.gz). Per-GPU traces are in the full reproduction archive.
- [Cross-model charts](../five-model-comparison/README.md)
- [Model launcher](../../FlashMoE/scripts/run_model.sh), [tile sweep](../../FlashMoE/scripts/run_tile_sweep.sh), and [tile-sweep results](../../FlashMoE/results/tile_qwen3-235b.csv) ([adaptive-tiles guide](../adaptive-tiles/README.md))
- [Cross-model observations](../five-model-comparison/RESULTS_SUMMARY.md)

At base, the non-fused baseline took about 4.81 ms versus 6.97 ms for FlashMoE. At top-16 the two were nearly tied. The 4,096-token trace dropped events, so its live-memory estimates are excluded from the five-model comparison.
