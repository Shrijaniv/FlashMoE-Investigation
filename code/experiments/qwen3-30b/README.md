# Qwen3-30B

- [Experiment report](REPORT_qwen_30b_a3b.md) and [per-model charts](report_qwen3-30b_files/charts)
- [Measured CSVs](../../measurement-csvs.tar.gz). Per-GPU traces are in the full reproduction archive.
- [Model launcher](../../FlashMoE/scripts/run_model.sh), [tile sweep](../../FlashMoE/scripts/run_tile_sweep.sh), and [tile-sweep results](../../FlashMoE/results/tile_qwen3-30b.csv) ([adaptive-tiles guide](../adaptive-tiles/README.md))

At 1,024 tokens per GPU, the top-4, top-8, and top-16 settings fit within the same nominal 128-row tile per source–expert slot. FlashMoE won at top-8 and top-16, while the baseline won at top-4.
