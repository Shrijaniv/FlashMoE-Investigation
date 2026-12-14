# E5 | Top-k scaling

At 1,024 tokens per GPU, varies routed experts per token to half, native, and double top-k. This is the experiment labeled E4 in the poster. Tile fill can rise while reservation stays fixed.

[Experiment chart](../five-model-comparison/experiments/E5_scaling.png) · [Related figure](../five-model-comparison/insights/padded_tiles.png) · [Result CSV](../five-model-comparison/scenario_data.csv)

- [E5 double top k](../five-model-comparison/scenarios/E5_double_top_k.png)
- [E5 half top k](../five-model-comparison/scenarios/E5_half_top_k.png)

[Benchmark driver](../../FlashMoE/bench/moe_harness.py) · [Baseline driver](../../FlashMoE/bench/moe_baseline.py) · [Model sweep launcher](../../FlashMoE/scripts/run_model.sh)
