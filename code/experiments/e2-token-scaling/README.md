# E2 | Token-count scaling

Sweeps 512, 1,024, 2,048, and 4,096 tokens per GPU at fixed top-k. Allocation grows only when capacity crosses a tile boundary.

[Experiment chart](../five-model-comparison/experiments/E2_scaling.png) · [Related figure](../five-model-comparison/insights/matched_assignment_scaling.png) · [Result CSV](../five-model-comparison/scenario_data.csv)

- [E2 2048 tokens](../five-model-comparison/scenarios/E2_2048_tokens.png)
- [E2 4096 tokens](../five-model-comparison/scenarios/E2_4096_tokens.png)
- [E2 512 tokens](../five-model-comparison/scenarios/E2_512_tokens.png)

[Benchmark driver](../../FlashMoE/bench/moe_harness.py) · [Baseline driver](../../FlashMoE/bench/moe_baseline.py) · [Model sweep launcher](../../FlashMoE/scripts/run_model.sh)
