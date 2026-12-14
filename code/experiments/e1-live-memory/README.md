# E1 | Live workspace

Uses 1,024 tokens per GPU with native top-k and uniform routing. Compare peak live data with the full reservation. The per-GPU timeline shows dispatch, staging, and combine taking turns using the workspace.

[Experiment chart](../five-model-comparison/experiments/E1_live_workspace.png) · [Related figure](../moonlight/routed/full/charts/E1_live_memory_timeline.png) · [Result CSV](../five-model-comparison/scenario_data.csv)

- [E1 base](../five-model-comparison/scenarios/E1_base.png)

[Benchmark driver](../../FlashMoE/bench/moe_harness.py) · [Baseline driver](../../FlashMoE/bench/moe_baseline.py) · [Model sweep launcher](../../FlashMoE/scripts/run_model.sh)
