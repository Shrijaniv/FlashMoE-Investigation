# Five-model comparison

[Results summary](RESULTS_SUMMARY.md) explains the findings. [Scenario data](scenario_data.csv) contains all 55 model–setting rows. Dimensions and experiment definitions are in the [project README](../../../README.md).

- [E1 · Reserved and live memory](experiments/E1_live_workspace.png) compares the base case across models.
- [E2 · Token-count scaling](experiments/E2_scaling.png) shows runtime and workspace across token counts.
- [E3 · Routing skew and capacity](experiments/E3_routing_skew.png) shows assignment drops, runtime, and workspace.
- [E4 · Node placement](experiments/E4_node_placement.png) shows the limited two-GPU comparison.
- [E5 · Top-k scaling](experiments/E5_scaling.png) shows the effect of selecting more experts per token.
- [Speed heatmap](insights/speedup_by_scenario.png), [heavy-skew tradeoff](insights/heavy_skew_no_drop_tradeoff.png), and [padded tile diagram](insights/padded_tiles.png) support poster Figures 1–4.
- The `scenarios/` directory contains one chart per setting. The [Moonlight report](../moonlight/routed/full/moonlight-results.md) and its sibling timeline directory provide the routed-layer breakdown for Figure 5.
