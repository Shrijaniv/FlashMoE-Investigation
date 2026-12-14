# Adaptive tiles | Matching the tile to the slot

A follow-up to the poster, run 2026-12-06. Each slot (one source GPU, one expert) holds EC rows, and FlashMoE pads every slot up to a 128-row tile once S ≥ 128. On Qwen3-30B and Moonlight-16B, every FlashMoE loss had slots under 40% full. This experiment adds an opt-in tile height so the tile matches the slot.

- [Results and discussion](../five-model-comparison/RESULTS_ALL_MODELS.md#adaptive-tiles-matching-the-tile-to-the-slot), including [why Mixtral and Qwen3-235B still lose](../five-model-comparison/RESULTS_ALL_MODELS.md#why-mixtral-and-qwen3-235b-still-lose)
- Charts: [before and after](../five-model-comparison/results_all_models_files/charts/tiles_B_ratio.png), [time against rows per slot](../five-model-comparison/results_all_models_files/charts/tiles_A_floor.png), [what still limits FlashMoE](../five-model-comparison/results_all_models_files/charts/why_C_limits.png)
- Data: [Qwen3-30B sweep](../../FlashMoE/results/tile_qwen3-30b.csv) and [Qwen3-235B sweep](../../FlashMoE/results/tile_qwen3-235b.csv). The correctness checks (`tile_check_*.csv`) are in the [measurement archive](../../measurement-csvs.tar.gz).
- Code: [tile sweep](../../FlashMoE/scripts/run_tile_sweep.sh), [login-node prebuild](../../FlashMoE/scripts/prebuild_tile_sweep.sh) ([prebuild_kernels.py](../../FlashMoE/bench/prebuild_kernels.py)), [charts](../../FlashMoE/plots/moe_plot_tiles.py). Kernel changes are in [bindings.py](../../FlashMoE/flashmoe/bindings.py), [jit.py](../../FlashMoE/flashmoe/jit.py), [\_\_init\_\_.py](../../FlashMoE/flashmoe/__init__.py), [router.py](../../FlashMoE/flashmoe/router.py) and [reference.py](../../FlashMoE/flashmoe/reference.py).

**Setting.** `FLASHMOE_TILE_M` sets the tile height:
- unset or `0`: FlashMoE's default
- `16`, `32`, `64` or `128`: a fixed tile height
- `auto`: the smallest tile that holds EC rows

The MoE kernel, the router and the reference kernel all use the same height and `roundEC`. The launch block count is capped at the scheduler's 256-worker limit. Each tile height compiles to its own cached module.

| Model and setting | EC | 128-row tiles | Tile = EC | Baseline | FlashMoE ÷ baseline | Allocated per GPU |
|---|---|---|---|---|---|---|
| Qwen3-30B, top-4 | 32 | 1.86 ms | 1.35 ms | 1.48 ms | 1.26 → 0.91 | 280 → 70 MiB |
| Qwen3-30B, 512 tokens | 32 | 1.86 ms | 1.34 ms | 1.49 ms | 1.25 → 0.90 | 280 → 70 MiB |
| Qwen3-30B, base | 64 | 1.93 ms | 1.59 ms | 2.17 ms | 0.89 → 0.73 | 280 → 140 MiB |
| Qwen3-235B, top-4 | 32 | 6.60 ms | 4.71 ms | 2.91 ms | 2.27 → 1.62 | 560 → 140 MiB |
| Qwen3-235B, base | 64 | 6.90 ms | 5.42 ms | 4.81 ms | 1.43 → 1.13 | 560 → 280 MiB |

Findings:
- With the tile matched to the slot, Qwen3-30B wins every setting tested.
- A tile smaller than the slot splits the slot and costs 40–51% more time, so the tile has to equal EC, not just be small.
- Qwen3-235B improves by 21–29% but still loses. FlashMoE re-reads each expert's weights once per source GPU, which gives a floor of about 4.06 ms; that floor is close to or above the baseline's whole forward pass.
