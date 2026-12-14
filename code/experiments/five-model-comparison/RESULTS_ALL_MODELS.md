# FlashMoE across models: combined results

This working report includes earlier aggregates, the follow-up adaptive-tile sweep (2026-12-06) and a comparison with the FlashMoE paper. For the five-model figures in the final poster, use the [poster scenario export](scenario_data.csv) and [comparison summary](RESULTS_SUMMARY.md).

**Which implementation wins depends on the experts' shape.** On models with a few large experts (Mixtral-8x7B and 8x22B), the non-fused baseline is 1.5x to 1.9x faster than FlashMoE in every setting. On models with many small experts (Moonlight-16B and Qwen3-30B), FlashMoE is faster in 9 of 11 settings each, taking as little as 0.58x the baseline's time. Both small-expert models lose only when each expert slot is less than 40% of a 128-row tile. **Matching FlashMoE's tile to the slot fixes that:** with adaptive tiles, Qwen3-30B wins every setting tested and FlashMoE allocates up to 4× less, while Qwen3-235B and Mixtral still lose, for reasons explained in "Why Mixtral and Qwen3-235B still lose". Memory follows the same split: FlashMoE keeps about half its buffers live at peak on Mixtral, but 18% or less on the small-expert models.

As of 2026-12-04. One MoE layer on one Perlmutter node with four 40 GB A100s, random weights and tokens, synthetic routing. This file collects each model's own report; see the sources below for methods and full tables.

## Models and status

| Model | Experts (per GPU) | Expert size H × I | k | Status | Runs per configuration | Report (owner) |
|---|---|---|---|---|---|---|
| Mixtral-8x7B | 8 (2) | 4096 × 14336 | 2 | E1, E2, E3, E5 done | 1 seed | [report](../mixtral-8x7b/report_mixtral-8x7b.md) (mr2466); [earlier sweep](../mixtral-8x7b/report_mixtral-7B.md) (sv554) |
| Mixtral-8x22B | 8 (2) | 6144 × 16384 | 2 | E1, E2, E3, E5 done | 50 | [report](../mixtral-8x22b/report_mixtral-8x22b.md) (sv554) |
| Moonlight-16B | 64 routed + 2 shared (16) | 2048 × 1408 | 6 | E1, E2, E3, E5 done, plus shared experts | 20 (shared experts: 5) | [routed](../moonlight/routed/full/moonlight-results.md), [shared](../moonlight/shared/shared-62554364/moonlight-shared-results.md) (sa2492) |
| Qwen3-30B | 128 (32) | 2048 × 768 | 8 | E1, E2, E3, E5 done | 50 | [report](../qwen3-30b/REPORT_qwen_30b_a3b.md) (hd432) |
| Qwen3-235B | 128 (32) | 4096 × 1536 | 8 | E1 to E5 in the [measurement archive](../../measurement-csvs.tar.gz) (`qwen-235b-results/`), not written up; adaptive-tile sweep done | 5 (adaptive tiles) | [notes](../qwen3-235b/README.md) (allenvin); [adaptive tiles](../adaptive-tiles/README.md) (sv554) |

E4 (multi-node) is blocked for every model: FlashMoE's NVSHMEM crashes at startup across nodes. See [E4_MULTINODE_HANDOFF.md](../e4-node-placement/E4_MULTINODE_HANDOFF.md).

**This report originally used Qwen3-30B’s report before the raw data was available.** The submission includes the [archived CSVs](../../measurement-csvs.tar.gz). Raw traces are in the full reproduction archive. Its numbers here come from hd432's report. They agree with sv554's independent Qwen3-30B runs from 2026-11-22 to within 1% (base: 1.94 vs. 1.94 ms FlashMoE, 2.17 vs. 2.17 ms baseline; baseline at S = 512, 2048 and 4096 within 0.02 ms).

## Base configuration

S = 1024 tokens per GPU, the model's own k, uniform routing, default capacity.

| Model | FlashMoE | Baseline | FlashMoE ÷ baseline | Allocated per GPU | Peak live | Average live | Dropped |
|---|---|---|---|---|---|---|---|
| Mixtral-8x7B | 6.09 ms | 4.02 ms | **1.52** (baseline wins) | 120 MiB | 51% | 31% | 2.3% |
| Mixtral-8x22B | 10.03 ms | 6.24 ms | **1.61** (baseline wins) | 160.6 MiB | 50% | 30% | 2.2% |
| Moonlight-16B | 1.44 ms | 1.83 ms | **0.79** (FlashMoE wins) | 150 MiB | 18% | 12% | 4.1% |
| Qwen3-30B | 1.94 ms | 2.17 ms | **0.89** (FlashMoE wins) | 280 MiB | 11.5% | 6.6% | 5.2% |

**FlashMoE ÷ baseline** is FlashMoE's time divided by the baseline's: below 1 means FlashMoE is faster. Neither time includes the router. Mixtral-8x7B memory comes from the [earlier sweep](../mixtral-8x7b/report_mixtral-7B.md)'s base trace.

## Why the winner flips

| Model | Experts per GPU | Tokens per expert at the base setting | What that means for the baseline |
|---|---|---|---|
| Mixtral-8x7B | 2 | 1024 | Two large GEMMs per GPU: cuBLAS runs them efficiently (69% of peak in the 8x7B report) |
| Mixtral-8x22B | 2 | 1024 | Two even larger GEMMs |
| Moonlight-16B | 16 | 384 | Sixteen small GEMMs per GPU, each launched separately |
| Qwen3-30B | 32 | 256 | Thirty-two tiny GEMMs per GPU |

With a few large experts, the baseline's GEMMs are big and efficient, and communication is a small share of its time (about 12% for 8x7B), so FlashMoE's overlap has little to hide and its slower tile GEMMs decide the result. With many small experts, the baseline launches many small, inefficient GEMMs one after another, and FlashMoE's single kernel keeps the GPU busy across all of them.

## When small-expert models lose: mostly-empty slots

FlashMoE gives every (source GPU, expert) pair a slot of EC rows, rounded up to whole 128-row tiles, and computes whole tiles. When EC is far below 128, most of each tile is padding, but FlashMoE still pays for the full tile, while the baseline only computes real tokens.

| Model and setting | EC (rows per slot) | Slot rounded to | Fill ceiling | FlashMoE ÷ baseline |
|---|---|---|---|---|
| Qwen3-30B, S=512 or k=4 | 32 | 128 | 25% | 1.24 / 1.27 (baseline wins) |
| Moonlight-16B, S=512 or k=3 | 48 | 128 | 38% | 1.20 / 1.20 (baseline wins) |
| Qwen3-30B, base | 64 | 128 | 50% | 0.89 |
| Moonlight-16B, base | 96 | 128 | 75% | 0.79 |
| Moonlight-16B, S=2048 or k=12 | 192 | 256 | 75% | 0.95 / 0.94 |
| Moonlight-16B, S=4096 | 384 | 384 | 100% | 0.81 |
| Qwen3-30B, S=2048 or k=16 | 128 | 128 | 100% | 0.59 / 0.58 |
| Qwen3-30B, S=4096 | 256 | 256 | 100% | 0.79 |

- **Every loss on a small-expert model has slots under 40% full** (EC of 32 or 48 rows), and every setting with EC of 64 or more is a FlashMoE win.
- **FlashMoE's time barely changes while slots fill up.** Qwen3-30B goes from 1.84 to 2.18 ms between EC=32 and EC=128 (4x the tokens), while the baseline goes from 1.49 to 3.72 ms. FlashMoE's best results come with full slots (0.58x to 0.59x at EC=128).
- **Fill isn't the whole story above 40%:** Moonlight at 75% fill ranges from 0.79 (base) to 0.95 (S=2048). The Qwen report also notes the padded-slot explanation fits but isn't confirmed.
- **Mixtral's slots are always full** (EC=256 at the base setting) and it still loses, for the other reason: its large GEMMs, where cuBLAS is much faster than FlashMoE's tiles.
- **Small S picks smaller tiles.** At S=16, FlashMoE rounds Qwen3-30B's 8-row slots to 16 rows, not 128, and wins (0.86 vs. 1.02 ms, from the 2026-11-22 runs). That's the only small-batch FlashMoE point so far.

![Slot fill against FlashMoE ÷ baseline](results_all_models_files/charts/padded_tiles_A_slots.png)

![Qwen3-30B: halving and doubling k](results_all_models_files/charts/padded_tiles_B_qwen_k.png)

More: [time against rows per slot](results_all_models_files/charts/padded_tiles_C_fit.png), [cost of padding](results_all_models_files/charts/padded_tiles_D_cost.png). Redraw with `python FlashMoE/plots/moe_plot_padding.py`.

## Adaptive tiles: matching the tile to the slot

The padding explanation above is now confirmed by a direct experiment. FlashMoE picks its tile height from the tokens per GPU (128 rows for any S ≥ 128), not from how full each slot is, even though the kernel already supports 64-, 32- and 16-row tiles. A new opt-in setting, `FLASHMOE_TILE_M`, chooses the tile height instead. `auto` picks the smallest tile that holds one slot (EC), so Mixtral (EC = 256) keeps 128 rows. Unset, FlashMoE behaves exactly as before. Code and how to run it: `FlashMoE/scripts/run_tile_sweep.sh` and `FlashMoE/scripts/prebuild_tile_sweep.sh` (sv554, 2026-12-06).

| Model and setting | EC | FlashMoE, 128-row tiles | FlashMoE, tile = EC | Baseline | FlashMoE ÷ baseline, before → after | Allocated per GPU |
|---|---|---|---|---|---|---|
| Qwen3-30B, k=4 (half) | 32 | 1.86 ms | **1.35 ms** (32 rows) | 1.48 ms | 1.26 → **0.91** (now FlashMoE wins) | 280 → 70 MiB |
| Qwen3-30B, S=512 | 32 | 1.86 ms | **1.34 ms** (32 rows) | 1.49 ms | 1.25 → **0.90** (now FlashMoE wins) | 280 → 70 MiB |
| Qwen3-30B, base | 64 | 1.93 ms | **1.59 ms** (64 rows) | 2.17 ms | 0.89 → **0.73** | 280 → 140 MiB |
| Qwen3-30B, k=16 (double) | 128 | **2.16 ms** | (128 rows already) | 3.71 ms | 0.58 | 280 MiB |
| Qwen3-235B, k=4 (half) | 32 | 6.60 ms | **4.71 ms** (32 rows) | 2.91 ms | 2.27 → **1.62** | 560 → 140 MiB |
| Qwen3-235B, S=512 | 32 | 6.61 ms | **4.71 ms** (32 rows) | 2.91 ms | 2.27 → **1.62** | 560 → 140 MiB |
| Qwen3-235B, base | 64 | 6.90 ms | **5.42 ms** (64 rows) | 4.81 ms | 1.43 → **1.13** | 560 → 280 MiB |

FlashMoE times are medians from this sweep (Qwen3-30B: 10 seeds × 4 GPUs; Qwen3-235B: 5 × 4); spread is under 1.5%. Baseline times are from `scenario_data.csv` (50 seeds), not re-measured. Errors against the reference are the same at every tile height (0.7% to 2.6%).

![FlashMoE before and after adaptive tiles](results_all_models_files/charts/tiles_B_ratio.png)

- **On Qwen3-30B, FlashMoE now wins every setting tested.** The two settings it lost (half top-k and S=512) become wins of about 10%, and its base win grows from 0.89 to 0.73.
- **The tile has to match the slot, not just be small.** A tile smaller than the slot splits it into two tiles, and each tile streams the expert's weights again: Qwen3-30B base at 32 rows takes 2.70 ms (+40%), and double top-k at 64 rows takes 3.25 ms (+51%). That's why the rule is tile = EC.
- **Allocated memory falls with the tile:** the padded buffers shrink 2× at 64 rows and 4× at 32 rows, while the memory actually written stays the same. Adaptive tiles close part of the allocated-vs-live gap from the memory sections below.
- **Qwen3-235B improves by 21% to 29% but still loses.** The next chart shows why.

![FlashMoE time against rows per slot](results_all_models_files/charts/tiles_A_floor.png)

FlashMoE's time is close to a straight line in the rows it computes per slot: about **1.14 ms + 6.3 µs per row** on Qwen3-30B and **4.06 ms + 20.6 µs per row** on Qwen3-235B. Smaller tiles only shrink the per-row part. On Qwen3-30B the floor (1.14 ms) is below the baseline in every setting, so removing padding is enough to win. On Qwen3-235B the floor alone is above the baseline's whole forward pass at half top-k (2.91 ms) and close to it at base (4.81 ms), so no tile size can win there.

## Why Mixtral and Qwen3-235B still lose

They lose for two different reasons, and neither is padding.

![What still limits FlashMoE](results_all_models_files/charts/why_C_limits.png)

**Mixtral: FlashMoE's matrix multiplies are slower than cuBLAS's.** Mixtral's slots are always full (EC = 256 = two full tiles), so adaptive tiles change nothing. Its experts are few and large, so the baseline runs a couple of big GEMMs per GPU, and cuBLAS runs those at 215 to 234 TFLOPS, about 70% to 75% of the A100's 312 TFLOPS peak. FlashMoE's 128 × 128 tiles (with K-steps of 32 for gated MLPs below Hopper, sharing shared memory with every other role in the megakernel) reach about 122 TFLOPS over the whole forward pass. The expert GEMMs are 85% of the baseline's time, so the parts fusion can remove or overlap (routing, dispatch, combine) are only about 15%. Even with GEMMs as fast as cuBLAS, FlashMoE would land at about 0.85× the baseline at best.

**Qwen3-235B: FlashMoE reads each expert's weights once per source GPU.** In any matrix multiply, weights are read once per tile of token rows, so what matters is how many rows share a tile. The baseline packs one expert's tokens from all 4 GPUs into one matrix before its GEMM: at half top-k that's 4 × 32 = 128 rows, one tile, so the weights are read once (twice at base, 256 rows). FlashMoE never packs across sources: each (source GPU, expert) slot is its own tile, so on 4 GPUs each local expert's weights are read 4 times. This is the price of FlashMoE's design, not of fusion itself: fusion saves activation round-trips and launches, and FlashMoE starts each slot as soon as that source's tokens arrive instead of waiting for all sources, which is what packing would require. With Qwen3-235B's larger experts, that's about 4 × 1.21 GB = 4.8 GB per forward, roughly 3.1 ms at the A100's memory bandwidth. That matches most of the 4.06 ms floor. On Qwen3-30B the same re-reading costs only about 0.8 ms (4 × 0.30 GB), which is why its floor stays below the baseline. This also predicts that FlashMoE loses on Mixtral at decode-sized batches, which hasn't been measured yet.

| Model | What limits FlashMoE | Fix | Status |
|---|---|---|---|
| Moonlight-16B, Qwen3-30B | padding when EC < 128 | adaptive tiles (tile = EC) | measured on Qwen3-30B: wins everywhere; Moonlight not run |
| Qwen3-235B | padding, then re-reading weights once per source GPU | adaptive tiles (measured: 21% to 29% faster), then coalescing slots so a tile mixes rows from several source GPUs and weights are read once | coalescing would be a kernel change (scheduler and tile bookkeeping), not tried |
| Mixtral-8x7B, 8x22B | tile GEMMs at about half cuBLAS speed; little communication to hide on one node | tune tile shapes (K-step, pipeline stages, blocks per SM); more GPUs or nodes, where communication costs more; Hopper, where FlashMoE uses 256-row tiles | not tried; multi-node blocked (E4) |

## How the ratio moves across experiments

FlashMoE ÷ baseline time; below 1 means FlashMoE is faster.

**E2: tokens per GPU (model's k, uniform, default capacity)**

| Model | S = 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|
| Mixtral-8x7B | 1.56 | 1.52 | 1.56 | 1.62 |
| Mixtral-8x22B | 1.66 | 1.62 | 1.63 | 1.68 |
| Moonlight-16B | 1.20 | 0.79 | 0.95 | 0.81 |
| Qwen3-30B | 1.24 | 0.89 | 0.59 | 0.79 |

**E5: experts per token (S=1024)**

| Model | Half the model's k | Model's k | Double |
|---|---|---|---|
| Mixtral-8x7B (k = 1, 2, 4) | 1.55 | 1.52 | 1.56 |
| Mixtral-8x22B (k = 1, 2, 4) | 1.68 | 1.62 | 1.64 |
| Moonlight-16B (k = 3, 6, 12) | 1.20 | 0.79 | 0.94 |
| Qwen3-30B (k = 4, 8, 16) | 1.27 | 0.89 | 0.58 |

**E3: routing skew (S=1024, model's k)**

| Model | Uniform | Mild | Heavy | Uniform, no-drop | Mild, no-drop | Heavy, no-drop |
|---|---|---|---|---|---|---|
| Mixtral-8x7B | 1.51 | 1.50 | 1.52 | 1.78 | 1.65 | 2.37 |
| Mixtral-8x22B | 1.61 | 1.62 | 1.61 | 1.92 | 1.81 | 1.73 |
| Moonlight-16B | 0.79 | 0.78 | 0.75 | 0.69 | 0.78 | 0.90 |
| Qwen3-30B | 0.89 | 0.89 | 0.86 | 0.65 | 0.65 | 0.74 |

No-drop baselines use eager timing (their variable-size dispatch can't be captured in a CUDA graph), which adds launch overhead. That makes the no-drop columns favour FlashMoE somewhat, especially for the small-expert models, where a layer takes only 2 to 4 ms.

- **On Mixtral, the ratio barely moves** with S, k or skew at default capacity (1.5 to 1.7): the gap is FlashMoE's slower GEMMs, which scale with the work.
- **E2 and E5 match on every model:** halving k gives the same ratio as halving S, and doubling k the same as doubling S, because both change the tokens per slot the same way.
- **Skew at default capacity changes little on any model,** because capacity caps each expert's work; extra tokens are dropped instead.
- **The baseline has a floor of about 1 ms** at small S on every model measured (1.01 ms for Mixtral-8x22B and 1.02 ms for Qwen3-30B at S=16).
- **Heavy skew at no-drop capacity has the largest run-to-run spread** wherever repeats exist (Mixtral-8x22B: 17.5 to 27.5 ms over 50 runs), because it depends on which GPU holds the hot experts. Single-seed numbers in that column (Mixtral-8x7B's 2.37) should be read with that in mind.

## Memory

| Model | Base: peak live | Base: average live | Send regions (unused on 1 node) | No-drop: allocated | No-drop: peak live | One shared pool, base (no-drop) |
|---|---|---|---|---|---|---|
| Mixtral-8x7B | 51% | 31% | 27% | 480 MiB | 13% to 14% | 45% less (77% to 86% less) |
| Mixtral-8x22B | 50% | 30% | 30% | 641 MiB | 13% | 47% less (65% to 86% less) |
| Moonlight-16B | 18% | 12% | 43% | 1,200 MiB | 2.4% | not simulated yet |
| Qwen3-30B | 11.5% | 6.6% | 46% | 2,240 MiB | 1.5% to 1.7% | 88% less (up to 99% less) |

Percentages are of the whole allocation. The pooled column is from the [allocator study](../allocator-study/allocator_study.md) (Mixtral, sized for the busiest GPU) and the Qwen report (mean GPU, one run per configuration); both are lower bounds for a design.

- **Small experts waste far more memory,** for two reasons. Slots under one tile are padded up to 128 rows (Qwen3-30B's 64-row slots can be at most 50% full). And the send regions are a larger share: 46% of Qwen3-30B's allocation.
- **Allocation moves in steps:** Qwen3-30B stays at 280 MiB from S=512 to 2048, and Moonlight's k=3 and k=6 both get 150 MiB, because the slots stay at one tile.
- **No-drop capacity is mostly empty on every model:** 13% to 14% peak on Mixtral, 2.4% on Moonlight, 1.5% to 1.7% on Qwen3-30B (2,240 MiB reserved for a 33 to 37 MiB peak).
- **Shared experts add little:** Moonlight's two shared experts add about 0.21 ms to each implementation and up to 66 MiB of activations at S=4096, measured as a separate step after the routed layer.

## Live memory over one forward pass: halving and doubling k

**The expert's shape decides what live memory looks like over a forward pass.** Wide experts (Mixtral) build a large staging "mountain"; narrow experts (Qwen3-30B, Moonlight) give a low, flat relay where the combine output matters most. Doubling k scales Mixtral's whole picture, but only fills Qwen3-30B's padded tiles inside a fixed allocation.

**How to read the charts.** Each panel is one GPU during one forward pass, left to right. Stacked bars show how many MiB of each buffer hold live data at that moment: blue is the dispatch inbox (tokens that arrived and wait for GPU work), orange is expert staging (the intermediate between the expert's two matrix multiplies), and green is the combine output (finished results waiting to be summed into each token's output). The black line is the allocation without the send regions, which a single node never uses. Times are with recording on, so they run a little longer than timed runs.

All charts are at S=1024, uniform routing, default capacity. Moonlight has only its base chart (k=6); its k=3 and k=12 charts haven't been drawn.

| Model | Half k | Model's k | Double k |
|---|---|---|---|
| Mixtral-8x7B | [k=1](../mixtral-8x7b/report_mixtral-8x7b__50rep_files/charts/mixtral-8x7b_S1024_uniform_default_k1__live_memory_stacked.png) | [k=2](../mixtral-8x7b/report_mixtral-8x7b__50rep_files/charts/mixtral-8x7b_S1024_uniform_default_kmodel__live_memory_stacked.png) | [k=4](../mixtral-8x7b/report_mixtral-8x7b__50rep_files/charts/mixtral-8x7b_S1024_uniform_default_k4__live_memory_stacked.png) |
| Mixtral-8x22B | [k=1](../mixtral-8x22b/report_mixtral-8x22b_files/charts/mixtral-8x22b_S1024_uniform_default_k1__live_memory_stacked.png) | [k=2](../mixtral-8x22b/report_mixtral-8x22b_files/charts/mixtral-8x22b_S1024_uniform_default_kmodel__live_memory_stacked.png) | [k=4](../mixtral-8x22b/report_mixtral-8x22b_files/charts/mixtral-8x22b_S1024_uniform_default_k4__live_memory_stacked.png) |
| Moonlight-16B | not drawn | [k=6](../moonlight/routed/pilot/live_memory_stacked.png) | not drawn |
| Qwen3-30B | [k=4](../qwen3-30b/report_qwen3-30b_files/charts/qwen3-30b_S1024_uniform_default_k4__live_memory_stacked.png) | [k=8](../qwen3-30b/report_qwen3-30b_files/charts/qwen3-30b_S1024_uniform_default_kmodel__live_memory_stacked.png) | [k=16](../qwen3-30b/report_qwen3-30b_files/charts/qwen3-30b_S1024_uniform_default_k16__live_memory_stacked.png) |

### Mixtral-8x7B and 8x22B: a mountain that scales with k

![Mixtral-8x22B, k=2](../mixtral-8x22b/report_mixtral-8x22b_files/charts/mixtral-8x22b_S1024_uniform_default_kmodel__live_memory_stacked.png)

All six Mixtral charts have the same shape:

1. **Blue fills first,** in the first ~0.3 ms, as tokens arrive, then stays fairly flat.
2. **Orange climbs steadily** for about two thirds of the pass, as the first matrix multiply fills staging.
3. **Blue drops away and orange peaks** when the first matrix multiply finishes; the second one then drains staging.
4. **Green appears briefly at the end,** as results come back and are summed.

| Model | k | Tracked allocation | Peak live (approx.) | Pass length (approx.) |
|---|---|---|---|---|
| Mixtral-8x7B | 1 / 2 / 4 | 44 / 88 / 176 MiB | 29 / 65 / 130 MiB | 3 / 5.8 / 11.5 ms |
| Mixtral-8x22B | 1 / 2 / 4 | 56 / 112 / 224 MiB | 36 / 78 / 155 MiB | 5 / 9.5 / 19 ms |

- **Doubling k doubles everything:** allocation, peak and duration. The chart keeps its shape and only the scale changes, with the peak at about 65% to 70% of the tracked allocation.
- **It looks the same as doubling S,** because both double the tokens per expert slot.
- **Staging dominates** because each expert's intermediate is 2.7x (8x22B) to 3.5x (8x7B) wider than its input (I ÷ H).

### Qwen3-30B: a low, flat relay inside a fixed allocation

![Qwen3-30B, k=8](../qwen3-30b/report_qwen3-30b_files/charts/qwen3-30b_S1024_uniform_default_kmodel__live_memory_stacked.png)

- **Staging is a thin orange band,** because Qwen3-30B's intermediate is narrower than its input (I ÷ H = 0.375), the opposite of Mixtral.
- **The stages hand off as a relay:** blue early, a little orange in the middle, then a large green phase at the end. Each token gets 8 results back at full width, so the combine output becomes the largest buffer.
- **Live memory stays far below the allocation line** throughout.

| k | Tracked allocation | Peak live (approx.) | Pass length (approx.) |
|---|---|---|---|
| 4 | 152 MiB | 13 MiB | 1.8 ms |
| 8 | 152 MiB | 29 MiB | 1.9 ms |
| 16 | 152 MiB | 58 MiB | 2.1 ms |

- **The allocation is the same at every k,** because each slot is padded to one 128-row tile anyway.
- **Doubling k doubles live memory while the pass barely gets longer:** the tiles were already being computed, mostly as padding. This is the picture behind the speed results: FlashMoE loses at k=4 (mostly empty tiles) and wins most at k=16 (full tiles).

### Moonlight-16B (k=6): between the two

Moonlight looks like Qwen3-30B: a flat relay rather than a mountain, peaking at about 22 to 25 MiB against 86 MiB tracked, over about 1.4 ms. Staging is more visible than in Qwen3-30B because Moonlight's experts are wider (I ÷ H = 0.69), but it never builds up the way Mixtral's does.

### What the comparison shows

- **On Mixtral, k changes the scale, not the efficiency:** about half the allocation is live at peak at every k.
- **On the small-expert models, k changes how full the padded tiles are:** live memory grows inside a fixed allocation, and runtime stays nearly flat. Their memory waste and their speed results have the same cause, mostly empty tiles.
- **Every model leaves much of its allocation unused, for different reasons:** on Mixtral because the stages peak at different times, on Qwen3-30B and Moonlight mostly because of padding.
- **To complete Moonlight's row,** its traces need to be in the shared `FlashMoE/traces/` folder, then `scripts/run_model.sh moonlight-16b plots` draws the k=3 and k=12 charts.

## The baseline and how it compares with the paper's

The baseline ([moe_baseline.py](../../FlashMoE/bench/moe_baseline.py)) is a plain expert-parallel MoE layer in PyTorch, on the same
GPUs, shapes, tokens and routing as FlashMoE:

1. **Dispatch:** each GPU copies its routed tokens into fixed slots of EC rows per expert (`index_copy`), then one NCCL all-to-all sends every slot to the GPU that owns that expert.
2. **Experts:** for each local expert, all incoming rows (from every source GPU) go through `torch.addmm` with cuBLAS: gate and up projections fused into one GEMM, SiLU, then the down projection.
3. **Combine:** a second all-to-all sends results back, and `index_add` sums each token's k expert outputs with their router weights.

With default capacity, the timed path is captured in a CUDA graph and replayed, the same way FlashMoE is timed, so
neither number includes Python launch overhead. No-drop runs, whose shapes change with routing, are timed eagerly.

**Comparison with the FlashMoE paper (Qwen3-30B, ms per forward pass, A100s).**

| Tokens per GPU | 512 | 1,024 | 2,048 | 4,096 |
|---|---|---|---|---|
| FlashMoE, paper (8 GPUs) | 1.7 | 1.8 | 2.1 | 4.3 |
| FlashMoE, ours (4 GPUs) | 1.84 | 1.94 | 2.18 | 4.76 |
| Megatron, paper (8 GPUs) | 3.9 | 3.8 | 5.0 | 6.8 |
| Megatron, paper (1 GPU) | 3.20 | 3.32 | 3.92 | 5.03 |
| Our baseline, eager | 2.69 | 2.75 | 3.90 | 6.17 |
| Our baseline, CUDA graph (used everywhere above) | 1.49 | 2.17 | 3.72 | 6.01 |
| FlashMoE speedup, paper (vs. Megatron, 8 GPUs) | 2.3x | 2.1x | 2.4x | 1.6x |
| FlashMoE speedup, ours (vs. our baseline) | 0.81x | 1.12x | 1.71x | 1.26x |

- **FlashMoE reproduces:** our times are within 2% to 11% of the paper's, with 4 GPUs instead of 8.
- **The baseline is where the studies differ.** Run eagerly, our baseline lands close to the paper's Megatron numbers
  (about a 3 ms floor at small sizes). Capturing it in a CUDA graph removes the launch overhead of its 100+ small kernels
  (1.2 ms at 512 tokens), so our baseline is much stronger and FlashMoE's margin is smaller than the paper reports.
  Graph capture is a fair comparison because FlashMoE is timed the same way.

## Threats to validity

- **Baseline GEMMs.** The baseline runs one cuBLAS GEMM per local expert, not a grouped GEMM. A grouped GEMM would help
  the many-small-expert models (Qwen3, Moonlight) most, so FlashMoE's wins there are an upper bound.
- **Different GEMM code.** FlashMoE uses its own cuBLASDx tiles; the baseline uses cuBLAS. On Mixtral shapes cuBLAS
  reaches 215 to 234 TFLOPS against FlashMoE's effective 122 to 123, so part of Mixtral's gap is GEMM quality, not fusion.
- **Synthetic data.** Weights, tokens and routing are random; skew is set by a router bias. Memory depends only on
  shapes and routing counts, but real routing could be skewed in ways we did not test.
- **One layer, one node.** We time one MoE layer on 4 A100-40GB GPUs over NVLink. Multi-node (E4) did not run.
- **Repeats differ by model:** 1 seed (Mixtral-8x7B) to 50 (Mixtral-8x22B, Qwen3-30B); see Models and status.
- **Moonlight** runs without its shared experts and with softmax instead of sigmoid routing.

## Accuracy checks

| Model | FlashMoE outputs outside tolerance | Follow-up |
|---|---|---|
| Mixtral-8x7B | 0.0% | |
| Mixtral-8x22B | 0.0% | |
| Moonlight-16B | up to 1.31% | Independent PyTorch check: 0.36% relative RMS difference; a controlled combine test passed; 1 of 8.4 million values unexplained |
| Qwen3-30B | 1.5% to 1.7% | Not followed up; likely the same rounding effect as Moonlight (many experts summed per token in bf16) |

Timing is unaffected either way: FlashMoE does the same work.

## Gaps

- **Qwen3-235B:** a write-up of its E1 to E5 runs; only the adaptive-tile results are summarized here.
- **Adaptive tiles on Moonlight** (EC 48 and 96, so 64- and 128-row tiles), and with skewed routing for any model.
- **Mixtral at small S:** FlashMoE at S = 16 to 256 for both Mixtrals (the baseline already ran for these).
- **Moonlight in the allocator study.**
- **Real routing** for any model; all skew here is artificial.
- **Multi-node (E4)** for any model.

## How to add results

1. Run the model with [run_model.sh](../../FlashMoE/scripts/run_model.sh) (see [FLASHMOE_SETUP.md](../../notes/FLASHMOE_SETUP.md), section 3). CSVs land in `FlashMoE/results/`, traces in `FlashMoE/traces/`.
2. Add a row to **Models and status** and **Base configuration**, and a row to each experiment table you have.
3. Use FlashMoE ÷ baseline time for ratios, medians or means over repeats, and percentages of the whole allocation for memory, so rows stay comparable.
4. Update the opening paragraph if the new model changes the overall picture.

## Sources

| File | Contents |
|---|---|
| [mixtral-8x7b/report_mixtral-8x7b.md](../mixtral-8x7b/report_mixtral-8x7b.md) | Mixtral-8x7B E1 to E5, one seed (mr2466, 2026-12-04) |
| [mixtral-8x7b/report_mixtral-7B.md](../mixtral-8x7b/report_mixtral-7B.md) | Mixtral-8x7B earlier sweep, traces and memory analysis (sv554, 2026-11-05) |
| [mixtral-8x22b/report_mixtral-8x22b.md](../mixtral-8x22b/report_mixtral-8x22b.md) | Mixtral-8x22B E1 to E5, 50 repeats (sv554) |
| [moonlight/routed/full/moonlight-results.md](../moonlight/routed/full/moonlight-results.md) | Moonlight-16B E1 to E5, 20 repeats (sa2492) |
| [moonlight/shared/.../moonlight-shared-results.md](../moonlight/shared/shared-62554364/moonlight-shared-results.md) | Moonlight-16B with its two shared experts (sa2492) |
| [qwen3-30b/REPORT_qwen_30b_a3b.md](../qwen3-30b/REPORT_qwen_30b_a3b.md) | Qwen3-30B E1 to E5, 50 repeats (hd432, 2026-12-04) |
| [adaptive-tiles/README.md](../adaptive-tiles/README.md), `FlashMoE/results/tile_*.csv` | Adaptive-tile sweeps (sv554, 2026-12-06) |
| [allocator-study/allocator_study.md](../allocator-study/allocator_study.md) | What other allocators would save, from the traces |
| [e4-node-placement/E4_MULTINODE_HANDOFF.md](../e4-node-placement/E4_MULTINODE_HANDOFF.md) | Why multi-node doesn't run |
| [measurement-csvs.tar.gz](../../measurement-csvs.tar.gz) | All original result CSVs, including Qwen3-30B, Qwen3-235B and crossover runs |
