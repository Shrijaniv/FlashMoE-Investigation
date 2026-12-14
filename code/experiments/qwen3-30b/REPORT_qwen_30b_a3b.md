# FlashMoE on Qwen3-30B-A3B: results

One MoE layer at Qwen3-30B-A3B shapes on one Perlmutter node (4× A100 40 GB, NVLink). Run on 2026-12-04 with `FlashMoE/scripts/run_model.sh qwen3-30b` for the correctness check, E1, E2, E3 and E5. Every timed configuration ran 50 times for FlashMoE and 50 times for the non-fused baseline, with one trace per configuration. Weights and tokens are random. E4 (multi-node) wasn't run; see `E4_MULTINODE_HANDOFF.md`.

**Main results**

- **Speed:** FlashMoE takes 0.58x to 0.89x the baseline's time in 9 of 11 configurations. It is slower only when each expert slot holds 32 tokens (S=512, or k=4): 1.24x and 1.27x. For Mixtral-8x22B it was the other way round: the baseline was 1.61x to 1.92x faster (team12 `report_mixtral-8x22b.md`).
- **Memory:** at the base configuration FlashMoE reserves 280 MiB per GPU. At most 32 MiB (11.5%) holds live data at once, and 19 MiB (6.6%) on average. Mixtral-8x22B used 50% at peak and 30% on average.
- **Why so little is used:** 128 of the 280 MiB are send regions, which only traffic between nodes uses. Each expert slot holds 64 tokens but is rounded up to a 128-row tile, so at most half of it can ever fill.
- **No-drop capacity costs 8x the memory** (2240 MiB) to drop 0% of tokens, and runs 24% slower. Under 2% of that memory is ever live.
- **Accuracy caveat:** 1.5% to 1.7% of FlashMoE's output values fall outside tolerance of its reference kernel (the check's limit is 0.5%; Mixtral is 0%). The team's 2026-11-22 check of qwen3-30b gave the same. Timing and memory aren't affected, but look into this before using FlashMoE's outputs.

## Setup

| Item | Value |
|---|---|
| Model shapes | H=2048, I=768, E=128 experts, k=8, from the Hugging Face `config.json`. One MoE layer; FlashMoE has no shared experts |
| Tokens | S=1024 per GPU (4096 in total) unless stated |
| Capacity | Default EC = S × k ÷ E = 64 token rows per (source GPU, expert) slot, rounded up to whole 128-row tiles |
| Hardware | 1 node, 4 A100 40 GB (`-C gpu&hbm40g`) |
| Repeats | 50 per configuration, each with a new seed (new tokens and routing, same weights) |
| Times | Medians of 50 runs, router not included. Baseline: CUDA-graph time; eager time for no-drop, which has no graph version |

## Speed

![FlashMoE vs. non-fused baseline](report_qwen3-30b_files/charts/baseline.png)

| Exp. | Setup (S=1024, k=8, uniform unless stated) | EC (slot rows) | FlashMoE, ms (p5 to p95) | Baseline, ms | FlashMoE ÷ baseline | Dropped |
|---|---|---|---|---|---|---|
| E1 | Base | 64 (128) | 1.94 (1.93 to 1.94) | 2.17 | 0.89x | 5.2% |
| E2 | S=512 | 32 (128) | 1.84 (1.84 to 1.85) | 1.49 | **1.24x** | 7.1% |
| E2 | S=2048 | 128 | 2.18 (2.17 to 2.18) | 3.72 | 0.59x | 3.9% |
| E2 | S=4096 | 256 | 4.76 (4.74 to 4.77) | 6.01 | 0.79x | 3.0% |
| E3 | Mild skew | 64 (128) | 1.93 (1.92 to 1.93) | 2.17 | 0.89x | 10.0% |
| E3 | Heavy skew | 64 (128) | 1.86 (1.85 to 1.87) | 2.17 | 0.86x | 34.8% |
| E3 | No-drop | 1024 | 2.40 (2.39 to 2.40) | 3.68 (eager) | 0.65x | 0% |
| E3 | Mild skew, no-drop | 1024 | 2.39 (2.38 to 2.40) | 3.66 (eager) | 0.65x | 0% |
| E3 | Heavy skew, no-drop | 1024 | 2.75 (2.67 to 2.89) | 3.72 (eager) | 0.74x | 0% |
| E5 | k=4 | 32 (128) | 1.87 (1.87 to 1.88) | 1.48 | **1.27x** | 7.3% |
| E5 | k=16 | 128 | 2.16 (2.16 to 2.17) | 3.71 | 0.58x | 3.5% |

- **FlashMoE's time barely moves while the work grows 4x.** From EC=32 to EC=128, where every slot is padded to 128 rows, it goes from 1.84 to 2.18 ms. It jumps to 4.76 ms at EC=256. The baseline grows with the tokens: 1.49, 2.17, 3.72 and 6.01 ms. So FlashMoE loses when slots are mostly padding and gains most when they are full (0.58x to 0.59x at EC=128). This fits FlashMoE's cost being set by the padded slot size, but that hasn't been confirmed.
- **Routing skew at default capacity changes little.** The busiest expert gets 1.2x (uniform), 1.5x (mild) and 3.0x (heavy) the average load. Heavy skew is even slightly faster (1.86 ms) because 35% of the tokens are dropped. The baseline stays at 2.17 ms.
- **No-drop capacity** makes FlashMoE 24% slower than default capacity under uniform routing, and heavy skew adds another 15%. The no-drop ratios compare against the baseline's eager time, which is slower than its graph time, so they favour FlashMoE.
- **The spread between runs is small:** p5 to p95 is within 1% everywhere except heavy skew with no-drop. The base configuration also ran in E2, E3 and E5 and gave 1.92 to 1.94 ms each time.

## Memory

![Live vs. allocated memory for every trace](report_qwen3-30b_files/charts/memory_use.png)

MiB per GPU, mean over the 4 GPUs, one trace per configuration. Allocated includes the two send regions.

| Setup | EC (slot rows) | Allocated | Peak live | Average live |
|---|---|---|---|---|
| S=512 | 32 (128) | 280 | 15.5 (5.5%) | 9.3 (3.3%) |
| S=1024, base | 64 (128) | 280 | 32.2 (11.5%) | 18.6 (6.6%) |
| S=2048 | 128 | 280 | 60.6 (21.6%) | 35.1 (12.6%) |
| S=4096 | 256 | 560 | 129.9 (23.2%) | 74.4 (13.3%) |
| k=4 | 32 (128) | 280 | 15.4 (5.5%) | 8.9 (3.2%) |
| k=16 | 128 | 280 | 60.1 (21.5%) | 35.0 (12.5%) |
| Mild skew | 64 (128) | 280 | 29.0 (10.4%) | 17.6 (6.3%) |
| Heavy skew | 64 (128) | 280 | 21.4 (7.6%) | 13.3 (4.8%) |
| No-drop | 1024 | 2240 | 32.7 (1.5%) | 17.8 (0.8%) |
| Mild skew, no-drop | 1024 | 2240 | 32.7 (1.5%) | 18.4 (0.8%) |
| Heavy skew, no-drop | 1024 | 2240 | 37.2 (1.7%) | 18.5 (0.8%) |

- **The base allocation is 280 MiB:** dispatch inbox 64, expert staging 24, combine output 64, and 128 MiB of send regions. The send regions are 46% of the total and aren't used on one node; for Mixtral-8x22B they were 30%.
- **The allocation stays at 280 MiB from S=512 to S=2048** because the slots stay at 128 rows. It doubles at S=4096, when EC reaches 256.
- **Rounding sets a ceiling on how full the slots can get.** The dispatch inbox peaks at 23% of its size at EC=32 (ceiling 25%), 47% at EC=64 (ceiling 50%), and 86% to 88% at EC=128 (ceiling 100%).
- **No-drop memory is almost all empty:** 2240 MiB reserved for a peak of 33 to 37 MiB.

![Live memory over one forward pass, base configuration](report_qwen3-30b_files/charts/qwen3-30b_S1024_uniform_default_kmodel__live_memory_stacked.png)

In the base configuration the three buffers fill one after another: the inbox first, staging in the middle, the combine output at the end. They are never full at the same time, so live data peaks at about 32 MiB per GPU against 152 MiB of tracked buffers.

## What a different allocator would need

![Memory each allocator would need](report_qwen3-30b_files/charts/allocator_memory_qwen3-30b.png)

This chart replays the traces with `moe_allocator_sim.py`. Dropping the send regions brings the base configuration to 152 MiB. One pool shared by inbox, staging and combine would need 32 MiB, 88% less than today. Across all configurations that pool needs 16 to 138 MiB, against 280 to 2240 MiB today (75% to 99% less). These are lower bounds: each comes from one run, so they include no headroom for less favourable routing.

## Caveats

- **Accuracy:** see the main results. The baseline's own check reported a relative error of about 0.007; it measures error differently, so the two can't be compared.
- **Missing breakdowns for E > 8:** `moe_buffers.py` and the small-buffers chart in `moe_plot_flow.py` don't support more than 8 experts. So there is no breakdown of scheduler metadata or bookkeeping, and no capacity-padding table.
- **One trace per configuration**, so the memory numbers have no spread between runs.
- **The baseline's base configuration ran four times** (E1, E2, E3, E5). `results/qwen3-30b_repeats_summary.csv` averages those runs repeat by repeat and still shows n=50. All four agree to within 0.01 ms.
- **Random weights.** Real routing wasn't tested.

## Data files

| File | Contents |
|---|---|
| `FlashMoE/results/E1_qwen3-30b_rep.csv` … `E5_qwen3-30b_rep.csv` | FlashMoE timed repeats, one row per GPU per repeat |
| `FlashMoE/results/baseline_qwen3-30b_rep.csv` | Baseline repeats from all experiments |
| `FlashMoE/results/check_qwen3-30b.csv` | Correctness check |
| `FlashMoE/results/qwen3-30b_repeats_summary.csv` | Medians, p5 and p95 over repeats |
| `FlashMoE/results/qwen3-30b_timelines.csv` | Per-trace buffer peaks, averages and phase times |
| `FlashMoE/results/qwen3-30b_allocator_memory.csv`, `_allocator_drops.csv` | Allocator replay |
| `FlashMoE/traces/qwen3-30b_*/` | One trace per configuration |
| `report_qwen3-30b_files/charts/` | All charts, including per-trace token flow and tile timelines |
| `log_check.log`, `log_E1.log` … `log_E5.log`, `log_plots.log` | Console output of each run |
