# FlashMoE memory study: Mixtral-8x22B results

The same questions as `report_mixtral-7B.md`, at Mixtral-8x22B shapes: how much GPU memory does FlashMoE reserve for one MoE layer, and how much of it holds useful data during a forward pass?

**Answer (S=1024, k=2, uniform routing, 4 GPUs):** FlashMoE reserves 160.6 MiB per GPU. At most 80.1 MiB (50%) holds live data at any moment, and 47.5 MiB (30%) on average. That's the same picture as 8x7B (51% and 31%), at a larger size.

Last updated 2026-12-04. All four single-node experiments (E1, E2, E3, E5) are complete: every timed configuration ran 50 times for FlashMoE and 50 times for the non-fused baseline, with one trace per configuration (50 for the base configuration). Weights and tokens are random. E4 (multi-node) is blocked; see `E4_MULTINODE_HANDOFF.md`.

**Across all four experiments, the non-fused baseline is 1.61x to 1.92x faster than FlashMoE, and FlashMoE uses about half its buffer memory at peak and under a third on average.**

## Experiment tracker

| Experiment | What changes | Status | Job | Log (in `FlashMoE/traces/`) |
|---|---|---|---|---|
| Check | Correctness at these shapes | Done: 0.0% error on all 4 GPUs | 61777231 | `8x22b_E1_20261122_001800.log` |
| E1 | Live vs. allocated, base setting | Done | 61777231 | `8x22b_E1_20261122_001800.log` |
| E2 | Tokens per GPU, S = 512, 1024, 2048, 4096; rerun with 50 repeats and baseline | Done | 61778259, 62633729 | `8x22b_E2_20261122_003401.log`, `finish_8x22b.log` |
| E3 | Routing skew, default vs. no-drop capacity, 50 repeats each (FlashMoE and baseline) | Done | 61780864 | `8x22b_E3_x50_20261122_011822.log` |
| E5 | Top-k, k = 1, 2, 4, 50 repeats each (FlashMoE and baseline) | Done | 62630741 | `finish_8x22b.log` |
| Repeats | Base configuration × 50: FlashMoE timed, traces, baseline | Done | 61779956 | `8x22b_E1_x50_20261122_010104.log` |
| Baseline | Non-fused layer, same configurations | Done for E1, E2, E3 and E5 (50 repeats each) | | |
| E4 | Multi-node | Blocked; see `E4_MULTINODE_HANDOFF.md` | | |

Each experiment runs on its own, one at a time. Check, E1 and E2 ran with `run_mixtral_8x22b_sweep.sh`; later experiments use the standard runner, which also runs the baseline and supports repeats (see [FLASHMOE_SETUP.md](../../notes/FLASHMOE_SETUP.md), section 3):

```bash
cd code/FlashMoE
FLASHMOE_ENV=<env> salloc -N 1 --gpus=4 -C "gpu&hbm40g" -A m4999 -q interactive -t 01:30:00 \
  srun -N 1 -n 1 --gpus-per-node=4 scripts/run_model.sh mixtral-8x22b E3
scripts/run_model.sh mixtral-8x22b plots   # login node, after the GPU run
```

## Charts

| Experiment | Chart file | Shows |
|---|---|---|
| E1 | `report_mixtral-8x22b_files/charts/live_memory_stacked.png` | Live memory over one forward pass, per GPU |
| E1 | `report_mixtral-8x22b_files/charts/live_memory.png` | Each buffer's live share of its own allocation, over time |
| E1 | `report_mixtral-8x22b_files/charts/token_flow.png` | Tokens from source GPU to expert and back, with drops |
| E1 | `report_mixtral-8x22b_files/charts/token_timeline.png` | Each 128-row tile's path through time, per GPU |
| E1 | `report_mixtral-8x22b_files/charts/extra_buffers.png` | Task queues over time, small buffers, capacity padding per slot |
| E1 | `report_mixtral-8x22b_files/charts/e1_memory.png` | Live vs. allocated per buffer class |
| E2, E5 | `report_mixtral-8x22b_files/charts/scaling.png` | Runtime and allocated memory against tokens routed, varying S (E2) and k (E5) |
| E1, E2 | `report_mixtral-8x22b_files/charts/memory_use.png` | Average live, peak live and allocated memory for every trace |
| Baseline | `report_mixtral-8x22b_files/charts/baseline.png` | FlashMoE vs. non-fused time, with p5 to p95 whiskers |
| E3 | `report_mixtral-8x22b_files/charts/routing.png` | Dropped tokens and runtime by routing level and capacity |
| All | `report_mixtral-8x22b_files/charts/mixtral-8x22b_<configuration>__*.png` | Per-trace charts for all 11 configurations: live memory (stacked and per buffer), token flow, tile timeline, small buffers |

All summary charts come from `FlashMoE/plots/moe_plot_model.py`.

## Setup

| Item | Value |
|---|---|
| Model shapes | H=6144, I=16384, E=8, k=2. One MoE layer, not the whole model |
| Input | 4096 random vectors in total (S=1024 per GPU), each 6144 values wide |
| Weights | Random. The real checkpoint is about 280 GB; buffer sizes depend on shapes, not weight values |
| Capacity | Default EC=256 per (source GPU, expert) slot, the same as 8x7B |
| Hardware | 1 Perlmutter node, 4 NVIDIA A100s (40 GB), NVLink |
| Kernel tiles | 128×128, the same as 8x7B |

Measurement is the same as for 8x7B: sm-profiler events inside the kernel, live bytes rebuilt offline by `moe_timeline.py`, buffer classes by `moe_buffers.py`. See `report_mixtral-7B.md` for the method.

## E1 results: live vs. allocated

MiB per GPU, averaged over the 4 GPUs.

| Buffer | Allocated | Peak live | Average live | Average ÷ allocated |
|---|---|---|---|---|
| Expert staging | 64 | 62.6 | 32.1 | 50% |
| Dispatch inbox | 24 | 23.5 | 12.7 | 53% |
| Combine output | 24 | 16.5 | 2.7 | 11% |
| Send regions (2) | 48 | Not tracked | Not tracked | Not tracked |
| Scheduler metadata | 0.59 | 0.12 | 0.05 | 9% |
| Symmetric/tensor bookkeeping | 0.02 | 0.02 | 0.02 | 100% (always resident) |
| **All** | **160.6** | **80.1** | **47.5** | **30%** |

**Compared with 8x7B** (same S, k, routing and capacity):

| | 8x7B | 8x22B | Ratio |
|---|---|---|---|
| Time per forward | 6.04 ms | 9.96 ms | 1.65x |
| Expert FLOPs per token | | | 1.71x |
| Allocated | 120.5 MiB | 160.6 MiB | 1.33x |
| Peak live | 61.0 MiB (51%) | 80.1 MiB (50%) | 1.31x |
| Average live | 37.9 MiB (31%) | 47.5 MiB (30%) | 1.25x |
| Send regions (unused on 1 node) | 32 MiB (27%) | 48 MiB (30%) | 1.5x |
| Tokens dropped | 2.08% | 2.31% | |
| NVSHMEM reservation | 3.6 GB | 3.6 GB | 1.0x |

- **The memory conclusion holds for both models:** about half the allocation is live at peak and about a third on average.
- **Buffers scale with H and I, not with the model's total size.** Inbox, combine and send regions grow with H (6144 / 4096 = 1.5x); staging grows with I (16384 / 14336 = 1.14x). That's why the total grows only 1.33x.
- **Runtime grows slightly less than the work.** 1.65x the time for 1.71x the FLOPs. Whether that means FlashMoE's GEMMs get relatively more efficient at larger shapes needs the baseline run.
- **The NVSHMEM reservation doesn't change with the model.** It's 3.6 GB for both, about 22 times the buffers here. It looks like a fixed NVSHMEM overhead, but that hasn't been confirmed.
- **Staging is nearly full at its peak** (62.0 to 63.3 MiB of 64 across GPUs, 97% to 99%). Combine output is again the most oversized tracked buffer.

**Capacity padding** (part of the three data buffers that holds no token):

| Buffer | Token rows | Tile tail | Untouched |
|---|---|---|---|
| Dispatch inbox | 23.46 MiB | 0.54 MiB | 0 |
| Expert staging | 62.57 MiB | 1.43 MiB | 0 |
| Combine output | 23.46 MiB | 0.54 MiB | 0 |

Padding totals 2.5 MiB, or 2.2% of these buffers, about the same share as 8x7B (2.1%).

![Live memory over time](report_mixtral-8x22b_files/charts/live_memory_stacked.png)

Each bar is a short slice of one forward pass, stacked in MiB. Times are with recording on, so the step looks longer (about 9.4 to 9.6 ms) than the timed run.

1. **0 to 0.5 ms:** tokens arrive and the inbox fills to about 23 MiB.
2. **Up to about 6.2 ms:** GEMM0 runs. Staging climbs steadily while the inbox drops in steps, as tiles finish all their GEMM0 work.
3. **From about 5.5 ms:** GEMM1 starts (5.48 to 5.58 ms across GPUs) and staging peaks just before 6 ms, then drains.
4. **About 6.2 ms to the end:** results reach combine output and are cleared soon after.

GEMM1 starts at about 58% of the traced step on every GPU. That's the same share as the matching 8x7B trace, so the larger shapes don't change the order of stages. The GPUs are more alike here than in 8x7B: their staging peaks differ by only 1.2 MiB.

### Token flow

![Token flow](report_mixtral-8x22b_files/charts/token_flow.png)

Each GPU starts with 1,024 tokens, so 8,192 expert assignments in total. 183 were dropped in the traced run (2.23%). Expert 7 shows exactly 1,024 tokens, meaning all four of its slots were full at 256. The timed run, with its own random seed, dropped 189 (2.31%).

![Tile timeline](report_mixtral-8x22b_files/charts/token_timeline.png)

![Extra buffers](report_mixtral-8x22b_files/charts/extra_buffers.png)

## E2 results: tokens per GPU

**Question:** how do runtime and memory change with S? Capacity stays at the default, S × k ÷ E, so EC grows with S.

![E2 and E5 scaling](report_mixtral-8x22b_files/charts/scaling.png)

| S | FlashMoE time (p5 to p95) | Baseline time | FlashMoE ÷ baseline | Dropped | Allocated (MiB) | Peak live (MiB) | Average live (MiB) | 8x7B time |
|---|---|---|---|---|---|---|---|---|
| 512 | 5.31 ms (5.26 to 5.33) | 3.19 ms | 1.66x | 3.10% | 80.5 | 36.2 (45%) | 21.4 (27%) | 3.31 ms |
| 1024 | 10.10 ms (10.02 to 10.13) | 6.25 ms | 1.62x | 2.18% | 160.6 | 80.1 (50%) | 47.5 (30%) | 6.04 ms |
| 2048 | 19.91 ms (19.78 to 19.97) | 12.20 ms | 1.63x | 1.53% | 320.9 | 159.6 (50%) | 93.3 (29%) | 11.91 ms |
| 4096 | 40.41 ms (40.07 to 40.50) | 24.09 ms | 1.68x | 1.16% | 641.4 | 327.1 (51%) | 191.4 (30%) | 23.75 ms |

Times and drops are medians of 50 runs. Live memory comes from one trace per size. Allocated includes the send regions. The 8x7B column is single runs from `report_mixtral-7B.md`.

- **Allocation is exactly proportional to S:** 80.5 MiB per 512 tokens per GPU.
- **Runtime is proportional to S** for both FlashMoE and the baseline: doubling S doubles the time, and the baseline stays 1.62x to 1.68x faster at every size.
- **Live memory stays at about half the allocation at peak and 30% on average** from S=1024 to 4096. S=512 is a little lower (45% and 27%).
- **8x22B takes 1.6x to 1.7x as long as 8x7B at every S,** close to the 1.71x ratio of expert FLOPs.
- **Fewer tokens drop at larger S,** from 3.10% to 1.16%: random routing evens out over more tokens while capacity stays at the average load.
- **The first E2 pass agrees** (single runs: 5.25, 9.84, 19.37 and 39.17 ms), within 1% to 3%.

![Live vs. allocated for every trace](report_mixtral-8x22b_files/charts/memory_use.png)

## E3 results: routing skew

**Question:** what happens when routing is uneven, and what does it cost to avoid dropping tokens? Default capacity is EC=256; no-drop is EC=S=1024. Skew is artificial, as for 8x7B: a bias on the router weights sets the target imbalance. Each configuration ran 50 times for FlashMoE and 50 times for the baseline.

![E3 routing](report_mixtral-8x22b_files/charts/routing.png)

| Routing | Capacity | Dropped | FlashMoE time (p5 to p95) | Baseline time | FlashMoE ÷ baseline | Allocated (MiB) | Peak live | Average live |
|---|---|---|---|---|---|---|---|---|
| Uniform | Default | 2.2% | 10.02 ms (9.93 to 10.04) | 6.23 ms | 1.61x | 160.6 | 80.1 (50%) | 47.5 (30%) |
| Mild | Default | 13.4% | 10.00 ms (9.93 to 10.04) | 6.18 ms | 1.62x | 160.6 | 69.6 (43%) | 41.5 (26%) |
| Heavy | Default | 45.9% | 9.86 ms (7.51 to 9.95) | 6.11 ms | 1.61x | 160.6 | 42.8 (27%) | 20.4 (13%) |
| Uniform | No-drop | 0% | 12.93 ms (12.22 to 14.09) | 6.73 ms | 1.92x | 641.4 | 81.4 (13%) | 44.2 (7%) |
| Mild | No-drop | 0% | 14.54 ms (12.84 to 16.42) | 8.02 ms | 1.81x | 641.4 | 82.1 (13%) | 37.7 (6%) |
| Heavy | No-drop | 0% | 18.93 ms (17.51 to 27.47) | 10.97 ms | 1.73x | 641.4 | 84.5 (13%) | 38.5 (6%) |

Times and drops are medians of 50 runs. Live memory comes from one trace per configuration, so it carries the ±4% noise measured above. Imbalance (busiest expert ÷ average) was 1.04, 1.50 and 3.00 for uniform, mild and heavy.

- **The 8x7B pattern holds.** At default capacity, skew drops tokens (2% → 13% → 46%) while runtime stays near 10 ms, because capacity caps every GPU's tiles. At no-drop capacity, nothing drops but runtime rises with skew (12.9 → 14.5 → 18.9 ms) and memory is 4x.
- **The baseline wins everywhere, by more at no-drop** (1.73x to 1.92x, against 1.61x at default). No-drop capacity hurts FlashMoE more: its fixed slots are mostly padding, and it still runs whole tiles.
- **Runtime under heavy skew depends on where the hot experts sit.** Heavy no-drop ranges from 17.5 to 27.5 ms over 50 runs, and the baseline from 9.4 to 15.6 ms. When the hot experts land on the same GPU, that GPU gets most of the work and everyone waits for it. Expert placement or replication would cut this tail.
![Heavy skew, no-drop: live memory per GPU](report_mixtral-8x22b_files/charts/mixtral-8x22b_S1024_heavy_nodrop_kmodel__live_memory_stacked.png)

**One trace shows the placement effect directly.** In this heavy no-drop trace, GPU 2 holds both hot experts: it works for about 26 ms with up to about 215 MiB live, while GPUs 0 and 3 finish in about 4 ms and GPU 1 in about 11 ms. The layer ends when GPU 2 does. (Trace times run longer than timed runs because recording slows the kernel.)

- **Heavy skew at default capacity sometimes runs faster** (p5 7.5 ms). Runtime follows the busiest GPU's tile count. A cold expert's slots need one tile or none, so when every GPU holds at least one cold expert, the busiest GPU has fewer than its 16-tile cap: 12 tiles at about 0.62 ms each is 7.5 ms. When two busy experts share a GPU, it hits 16 tiles and about 10 ms.
- **No-drop capacity leaves memory almost empty:** peak live is 13% of the allocation and average live 6% to 7%, in every routing case. See `allocator_study.md` for what a different allocator would save.
- **Compared with 8x7B** (single runs): no-drop time was 7.60 / 9.79 / 12.25 ms there, so 8x22B takes 1.5x to 1.7x as long, in line with E2.

## E5 results: experts per token (k)

**Question:** what changes when each token goes to more experts? k = 1, 2 (Mixtral's own) and 4, at S=1024, uniform routing, default capacity. Capacity is S × k ÷ E, so it grows with k.

| k | FlashMoE time (p5 to p95) | Baseline time | FlashMoE ÷ baseline | Dropped | Allocated (MiB) | Peak live (MiB) | Average live (MiB) |
|---|---|---|---|---|---|---|---|
| 1 | 5.34 ms (5.29 to 5.36) | 3.19 ms | 1.68x | 3.56% | 80.5 | 36.9 (46%) | 22.1 (27%) |
| 2 | 10.15 ms (10.12 to 10.18) | 6.25 ms | 1.62x | 2.17% | 160.6 | 80.1 (50%) | 47.5 (30%) |
| 4 | 19.91 ms (19.82 to 19.95) | 12.15 ms | 1.64x | 1.23% | 320.9 | 162.5 (51%) | 95.8 (30%) |

Times and drops are medians of 50 runs; live memory comes from one trace per k (k=2 is the base trace).

- **Doubling k does exactly what doubling S does.** k=1 at S=1024 matches S=512 at k=2 (5.34 vs. 5.31 ms, both 80.5 MiB), and k=4 matches S=2048 (19.91 vs. 19.91 ms, both 320.9 MiB). Runtime and memory depend only on tokens routed, S × k. In the scaling chart above, the E5 squares sit on the E2 line.
- **The baseline stays 1.62x to 1.68x faster** at every k.
- **More experts per token drop fewer tokens** (3.56% → 2.17% → 1.23%), for the same reason as larger S: more assignments per expert even out.
- **Live memory is the same share of the allocation** as in E2: about half at peak and 27% to 30% on average.

## Repeats: how much do the numbers vary?

**The base configuration ran 50 times** (S=1024, k=2, uniform routing, default capacity), each repeat with its own random tokens and routing. FlashMoE timing, traces and the baseline each got 50 repeats, all in about 5 minutes on one node (`REPEATS=50 TRACE_REPEATS=50 scripts/run_model.sh mixtral-8x22b E1`).

| Metric | Median | p5 to p95 | Spread around the median |
|---|---|---|---|
| FlashMoE time per forward | 10.03 ms | 9.92 to 10.07 ms | about ±0.8% |
| Baseline time per forward | 6.24 ms | 6.18 to 6.25 ms | about ±0.6% |
| FlashMoE ÷ baseline | 1.61x | | |
| Tokens dropped | 2.18% | 1.80% to 2.61% | |
| Imbalance (busiest expert ÷ average) | 1.04 | 1.02 to 1.06 | |
| Peak live memory | 77.8 MiB (48%) | 72.8 to 79.7 MiB (45% to 50%) | about ±4% |
| Average live memory | 46.3 MiB (29%) | 45.0 to 47.1 MiB (28% to 29%) | about ±2% |

Percentages are of the 160.6 MiB allocation. Times come from the timed repeats, memory from the trace repeats.

![FlashMoE vs. baseline](report_mixtral-8x22b_files/charts/baseline.png)

- **Runtime barely varies,** under 1% either way. So every runtime difference in this report, from the 1.6x gap to the baseline to the scaling with S, is far larger than the noise.
- **The baseline is 1.61x faster than FlashMoE at 8x22B shapes,** compared with 1.53x for 8x7B at the same S. FlashMoE's larger GEMMs don't close the gap.
- **Peak live memory varies about ±4%,** so differences in peak smaller than about 5% between configurations shouldn't be claimed. Average live memory is steadier, about ±2%.
- **The single E1 trace sits at the top of the range:** its peak (80.1 MiB) is just above the 50-run p95. The conclusion holds either way: about half the allocation is live at peak, and under a third on average.
- **The single timed runs agree:** E1 gave 9.96 ms and E2 at S=1024 gave 9.84 ms. The repeats time 32 forward passes per CUDA graph instead of 128, which may explain why E2's single run sits just below p5.
- **All 50 repeats ran on one node in one process.** They cover routing randomness and run-to-run noise, not differences between nodes (an 8x7B trace once ran 25% slower on another job). Separate jobs on different nodes would test that.

Data: `results/E1_mixtral-8x22b_rep.csv`, `results/baseline_mixtral-8x22b_rep.csv`, `results/traces_mixtral-8x22b_rep.csv`, traces in `traces/mixtral-8x22b_S1024_uniform_default_kmodel_x50/`, distributions in `results/mixtral-8x22b_repeats_summary.csv`.

## Data files

All in `FlashMoE/`:

| File | Contents |
|---|---|
| `results/check_mixtral-8x22b.csv` | Correctness check |
| `results/E1_mixtral-8x22b.csv` | E1 timed run |
| `results/E2_mixtral-8x22b.csv` | E2 timed runs |
| `results/E2_mixtral-8x22b_rep.csv`, `results/E3_mixtral-8x22b_rep.csv`, `results/E5_mixtral-8x22b_rep.csv` | Timed repeats for E2, E3 and E5 |
| `results/baseline_mixtral-8x22b_rep.csv` | Baseline repeats for every configuration (also holds S=16 to 256 from the paused crossover sweep) |
| `results/traces_mixtral-8x22b.csv` | Harness rows for every 8x22B trace |
| `results/mixtral-8x22b_timelines.csv` | Per-GPU peaks and stage times from each trace |
| `results/mixtral-8x22b_buffers.csv`, `results/mixtral-8x22b_padding.csv` | Buffer classes and capacity padding |
| `traces/mixtral-8x22b_S1024_uniform_default_kmodel/` | The base trace, also used for the defaults of E2, E3 and E5 |
| `traces/mixtral-8x22b_S{512,2048,4096}_uniform_default_kmodel/` | E2 traces |
| `traces/mixtral-8x22b_S1024_{uniform,mild,heavy}_{default,nodrop}_kmodel/` | E3 traces |
| `traces/mixtral-8x22b_S1024_uniform_default_k{1,4}/` | E5 traces |
