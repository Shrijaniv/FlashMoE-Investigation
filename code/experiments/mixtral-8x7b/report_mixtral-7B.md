# FlashMoE memory study: preliminary Mixtral-8x7B results

How much GPU memory does FlashMoE reserve for one MoE layer, and how much of it holds useful data during a forward pass?

**Answer for Mixtral-8x7B (S=1024, k=2, uniform routing, 4 GPUs):** FlashMoE reserves 120.5 MiB per GPU: 120 MiB of data buffers and 0.47 MiB of bookkeeping and scheduler state. At most 61.0 MiB (51%) of the data buffers holds live data at any moment, and 37.8 MiB (32%) on average.

**Against a normal MoE layer on the same hardware, FlashMoE was slower:** a non-fused baseline ran 1.5 to 1.8 times faster in every configuration, mainly because its expert GEMMs ran at 69% of A100 peak, while FlashMoE as a whole reached 38%.

This report covers E1, E2, E3 and E5 on Mixtral-8x7B, plus the non-fused baseline. E4 (2 nodes) and the other four models weren't run. Results are preliminary: nearly every configuration has one timed run and one trace, on random weights and tokens. The input is random vectors, not text prompts.

## Main conclusions

1. **Live memory averages a third of the allocation or less.** That holds in every configuration, from 7% to 33%. At peak, 13% to 56% is live, averaged over the GPUs.
2. **Allocated memory follows the tokens routed (S × k), and runtime follows the busiest GPU's tile count.** Allocation is exactly proportional to S × k. Runtime is about 0.37 ms per 128-row tile on the busiest GPU across all 11 traces. With uniform routing that matches tokens routed: S and k give the same time at equal S × k (3.31 vs. 3.28 ms, and 11.91 vs. 11.89 ms). Under skew or no-drop capacity, tiles and tokens separate.
3. **Skew causes heavy token loss at default capacity.** Dropped tokens rise from 2.4% to 14.1% to 44.9% as routing gets more skewed, while runtime stays near 6 ms, because EC=256 caps a GPU at 16 tiles.
4. **Avoiding drops is expensive.** No-drop capacity uses 4x the memory (480 vs. 120 MiB) and runtime rises to 12.25 ms under heavy skew. Even the busiest GPU peaks at only about a quarter of that allocation, and about 75% of the inbox, staging and combine space is capacity padding.
5. **27% of the allocation serves a path one node can't use.** Send regions are reserved at every size, but only traffic between nodes uses them.
6. **Bookkeeping and scheduler state barely matter at this size.** They total 0.47 MiB, or 0.4% of the allocation, and 95% of that is task queues.
7. **At these shapes, a non-fused baseline beat FlashMoE.** It was 1.47 to 1.81 times faster in all 11 configurations. Communication is only about 12% of the baseline's time at default capacity, so hiding it saves less than FlashMoE's slower GEMMs cost. This applies to Mixtral-8x7B shapes on one A100 node, not to every model.
8. **Live memory varies between repeats.** Two traces of the base configuration peaked at 61.0 and 64.6 MiB, so differences of a few percent between configurations shouldn't be over-read.

## Charts for the poster

| Experiment | Chart file | Shows |
|---|---|---|
| E1 | `report_mixtral-7B_files/charts/E1_mixtral-8x7b.png` | Live vs. allocated memory per buffer |
| E1 | `report_mixtral-7B_files/charts/live_memory_stacked.png` | Live memory over one forward pass, per GPU |
| E1 | `report_mixtral-7B_files/charts/token_flow.png` | Tokens from source GPU to expert and back, with drops |
| E1 | `report_mixtral-7B_files/charts/token_timeline.png` | Each 128-row tile's path through time, per GPU |
| E1 | `report_mixtral-7B_files/charts/extra_buffers.png` | Task queues over time, small buffers, capacity padding per slot |
| E2, E5 | `report_mixtral-7B_files/charts/E2_E5_scaling.png` | Runtime and allocated memory against tokens routed |
| E3 | `report_mixtral-7B_files/charts/E3_routing.png` | Dropped tokens and runtime by routing level and capacity |
| E1, E2, E3, E5 | `report_mixtral-7B_files/charts/memory_use.png` | Average live, peak live and allocated memory for every configuration |
| Baseline | `report_mixtral-7B_files/charts/baseline_comparison.png` | FlashMoE vs. non-fused time for every configuration |

## Background

**Mixture of Experts (MoE):** in an MoE layer, each token goes to only k of E expert networks, chosen by a small router. Mixtral-8x7B has E=8 experts and k=2. The experts are spread across GPUs, so tokens must travel to their experts and the results must travel back.

**FlashMoE:** it runs this whole sequence inside one persistent CUDA kernel. GPUs write directly into each other's memory, and work is scheduled tile by tile, so communication overlaps with compute.

**Why memory is hard to see:** FlashMoE allocates all its buffers once at startup and allocates nothing during the forward pass. Tools like `nvidia-smi` therefore show a flat line. To see what's used, you have to watch inside the kernel.

**"Live" here means** the part of a fixed buffer holding data that's still needed. Allocated memory is the buffer's size. The gap between them is the question E1 asks.

## How a token moves through memory

| Step | What happens | Buffer |
|---|---|---|
| 1. Dispatch | The source GPU writes tokens into the expert GPU's inbox over NVLink | Dispatch inbox, on the expert's GPU |
| 2. GEMM0 | First expert matrix multiply, with SiLU gating | Reads inbox, writes staging |
| 3. GEMM1 | Second expert matrix multiply | Reads staging, writes straight into the source GPU's combine buffer |
| 4. Combine | The source GPU weights and sums each token's k expert results | Reads combine output, writes the final output |

## Setup

These are the E1 settings and the defaults for the other experiments. E2, E3 and E5 each change only what their section says.

| Item | Value |
|---|---|
| Model shapes | H=4096, I=14336, E=8, k=2. One MoE layer, not the whole model |
| Input | No text prompts. 4096 random vectors in total (S=1024 per GPU), each 4096 values wide, fed straight into the MoE layer |
| Routing | Uniform, random tokens and random weights |
| Capacity | Default: EC=256, the most tokens one GPU can send to one expert. Each GPU and expert pair gets a fixed slot of that many rows |
| Hardware | 1 Perlmutter node, 4 NVIDIA A100s (40 GB) linked by NVLink |
| Kernel tiles | 128×128, 216 thread blocks on 108 SMs |

Random weights are fine for this question: buffer sizes depend on shapes, and live bytes depend on how many tokens reach each expert, not on weight values.

## How it was measured

**1. Recording inside the kernel.** We added event recording using sm-profiler, which timestamps events with the GPU's `globaltimer`. Each event also stores which expert, source GPU and tile it belongs to.

**2. One recorded forward pass per GPU,** after 3 unrecorded warm-up passes. This produced 3,680 events per GPU.

**3. Rebuilding live memory offline.** `moe_timeline.py` turns events into live bytes over time:

| Buffer | Becomes live when | Is freed when |
|---|---|---|
| Dispatch inbox | The arrival signal is seen | The last GEMM0 of that 128-row tile ends |
| Expert staging | Each GEMM0 tile ends | The last GEMM1 of that 128-row tile ends |
| Combine output | The arrival signal is seen | The combine task for that tile ends |

Time-averaged use = ∫live(t)dt ÷ (allocated × step time).

**4. Clocks.** GPU clocks aren't synchronized. Each buffer's changes are recorded on the GPU that owns it, so we never compare timestamps across GPUs.

## E1 results: live vs. allocated

![E1 live vs. allocated](report_mixtral-7B_files/charts/E1_mixtral-8x7b.png)

Each bar's full length is that buffer's allocation. Values are MiB per GPU, averaged over the 4 GPUs.

| Buffer | Allocated | Peak live | Average live | Average ÷ allocated |
|---|---|---|---|---|
| Expert staging | 56 | 51.6 | 28.1 | 50% |
| Dispatch inbox | 16 | 15.7 | 8.2 | 51% |
| Combine output | 16 | 10.2 | 1.6 | 10% |
| Send regions (2) | 32 | Not tracked | Not tracked | Not tracked |
| Scheduler metadata | 0.45 | 0.10 | 0.04 | 9% |
| Symmetric/tensor bookkeeping | 0.02 | 0.02 | 0.02 | 100% (always resident) |
| **All** | **120.47** | **61.0** | **37.9** | **31%** |

Totals are taken on one clock across all tracked buffers, with send regions taken as empty (see Limitations). Tables for E2, E3 and E5 count the three data buffers only, which gives 37.8 MiB (32% of 120).

Per-GPU ranges: inbox peak 15.4 to 15.9 MiB, staging peak 47.4 to 55.0 MiB, combine peak 5.4 to 15.0 MiB.

**What's in the two small classes** (bytes per GPU):

| Class | Buffer | Bytes | What it holds |
|---|---|---|---|
| Scheduler metadata | Task queues (`tQ`, `pTq`) | 468,992 | One 64-byte task per unit of work |
| | `tqs`, `statusQueue`, `stateNumbers` | 2,796 | Per-block state, sized by the 216 blocks |
| | Combine bitmaps | 896 | Which tiles have been produced and consumed |
| | `gTqHeads`, `tileSync`, `dispatchSync` | 160 | Counters |
| Symmetric/tensor bookkeeping | `tokenIndices` | 16,384 | Which token and weight each slot row belongs to |
| | `signals` | 4,160 | Arrival flags, in NVSHMEM symmetric memory |
| | `pel`, `pli`, `eli`, `lxi` | 424 | Expert and peer lookup tables |
| | `ecGuards` | 32 | Router capacity counters |

The task queues are 95% of this small-buffer memory. Each forward pass writes 2,816 tasks (1,792 GEMM0, 512 GEMM1, 512 combine). The queues peak when all the GEMM0 tasks have been written and nearly one per processor block (215 blocks) has started. That leaves about 1,580 waiting, or 99 KiB of the 458 KiB. The queues are sized for the worst case rather than for what a run uses. At no-drop capacity this class grows to 1.0 MiB.

**Capacity padding** isn't a separate allocation. It's the part of the three data buffers that holds no token, so don't add it to them. Every slot (one source GPU and one expert) has room for 256 rows:

| Buffer | Token rows | Tile tail | Untouched | Peak counting whole tiles |
|---|---|---|---|---|
| Dispatch inbox | 15.67 MiB | 0.33 MiB | 0 | Not applicable |
| Expert staging | 54.84 MiB | 1.16 MiB | 0 | 52.6 MiB |
| Combine output | 15.67 MiB | 0.33 MiB | 0 | 10.5 MiB |

- **Tile tail:** rows between the last token and the next multiple of 128. From reading the code: GEMMs run on whole tiles, so staging and combine tails are really written, and GEMM1 sends combine tails over NVLink. Dispatch copies only routed tokens, so inbox tails are read but never written. Row counts come from the trace; these write paths weren't observed directly.
- **Untouched:** rows nothing reads or writes. It's 0 here because every slot received more than 128 tokens, so all of them use both row tiles.
- **Total padding is 1.83 MiB, or 2.1% of these three buffers.** It's this small only because default capacity matches the average load. It reaches about 46% in the heavy default trace and about 75% at no-drop capacity (see E3).
- **Padding and dropped tokens happen together.** Expert 5's four slots are all at the 256 cap, while expert 4's hold 224 to 256 tokens. Capacity is fixed per slot, so a full slot can't use another slot's free rows, and 2.08% of tokens were dropped in this run.

![Live memory over time](report_mixtral-7B_files/charts/live_memory_stacked.png)

Each bar is about 0.25 ms of one forward pass, stacked in MiB. Times here are with recording on.

1. **0 to 0.3 ms:** tokens arrive and the inbox fills.
2. **0.1 to about 4 ms:** GEMM0 runs. Staging climbs steadily. The inbox drops in steps, because a tile frees only when all 112 of its GEMM0 tasks are done.
3. **About 2 to 5.7 ms:** GEMM1 runs, overlapping GEMM0. It starts at 1.9 ms on GPU 1 and 3.3 ms on GPU 0. Staging frees as tiles finish.
4. **About 2.6 ms to the end:** combine output arrives and is cleared soon after, so it stays small.

### Token flow

![Token flow](report_mixtral-7B_files/charts/token_flow.png)

Counts come from the kernel's arrival events. Each GPU starts with 1,024 tokens, and k=2 makes that 2,048 expert assignments, or 8,192 in total. 8,022 reach an expert and 170 are dropped, which matches the harness's separate count exactly.

![Tile timeline](report_mixtral-7B_files/charts/token_timeline.png)

The trace records tiles, not single tokens, so each row is one 128-row tile. Each panel uses that GPU's own clock, with recording on.

- **Tiles run in groups, side by side.** Each GPU works on a few tiles first, then the rest together, so GEMM0 lasts 0.9 to 3.1 ms per tile depending on its group.
- **Finished tiles can wait in staging.** The longest wait between a tile's GEMM0 and GEMM1 was 1.7 to 2.3 ms per GPU, while the median was 0.6 to 0.8 ms.
- **Early GEMM1 lowers the staging peak.** In this trace, GPUs where GEMM1 started earlier peaked lower: 1.9 ms gave 47.4 MiB, 2.7 ms gave 49.3 MiB, and 3.3 ms gave 54.6 to 55.0 MiB. That's four points from one trace, so it's an observation, not a tested cause.
- **Results first reach combine 2.6 to 4.5 ms in, depending on the GPU,** and wait there until a combine task starts. Those tasks first start between 3.6 and 5.1 ms.

### Other buffers

![Extra buffers](report_mixtral-7B_files/charts/extra_buffers.png)

The top row shows tasks waiting in the queues against their 458 KiB allocation. The lower left shows every small buffer's size, and the lower right shows free rows in each capacity slot.

## What it means

- **The buffers aren't far oversized at their peak in this setup.** The inbox reaches 98% of its size, and staging reaches 85% to 98% depending on the GPU. The waste is in time: on average they're about half empty.
- **The near-full peak comes partly from the capacity setting.** Default capacity equals the average load per expert (2048 assignments ÷ 8 experts = 256). With uniform routing, most slots fill to that limit, and anything over it is dropped: 2.08% of tokens in this run. So the peak doesn't prove the buffers are the right size for any routing, and E3 shows they aren't under skew.
- **Buffers peak at different times.** Adding the per-buffer peaks gives 77.4 MiB, but the real combined peak is 61.0 MiB, because data moves through the stages rather than sitting in all of them at once.
- **Combine output is the most oversized tracked buffer.** It averages 1.6 of 16 MiB.
- **32 MiB is reserved for a path one node can't use.** The heap formula always includes send regions, which only serve traffic between nodes. That's 27% of the allocation here.
- **Scale:** these buffers are small next to the weights. Each GPU holds 2 experts, about 672 MiB, for this one layer. The buffers grow with S and k, so the gap in MiB grows at larger sizes, as E2 and E5 show.

## E2 results: tokens per GPU

**Question:** how do runtime and memory change with S? Capacity stays at S/4, so EC grows with S.

![E2 and E5 scaling](report_mixtral-7B_files/charts/E2_E5_scaling.png)

| S | Time per forward | Dropped | Allocated (MiB) | Peak live (MiB) | Average live (MiB) |
|---|---|---|---|---|---|
| 512 | 3.31 ms | 3.39% | 60 | 30.8 (51%) | 17.9 (30%) |
| 1024 | 6.04 ms | 2.00% | 120 | 61.0 (51%) | 37.8 (32%) |
| 2048 | 11.91 ms | 1.78% | 240 | 134.6 (56%) | 78.5 (33%) |
| 4096 | 23.75 ms | 1.25% | 480 | 267.1 (56%) | 152.3 (32%) |

Time and dropped tokens come from timed runs; live memory comes from separate traces with different seeds. Live values are per GPU, averaged over the 4 GPUs.

- **Allocation is exactly proportional to S.** Runtime grows by 1.83x, 1.97x and 1.99x at each doubling.
- **The share of memory in use barely changes with size.** Average use stays at 30% to 33%, so the unused memory grows in MiB: at S=4096, about 328 MiB per GPU isn't live on average.
- **The shape over time stays the same.** Staging builds up during GEMM0, then drains during GEMM1 as combine output arrives. Peak staging ranges from 85% to 100% of its size across GPUs and sizes, and most GPUs are above 94%.
- **Fewer tokens are dropped at larger S.** Random routing evens out across more tokens while capacity stays at the average load. A simple binomial estimate predicts 3.05%, 2.16%, 1.53% and 1.08%, close to what we measured. The step from 2.00% to 1.78% is within noise, because repeats at S=1024 range from 1.49% to 2.38%.

## E3 results: routing skew and capacity

**Question:** what happens when routing is uneven, and what does it cost to avoid dropping tokens? Default capacity is EC=256. No-drop capacity is EC=S=1024. Skew is artificial: a bias on the router weights sets the target imbalance.

![E3 routing](report_mixtral-7B_files/charts/E3_routing.png)

| Routing | Capacity | Imbalance | Dropped | Tokens processed | Time per forward | Allocated (MiB) | Peak live (MiB) | Average live (MiB) | Busiest GPU's peak (MiB) |
|---|---|---|---|---|---|---|---|---|---|
| Uniform | Default | 1.05 | 2.38% | 7,997 | 5.97 ms | 120 | 61.0 (51%) | 37.8 (32%) | 66.2 |
| Mild | Default | 1.54 | 14.12% | 7,035 | 5.98 ms | 120 | 54.1 (45%) | 33.3 (28%) | 67.0 |
| Heavy | Default | 2.92 | 44.90% | 4,514 | 5.95 ms | 120 | 35.1 (29%) | 20.4 (17%) | 41.3 |
| Uniform | No-drop | 1.05 | 0% | 8,192 | 7.60 ms | 480 | 64.0 (13%) | 37.7 (8%) | 68.0 |
| Mild | No-drop | 1.54 | 0% | 8,192 | 9.79 ms | 480 | 67.2 (14%) | 34.8 (7%) | 85.9 |
| Heavy | No-drop | 3.00 | 0% | 8,192 | 12.25 ms | 480 | 67.7 (14%) | 33.8 (7%) | 112.7 |

Imbalance, dropped tokens, tokens processed and time come from timed runs; live memory comes from separate traces with different seeds.

- **Skew loses tokens while memory sits unused.** Heavy routing drops 45% of tokens, yet only 29% of the allocation is live at peak. Capacity is a fixed limit per expert and source GPU, so a few popular experts overflow while others stay nearly empty. In the heavy timed run, the experts received from 23 to 2,988 tokens each.
- **Runtime at default capacity doesn't reflect the work done.** It stays near 6 ms while the tokens processed fall by 44%. See "What sets runtime" below: the busiest GPU still has about 16 tiles.
- **No-drop capacity removes drops at a high cost.** It uses 4x the memory, and runtime rises from 7.60 ms to 12.25 ms as skew grows. Every token gets processed in these runs, so they show the runtime cost of skew more fully.
- **No-drop capacity is far larger than the load needs.** The busiest GPU peaks at 112.7 of 480 MiB (24%) in the heavy trace, where it received 3,188 tokens. The busiest GPU in the timed run received 3,868, so treat this as about a quarter. EC=S guards against the worst case, where one source sends every token to one expert.
- **Most no-drop space is padding.** About 75% of inbox, staging and combine holds no token, and about 69% is never touched. In the heavy default trace, about 46% is padding.

**One thing to treat with care:** which GPU gets the load changes with the seed. In the heavy no-drop trace, GPU 2's experts received 95 of 8,192 tokens, so its panel in the over-time chart looks empty. In the timed run of the same configuration, they received 2,482. Compare skew levels, not individual GPUs.

### What sets runtime

Runtime follows the number of 128-row tiles on the busiest GPU, because GEMMs run on whole tiles and a tile costs the same whether it holds 1 token or 128:

| Busiest GPU's tiles | Trace time | Configuration |
|---|---|---|
| 8 | 3.2 to 3.3 ms | S=512, k=1 |
| 12 | 4.5 ms | Heavy, default |
| 16 | 5.8 ms | Uniform, default; mild, default |
| 21 | 7.3 ms | Uniform, no-drop |
| 24 | 8.6 ms | Mild, no-drop |
| 28 | 9.7 ms | Heavy, no-drop |
| 32 | 11.7 to 11.8 ms | S=2048, k=4 |
| 64 | 23.8 ms | S=4096 |

A straight line through all 11 traces gives 0.367 ms per tile, with r² = 0.997. Two later 1-GPU traces, run after this fit, gave 0.363 and 0.370 ms per tile.

- **Why uniform no-drop is 27% slower for 2% more tokens (7.60 vs. 5.97 ms):** a slot with 257 tokens needs a third tile for one extra row. The busiest GPU goes from 16 to 21 tiles, 31% more.
- **Why runtime stays near 6 ms at default capacity:** EC=256 caps a GPU at 16 tiles (8 slots × 2), however skewed routing gets. Dropping tokens from a full slot removes no tiles.
- **How firm this is:** it's a strong correlation across one trace per configuration, not a controlled test. Timed runs don't store tile counts, so for them it's inferred. The heavy default trace reached 12 tiles (4.5 ms), while its timed run took 5.95 ms, which fits 16 tiles on a hot GPU that received 5,308 tokens.

## E5 results: top-k

**Question:** how do runtime and memory change with k? Capacity stays at S × k ÷ E, so EC grows with k.

The chart is the E2 and E5 scaling chart above, where E5 appears as squares.

| k | Time per forward | Dropped | Allocated (MiB) | Peak live (MiB) | Average live (MiB) |
|---|---|---|---|---|---|
| 1 | 3.28 ms | 3.54% | 60 | 31.7 (53%) | 18.1 (30%) |
| 2 | 6.04 ms | 1.49% | 120 | 61.0 (51%) | 37.8 (32%) |
| 4 | 11.89 ms | 1.24% | 240 | 135.0 (56%) | 77.7 (32%) |

- **k and S have the same effect at equal tokens routed.** k=1 matches S=512 (3.28 vs. 3.31 ms), and k=4 matches S=2048 (11.89 vs. 11.91 ms). Allocation is identical in both pairs.
- **Average use stays near a third,** as it does when S changes.
- **Drops shrink as k grows.** The same binomial estimate as in E2 predicts 3.30% at k=1 and 1.25% at k=4, close to the 3.54% and 1.24% measured.

## All configurations together

![Memory use across all configurations](report_mixtral-7B_files/charts/memory_use.png)

Each bar's full length is the allocation, including send regions. The base trace (S=1024, k=2, uniform, default) appears in all three groups.

## Learnings and opportunities

**Main learning:** on one node, the megakernel nearly removes communication and scheduling gaps, but at these shapes those gaps were small to begin with. Its tile GEMMs are slow enough that a plain non-fused layer runs 1.5 to 1.8 times faster.

### What we learned

These come from the base trace and the timed runs, except where a row names another configuration.

| Question | Result | What it means |
|---|---|---|
| Is communication hidden? | Dispatch finishes at 0.07 ms of a 5.75 ms step, and GEMM0 starts at about the same moment | It's almost invisible on NVLink |
| Are there bubbles? | Blocks hold a task 92% of the time (79% at S=512) | Few gaps between tasks at normal sizes, more at small S |
| Is the GPU used well? | About 38% of A100 peak overall, and about 47% while a tile runs | The largest remaining loss is inside the tile GEMMs |
| What sets runtime? | 0.367 ms per tile on the busiest GPU | Tiles matter, not tokens |
| What hurts under skew? | Heavy no-drop: blocks 66% busy on average, one GPU at 26% | Load imbalance is the worst bubble we measured |
| How much memory is used? | Average live is 32% of allocated at default, 7% to 8% at no-drop | Worst-case sizing is the main memory cost |

"Busy" means a block holds a task, not that its tensor cores are active, so 92% busy and 38% of peak can both be true. The peak figures count whole tiles, including padding, against the A100's 312 TFLOP/s dense bf16 peak.

### Opportunities

None of these were tested. Gains are estimates from our measurements.

**Time:**

| Idea | Why | Rough gain |
|---|---|---|
| Faster tile GEMMs: sweep tile shapes (`bK` is 32 today) | Helps every configuration | Reaching 60% of peak would cut about 20% |
| Pack each expert's tiles across source GPUs | Tile padding wastes 19% at uniform no-drop and 20% to 28% under heavy skew | Uniform no-drop from about 7.6 to 6.2 ms |
| Balance hot experts by placement or replication | Heavy no-drop has 28 tiles on one GPU and 8 on another | About 25% (trace 9.7 to 7.3 ms) |
| Start GEMM1 earlier | Earlier GEMM1 lined up with lower staging peaks (47 vs. 55 MiB) | Memory rather than time, seen in one trace only |

**Memory:**

| Idea | Why | Rough gain |
|---|---|---|
| Find out why NVSHMEM reserves 3.6 GB | It's 30× the 120 MiB of buffers, and unexplained | Possibly the largest saving |
| Skip send regions on one node | Nothing uses them there | 27%: 120 to 88 MiB |
| Share capacity instead of fixed slots | Tokens drop while other slots sit free, and no-drop is about 75% padding | No-drop from 480 MiB to perhaps 120 to 150 MiB, with fewer drops |
| Reuse space across stages | Separate peaks add up to 77 MiB, but the combined peak is 61 MiB | Small, and risky |

For scale, each GPU holds 672 MiB of weights per layer, so these buffers are modest at default settings. Memory work pays off most at no-drop capacity and large S.

### FlashMoE compared with a normal MoE

`FlashMoE/bench/moe_baseline.py` runs the same single layer from separate steps: NCCL all-to-all, cuBLAS expert GEMMs, NCCL all-to-all back, then a weighted sum. It uses the same shapes, token generator, router weights code, capacity limit and node type. The whole Mixtral model wasn't used, because attention and other layers would be mixed into the timing.

![FlashMoE vs. baseline](report_mixtral-7B_files/charts/baseline_comparison.png)

| Configuration | FlashMoE | Baseline | Baseline speedup |
|---|---|---|---|
| S=512 | 3.31 ms | 2.08 ms | 1.59× |
| S=1024 | 6.04 ms | 3.95 ms | 1.53× |
| S=2048 | 11.91 ms | 7.56 ms | 1.58× |
| S=4096 | 23.75 ms | 14.46 ms | 1.64× |
| k=1 | 3.28 ms | 2.08 ms | 1.58× |
| k=4 | 11.89 ms | 7.55 ms | 1.58× |
| Mild, default | 5.98 ms | 3.93 ms | 1.52× |
| Heavy, default | 5.95 ms | 3.94 ms | 1.51× |
| Uniform, no-drop | 7.60 ms | 4.27 ms* | 1.78× |
| Mild, no-drop | 9.79 ms | 5.42 ms* | 1.81× |
| Heavy, no-drop | 12.25 ms | 8.33 ms* | 1.47× |

Default-capacity baselines use CUDA-graph time, the same method as FlashMoE. *No-drop baselines send exact row counts, which needs a host sync, so they can't be captured and use eager time. Neither side's time includes the router. The baseline's router takes about 0.45 ms, so it would still be faster with its router counted.

**Why the baseline wins here.** Stage times for S=1024, default capacity:

| Stage | Baseline time | Share |
|---|---|---|
| Dispatch | 0.28 ms | 7% |
| Expert GEMMs | 3.33 ms | 83% |
| Return | 0.22 ms | 6% |
| Combine | 0.19 ms | 5% |

- **Same work, different GEMM speed.** Both do 7.2 × 10¹¹ FLOPs per GPU. cuBLAS does it in 3.33 ms, or 217 TFLOP/s (69% of peak). FlashMoE takes 6.04 ms in total, or 119 TFLOP/s (38%), with about 47% of peak while a tile runs.
- **There wasn't much to hide.** Dispatch and return are 12% of the baseline at default capacity. Even free communication and combine would save only about 0.7 ms, while FlashMoE's GEMMs cost about 2.7 ms more.
- **This fits the shapes.** Mixtral has few, large experts, so each GPU runs two big GEMMs that suit cuBLAS well, and NVLink makes communication cheap. Many small experts, slower links or smaller batches could give a different result. We didn't test those.
- **If FlashMoE's tiles matched cuBLAS,** it would take roughly 3.4 ms and beat the baseline by about 15%. That's an estimate, not a result, but it's why faster tile GEMMs lead the list above.

**Skew affects both.** At default capacity the baseline also stays flat, near 3.9 ms, because its slots are fixed. At no-drop, heavy skew raises its return stage from 0.24 to 4.09 ms, because GPUs wait there for the busiest GPU.

**Memory is a split result:**

| Configuration | FlashMoE buffers | Baseline PyTorch peak: mean over GPUs (busiest) |
|---|---|---|
| Default, S=1024 | 120 MiB | 192 MiB |
| Default, S=4096 | 480 MiB | 744 MiB |
| Uniform, no-drop | 480 MiB | 160 MiB (163) |
| Heavy, no-drop | 480 MiB | 222 MiB (431) |

FlashMoE uses less workspace at default capacity, because the baseline holds large temporary tensors. At no-drop the baseline sizes itself from real token counts, so it uses far less on average. These aren't fully like for like. The baseline's figure doesn't include NCCL or allocator overhead, which brought its device use to about 0.9 to 1.5 GiB, and FlashMoE's doesn't include its 3.6 GB NVSHMEM reservation.

**One GPU vs. four.** We ran both systems on one GPU with all 8 experts on it (job 60890322), with S=1024 and S=4096, uniform routing and default capacity. One timed run and one trace each.

| Setup | FlashMoE | Baseline | Baseline speedup |
|---|---|---|---|
| 4 GPUs, S=1024 (4,096 tokens in total) | 6.04 ms | 3.95 ms | 1.53× |
| 1 GPU, S=1024 (1,024 tokens) | 5.91 ms | 4.35 ms | 1.36× |
| 1 GPU, S=4096 (4,096 tokens) | 23.40 ms | 14.66 ms | 1.60× |

- **FlashMoE's overlap works.** At the same tokens per GPU, going from 1 GPU to 4 adds only 0.13 ms (2%) at S=1024 and 0.35 ms (1.5%) at S=4096. This is the direct evidence that communication is nearly hidden.
- **Both scale well.** For the same 4,096 tokens, 4 GPUs are 3.87× faster than 1 for FlashMoE (97% efficiency) and 3.71× for the baseline (93%).
- **The baseline still wins with no GPU-to-GPU traffic.** So its lead comes from compute, not from anything to do with communication.
- **The tile rule held on a new setup.** We predicted about 6 and 24 ms before running. Traces gave 0.363 and 0.370 ms per tile, against 0.367 from the 4-GPU fit.
- **The baseline's GEMM shape matters.** One GPU at S=1024 means 8 GEMMs of about 256 rows, which reach 175 TFLOP/s, against 216 TFLOP/s for 2 GEMMs of 1,024 rows on 4 GPUs. That's why its 1-GPU time is slower than its 4-GPU time, and why comparing its 1-GPU and 4-GPU times doesn't isolate its communication cost. A true grouped GEMM might make this baseline stronger.
- **Buffers are the same size per GPU:** 120 MiB at S=1024 and 480 MiB at S=4096, because they depend on S, E and k, not GPU count. Peak live was 66.7 MiB (56%) and 271.6 MiB (57%). NVSHMEM's reservation was 3,870 MiB, so it isn't caused by connecting to other GPUs.

**What this doesn't say.** The README reports up to 5× over Megatron-LM, COMET and Triton-Distributed on other models. We didn't run those systems or those models, so this doesn't contradict those results. It shows that FlashMoE isn't automatically faster, and that a plain cuBLAS and NCCL layer is a strong baseline at Mixtral-8x7B shapes.

**Other costs we ran into:**

- Memory is fixed at startup for the worst case.
- Each shape needs its own compile, about 2 minutes per module.
- `nvidia-smi` shows a flat line, so seeing inside took custom in-kernel recording.
- It runs one layer at a time, without shared experts.

### Next steps

1. **Sweep FlashMoE's tile shapes.** GEMM speed is now the clear priority, and this needs no redesign.
2. **Test where FlashMoE should win:** many small experts (Qwen3-30B shapes), small batches, and 2 nodes.
3. **Add a stronger baseline,** such as Megatron-LM's MoE layer, to compare directly with the README.
4. **Remove send regions on one node,** which would turn an estimate into a measured result.
5. **Use real routing,** because every skew result here is artificial.

## How repeatable are the traces?

The base configuration was traced twice, with different seeds, on two 40 GB nodes. This report uses the second trace as its base. The first ran about 25% slower per task than every other trace, while the second matches them. We don't know why the first was slow; it didn't repeat.

| Measure | First trace (job 60878381) | Base trace (job 60887606) |
|---|---|---|
| Step time, recording on | 7.14 to 7.39 ms | 5.66 to 5.75 ms |
| Median GEMM0 task | 499 µs | 397 µs |
| Median GEMM1 task | 815 µs | 684 µs |
| Peak live | 64.6 MiB (54%) | 61.0 MiB (51%) |
| Average live | 39.2 MiB (33%) | 37.8 MiB (32%) |
| Staging peak, by GPU | 96% to 99% | 85% to 98% |
| Combine peak, by GPU | 6.7 to 10.7 MiB | 5.4 to 15.0 MiB |
| Tokens dropped | 2.34% | 2.08% |

Peak live moved by about 6% and average live by about 4%. Bytes through each buffer are exact in both, but when data overlaps in time depends on the schedule. One repeat isn't enough for error bars.

## Why the data can be trusted

All 11 traces used here pass the same automated checks: 44 of 44 rows have 0 problems, 0 lost events and matching bytes. All timed runs and all 11 traces ran on 40 GB nodes in the CUDA 13 environment, with no failures in the logs. The detailed results below are for the base trace.

| Check | Result |
|---|---|
| Bytes recorded in the kernel vs. the harness's separate calculation from `expert_counts` | **Exact match on all 4 GPUs for all 3 buffers.** Example, GPU 0 inbox: 16,474,112 bytes both ways |
| Event count vs. expected | Exact. 3,680 = 216 block + 128 dispatch + 8 arrivals + 1,792 GEMM0 + 512 GEMM1 + 512 combine arrivals + 512 combine |
| Lost events | 0 on all GPUs |
| Every buffer returns to 0 at the end | Yes, on all GPUs |
| Order of events | As expected: dispatch, GEMM0, GEMM1, combine |
| Timeline math | Matches a synthetic trace worked out by hand |
| Allocation sizes vs. FlashMoE's own `getWorkspaceBytes`, compiled from the kernel headers | Exact: 126,322,932 bytes at EC=256. Also exact at EC=300 and EC=1024, which test capacity rounding |
| Task queue events | Every task written is started, none before being written, in all 11 traces |
| FlashMoE output vs. its reference, current kernels, Mixtral shapes | 0% error on all 4 GPUs, for uniform default and heavy no-drop |
| Effect of hooks on the normal kernel | None. Its machine code (SASS) is identical to the build before the hooks |

All 4 GPUs have the same event count even though their bytes differ, because each expert/source pair fills 2 row tiles whether it holds 129 or 256 tokens.

## What we changed

**Getting FlashMoE to run on Perlmutter (**`flashmoe/cb.py`**,** `jit.py`**,** `CMakeLists.txt`**):** fixes to startup under MPI, Python 3.10 compatibility, the CUTLASS version, and device link-time optimization.

**Building from our own source (**`flashmoe/jit.py`**):**

- The JIT used to download FlashMoE `v0.1.2` and ignore our edits. It now builds from our clone.
- Its build cache ignored kernel source, so edits could silently reuse an old build. The cache key now includes a hash of the headers.
- Our clone is 6 commits newer than `v0.1.2`, and those commits change the kernels, including block count and capacity rounding. Earlier numbers from `v0.1.2` aren't comparable.

**Recording (all new, off by default):**

| File | Purpose |
|---|---|
| `csrc/include/flashmoe/infra/prof.cuh` | Records events; empty unless `FLASHMOE_PROFILE` is set |
| `moe.cuh`, `processor.cuh`, `subscriber.cuh` | Hooks around dispatch, GEMM0, GEMM1, combine and arrivals |
| `flashmoe/prof.py` | Allocates and reads the event buffers |
| `moe_harness.py --trace` | Records a forward pass |
| `moe_timeline.py` | Rebuilds live memory over time |
| `moe_results.py`, `moe_plot.py`, `moe_plot_e1.py`, `moe_plot_summary.py` | Summary table and charts |
| `moe_buffers.py` | Every allocation per GPU, task queue use and capacity padding, from existing traces |
| `moe_plot_flow.py` | Token flow, tile timeline and small-buffer charts |
| `run_trace.sh`, `run_mixtral_sweep.sh` | Job scripts |

We use sm-profiler's buffer format and device calls, with one change: arrival events use an atomic counter. sm-profiler's counter assumes one writer per warp, but the subscriber that detects arrivals polls from every thread.

## Limitations

| Limitation | Effect |
|---|---|
| One timed run and one trace per configuration, each with its own seed | No error bars yet. The only repeats are S=1024, k=2, uniform, default: timed in 4 separate jobs on 4 nodes (5.97 to 6.04 ms, with 1.49% to 2.38% dropped) and traced twice (see "How repeatable are the traces?") |
| The first base trace ran about 25% slower per task, cause unknown | It's excluded from the results and kept for comparison. Its slowdown didn't repeat |
| Send regions aren't tracked | "Empty on one node" comes from reading the code, not a measurement |
| Small buffers have no measured fill level | Lookup tables and counters are counted as live for the whole step. Only the task queues are tracked over time. These buffers total 0.47 MiB at default capacity, so this barely changes the totals |
| A task counts as live until its processor starts it | Tasks are read a little before the recorded start, so task queue use is slightly overcounted |
| Small-buffer sizes are calculated, not read from a running GPU | They match FlashMoE's `getWorkspaceBytes` exactly, but that comes from the same size logic. Only `ecGuards` (32 bytes) falls outside that function |
| Tiles, not tokens | The trace can't follow a single token. Per-slot counts are exact, but which expert each dropped token came from isn't in the flow chart |
| The router isn't in the timelines | It's a separate kernel. Its choices appear in the counts, but its running time doesn't |
| Baseline scope | One run per configuration, one hand-written baseline, one model's shapes, one node. No-drop comparisons use eager time for the baseline |
| The runtime and tile link is a correlation | It fits all 11 traces and predicted two 1-GPU runs, but tile count wasn't varied on its own |
| Live start times are slightly late | Data lands just before its arrival signal, so inbox and combine are slightly undercounted |
| Staging is counted per tile, when each tile finishes | Slightly undercounted while a tile is being written |
| Recording changes the kernel | Trace times show order and proportions, not speed |
| Node type affects timing comparisons | All reported runtimes are from 40 GB A100s. An earlier E1 run on an 80 GB A100 took 5.66 ms, so it's excluded and kept separately as `results/E1_mixtral-8x7b_80gb.csv` |
| Skew is artificial | E3 shows sensitivity to skew, not how skewed Mixtral is on real text. Don't read 45% as Mixtral's real drop rate |
| Correctness checks cover two Mixtral configurations | On the current kernels, FlashMoE matched its reference with 0% error on all 4 GPUs for uniform default and heavy no-drop (job 60891198). Other configurations weren't checked. The reference uses FlashMoE's own routing table, with a bf16 tolerance (rtol 8e-2, atol 8e-3), so it tests the layer's math rather than the router |
| NVSHMEM's own reservation | Measured at 3.6 GB when 1 GiB was requested, unexplained, and excluded from the 120 MiB |
| Single layer, random routing | Real traffic is likely more skewed. Don't scale these numbers to the whole model |

## Likely questions

**How many prompts went in?** None. The input is 4,096 random vectors per forward pass at the default S, 1,024 on each GPU, sent straight into one MoE layer. There's no tokenizer, attention or real model weights. The recorded pass follows 3 warm-up passes on the same vectors. Buffer use depends on shapes and routing, so random data answers the memory question, but real text would likely route less evenly.

**Why 4 GPUs? Doesn't FlashMoE need them?** It doesn't: `quickstart.py` passed on one GPU with 0% error (job 60889790, its own E=16, k=1 shapes). We used 4 because expert parallelism and its communication are what we're studying, a Perlmutter GPU node has 4 A100s on NVLink, and the full model's experts (84 GiB) don't fit on one 40 GB GPU. Mixtral shapes also run on one GPU (see "One GPU vs. four"). Those runs covered S=1024 and S=4096 only, with uniform routing.

**What is EC?** Expert capacity: the most tokens one source GPU can send to one expert in a forward pass. By default it's S × k ÷ E, which is 256 here. Tokens over that limit are dropped.

**Are GEMM0 and GEMM1 the selected experts?** No. They're the two matrix multiplies inside every expert. The router picks the experts, and each selected expert runs GEMM0 (4096 to 14336, with SiLU gating) and then GEMM1 (14336 back to 4096).

**Why not just use** `nvidia-smi` **or PyTorch memory stats?** All buffers are allocated once, so those stay flat during the forward pass. They can't see how full a buffer is.

**What exactly is "live"?** Data that has arrived and that a later step still needs. See the table under "How it was measured".

**Why is the inbox peak about 98% and not 100%?** Capacity caps each slot at 256 tokens, and a few slots fall short of that under random routing. Those slots keep the peak just below full.

**Why does the staging peak vary between GPUs?** In the base trace it ranges from 85% to 98%. GPUs where GEMM1 started earlier peaked lower, because staging starts draining while it's still filling. That's from one trace, so it isn't a tested cause.

**Do the scheduler and bookkeeping buffers matter?** Not at this size: 0.47 MiB of 120.5 MiB, or 0.4%. Nearly all of it is the task queues.

**Why not make the buffers smaller, then?** Their peak nearly fills them on most GPUs at this setting, so shrinking them would need buffer reuse across stages or a different schedule. We haven't tested that. The measurement shows the opportunity, not a working fix.

**Why is staging the biggest buffer?** Its row width is I=14336, while the inbox's is H=4096. That ratio, 3.5×, is exactly 56 MiB ÷ 16 MiB.

**Why does combine stay so small?** It's only filled late, and each tile is cleared soon after it arrives. Its timing also varies by GPU: combine tasks started at 3.6 ms on GPU 1 and 5.1 ms on GPU 2. We haven't established why.

**Why are send regions allocated on one node?** The size formula in `bootstrap.cuh` always uses 2 stages × 2 cells and doesn't check topology. On NVLink, GPUs write straight into each other's receive regions, so send regions aren't needed. Skipping them on one node looks possible, but that's untested.

**Does recording distort the results?** It changes timing, so we use traces only for order and proportions. Byte totals are exact, as the check against `expert_counts` shows. Runtime numbers come from runs without recording.

**How do you know the hooks didn't change normal runs?** The hooks compile to nothing unless enabled. We compared machine code before and after, and it's identical.

**Are tokens being lost?** At default capacity, yes: 2.08% in the base trace and 1.5% to 2.4% across its timed runs, because they exceeded capacity. That's FlashMoE's default behaviour. It reaches 45% under heavy artificial skew, and the no-drop setting removes it at 4x the memory.

**How long does a forward pass take?** About 6.0 ms at S=1024, k=2, without recording on a 40 GB A100 (6.02 ms in E1).

**Why does runtime stay flat at default capacity when so many tokens are dropped?** Runtime follows the busiest GPU's tile count, and EC=256 caps that at 16 tiles. Dropped tokens were never going to add tiles. This fits all 11 traces, but it's a correlation, not a controlled test.

**Why is no-drop slower even with uniform routing?** Many slots hold just over 256 tokens, and each of those needs a third tile for a few rows. The busiest GPU goes from 16 to 21 tiles, 31% more, for 27% more time. That's from one run of each.

**Is FlashMoE faster than a normal MoE?** Not at these shapes. Our non-fused baseline was 1.5 to 1.8 times faster in all 11 configurations. Communication is only about 12% of its time on NVLink, and cuBLAS reaches 69% of peak against FlashMoE's 38%. The README's 5× covers other models and systems, which we didn't test.

**How do you know communication is hidden?** Running the same tokens per GPU on 1 GPU and on 4 differs by only 0.13 ms (2%) at S=1024, and 1 GPU has no GPU-to-GPU traffic.

**Could the baseline be wrong?** Both sides do the same FLOPs, its stage times add up to its total, its output matches a dense reference at real shapes (0.36% error in bf16 for padded mode; 0.24% to 0.31% for dropless at all three routing levels), and both ran on 40 GB nodes. It's still one run per configuration, though each default-capacity group agrees closely.

**Where does the remaining time go?** Mostly inside the tile GEMMs, at about 47% of peak while running and 38% overall, against 69% for cuBLAS on the same work. Blocks hold a task 92% of the time, so gaps between tasks are small at this size.

**Is real routing this skewed?** We didn't measure it. These runs use random weights and tokens, with skew set artificially.

## Reproducing this

From the FlashMoE clone, on a 40 GB GPU node:

```bash
salloc --nodes 1 --qos interactive --time 01:30:00 --constraint "gpu&hbm40g" --gpus 4 --account m4999
module load conda
conda activate flashmoe
source code/flashmoe-env.sh
scripts/legacy/run_mixtral_sweep.sh E2     # or E1, E3, E5: traces, then timed runs
```

Then, without a GPU, from a folder holding `traces/` and `results/` (`report_mixtral-7B_files/` is set up this way) and with `PYTHONPATH` set to the `FlashMoE` folder. Use the scripts in `FlashMoE` (they include the averaging fix):

```bash
python $F/postprocess/moe_results.py mixtral-8x7b  # in the flashmoe env
python $F/postprocess/moe_buffers.py mixtral-8x7b  # all buffers and capacity padding
module load python                     # matplotlib
python $F/plots/moe_plot.py traces/<trace folder>
python $F/plots/moe_plot_flow.py traces/<trace folder>
python $F/plots/moe_plot_e1.py
python $F/plots/moe_plot_summary.py
python moe_utilization.py              # block use, idle time, padding, FLOP rate
python $F/plots/moe_plot_baseline.py         # FlashMoE vs. baseline chart
```

The baseline runs on a 40 GB GPU node with `scripts/legacy/run_baseline.sh` from `FlashMoE/`.

**Data:**

| Experiment | Job | Node | Files |
|---|---|---|---|
| E1 base trace | 60887606 | nid003756 | `FlashMoE/traces/rerun_base/`, log `FlashMoE/traces/rerun_base.log` |
| First base trace, not used | 60878381 | nid002688 | `FlashMoE/traces/mixtral-8x7b_S1024_uniform_default_kmodel/` |
| E1 timed | 60882880 | nid003344 | `results/E1_mixtral-8x7b.csv` |
| E2 | 60883064 | nid001112 | `results/E2_mixtral-8x7b.csv`, `traces/mixtral-8x7b_S{512,2048,4096}_uniform_default_kmodel/` |
| E3 | 60883980 | nid001157 | `results/E3_mixtral-8x7b.csv`, `traces/mixtral-8x7b_S1024_{uniform_nodrop,mild_default,mild_nodrop,heavy_default,heavy_nodrop}_kmodel/` |
| E5 | 60884800 | nid001285 | `results/E5_mixtral-8x7b.csv`, `traces/mixtral-8x7b_S1024_uniform_default_k{1,4}/` |
| 1-GPU quickstart | 60889790 | | `FlashMoE/traces/quickstart_1gpu.log` |
| 1-GPU Mixtral shapes | 60890322 | nid002833 | `FlashMoE/results/onegpu_*.csv`, `FlashMoE/traces/onegpu_S{1024,4096}/`, log `FlashMoE/traces/onegpu.log` |
| Baseline | 60889216 | nid001489 | `FlashMoE/results/baseline_mixtral-8x7b.csv`, log `FlashMoE/traces/baseline.log` |
| Baseline dropless check | 60891017 | nid003868 | `FlashMoE/traces/dropless_check.log` |
| FlashMoE correctness check | 60891198 | nid003500 | `FlashMoE/results/check_mixtral-8x7b.csv`, log `FlashMoE/traces/flashmoe_check.log` |

E2, E3 and E5 data are in `FlashMoE/results/` in the [measurement archive](../../measurement-csvs.tar.gz), as are the summaries covering all traces: `mixtral-8x7b_timelines.csv`, `mixtral-8x7b_buffers.csv` and `mixtral-8x7b_padding.csv`.
