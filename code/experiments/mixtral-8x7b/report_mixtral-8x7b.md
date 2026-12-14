# Mixtral-8x7B FlashMoE sweeps

One MoE layer at Mixtral-8x7B shapes on one 4×40 GB A100 node (`gpu&hbm40g`). Hidden 4096, intermediate 14336, 8 experts, top-2 unless a sweep changes it. Weights and tokens are random. Each number is the mean of the four GPUs from a single seed.

`time_ms` is a CUDA-graph timing of `flashmoe.forward` only. The baseline’s comparable number is `time_graph_ms`. No-drop baseline runs cannot be captured in a graph, so those use `time_eager_ms`. On the padded runs, eager and graph times agree within about 1%.

Data: the Mixtral-8x7B CSVs in the [measurement archive](../../measurement-csvs.tar.gz). Charts: [report_mixtral-8x7b__50rep_files/charts](report_mixtral-8x7b__50rep_files/charts).

## Result

FlashMoE is about **1.5×** the non-fused baseline at every default-capacity point, and that gap stays flat as the token count and top-k grow. Under uniform routing the working buffers are sized for the average load and come out about **72%** filled, but only about half of that is live over the step. Skew costs time only when tokens are kept.

The correctness check was 0.0% error against FlashMoE’s reference. Trace summaries report 0 lost events and matching byte counts on all 44 GPU traces.

## Runtime

At the base shape, 1024 tokens per GPU, FlashMoE takes **6.05 ms** and the baseline **4.02 ms**. Scaling tokens or top-k multiplies both by almost the same factor.

| Tokens per GPU | Top-k | FlashMoE (ms) | Baseline (ms) | Ratio |
|---|---|---|---|---|
| 512 | 2 | 3.29 | 2.10 | 1.56 |
| 1024 | 2 | 6.09 | 4.02 | 1.52 |
| 2048 | 2 | 11.97 | 7.67 | 1.56 |
| 4096 | 2 | 23.83 | 14.70 | 1.62 |
| 1024 | 1 | 3.26 | 2.11 | 1.55 |
| 1024 | 4 | 12.00 | 7.68 | 1.56 |

Eight times as many tokens (512 to 4096) takes 7.25× as long in FlashMoE and 7.00× in the baseline. Four times the top-k takes 3.68× and 3.64×. The same base shape was timed four times, at 6.05, 6.09, 6.08, and 6.09 ms.

The baseline explains the ratio. With 8 experts on 4 GPUs, each GPU owns two experts, and the expert GEMMs are already large. At S=1024 those GEMMs are 3.34 ms of the baseline’s 4.02 ms. Dispatch is 0.26 ms and combine is 0.19 ms. A fused schedule has little GEMM left to hide, and FlashMoE’s forward is still about 2 ms slower than the plain GEMMs.

## Routing

With the default capacity, an expert may only take its average share. Extra tokens are dropped, so the kernel’s work stays capped and the runtime does not move.

| Routing | Achieved imbalance | Dropped | FlashMoE (ms) | Baseline (ms) |
|---|---|---|---|---|
| Uniform | 1.05 | 2.3% | 6.08 | 4.02 |
| Mild | 1.56 | 14.1% | 5.98 | 3.98 |
| Heavy | 2.95 | 44.5% | 5.96 | 3.93 |

The heavy setting reached its target of about 3. The most loaded expert had three times the average tokens, and with capacity equal to the average, 44% of assignments were discarded. Both implementations drop a similar share.

Keeping every token raises the capacity from 256 to 1024 and makes the slowdown depend on skew.

| Routing | FlashMoE (ms) | Baseline eager (ms) | Ratio |
|---|---|---|---|
| Uniform, no drop | 7.94 | 4.46 | 1.78 |
| Mild, no drop | 8.46 | 5.12 | 1.65 |
| Heavy, no drop | 14.10 | 5.94 | 2.37 |

Uniform no-drop is 31% slower than uniform with drops. Heavy no-drop is 2.4× the uniform no-drop time, because one GPU’s experts receive the pile-up. In that trace the four GPUs’ dispatch inboxes peaked at 1.5, 14.7, 17.7, and 30.0 MiB out of 64 MiB allocated.

Drop rates also fall as the token count grows, from 3.6% at 512 tokens to 0.8% at 4096, because a uniform draw gets closer to even (imbalance 1.08 down to 1.01).

## Memory

Allocation depends on the token count, top-k, expert count, and capacity. It does not depend on which experts are chosen. At the base shape each GPU reserves **64 MiB** of symmetric heap and **56 MiB** of expert workspace, 120 MiB together, and the run writes **72%** of that.

The heap is four equal regions. On one node the two send regions are unused, so **32 MiB** of the 64 MiB heap is reserved for traffic that never happens. The other half is the dispatch inbox and the combine output, 16 MiB each.

The timelines show how much of the reserved space is actually occupied during the step. For uniform routing at S=1024:

| Buffer | Allocated | Peak | Average over the step |
|---|---|---|---|
| Dispatch inbox | 16 MiB | 96–99% | 49–57% |
| Expert workspace | 56 MiB | 96–99% | 52–54% |
| Combine output | 16 MiB | 36–75% | 5–14% |

The inbox and the workspace are filled to the capacity limit, then drain. Averaged over the step they are about half full. Combine holds less and for less of the step. Dispatch itself is about 70 microseconds at the start. The step is the two GEMMs.

No-drop allocation is 4× larger (256 MiB heap and 224 MiB workspace). The total bytes written stay about the same, because every token is kept either way, so the fill fraction falls to **18%** for uniform, mild, and heavy alike. Skew changes which GPU holds the bytes, not the sum. The same pattern appears as S or k doubles: the heap and the workspace double, and the fill stays near 72% as long as capacity is the default.

Trace duration is not a runtime. The recorded base step is about 5.8 ms only because recording changes the kernel. Use the tables above for timing.
