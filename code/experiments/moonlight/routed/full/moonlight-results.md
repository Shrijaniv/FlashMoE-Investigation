# Moonlight routed-layer memory experiments — Full sweep

One Perlmutter node with four NVIDIA A100-SXM4-40GB GPUs ran the Team 12 FlashMoE harness and non-fused baseline. Each GPU owns 16 of 64 routed experts. The workload uses synthetic BF16 tokens and weights, hidden width 2,048, and expert width 1,408. The base configuration routes each token to six experts. The model’s two shared experts and native sigmoid router are outside these measurements.

## Findings

- At 1,024 tokens per GPU, tracked data buffers reserve 150 MiB per GPU. Live data averaged 17.48 MiB (11.7%) and peaked at 26.66 MiB (17.8%), averaging the four GPU values within each repeat. The 150 MiB comprises 128 MiB of heap and 22 MiB of expert staging. The heap includes two inter-node send regions that remain unused on this one-node workload.
- The base layer took 1.438 ms with FlashMoE and 1.826 ms with the non-fused baseline. Their baseline-to-FlashMoE time ratio was 1.27×. These timings exclude routing and tracing.
- E2 increased the tokens per GPU from 512 to 4,096. FlashMoE time changed from 1.341 to 4.595 ms and buffer allocation from 150 to 450 MiB. FlashMoE rounds each source-to-expert slot to a whole row tile, so allocations change in steps.
- E3 at heavy skew dropped 35.76% of assignments at default capacity and 0.00% with no-drop capacity. Reserving room for every possible assignment changed data-buffer space from 150 to 1200 MiB per GPU and runtime from 1.374 to 2.200 ms.
- E5 increased routed experts per token from 3 to 12, quadrupling attempted expert assignments. Measured forward time changed from 1.344 to 2.815 ms. Allocation was 150 MiB at k=3, 150 at k=6 and 300 at k=12, reflecting the same tile rounding.

## Measurements

Times and live-memory values are means. Each row reports the number of independent timing and trace seeds. Baseline and FlashMoE use separate seeds. The accompanying repeat-summary CSV includes standard deviations and empirical p5/p95 across repeats on one node. GPU ranks are averaged within each repeat. At default capacity both implementations use CUDA-graph timing. For no-drop capacity the baseline uses eager timing because its variable-size dispatch needs host synchronization.

| Experiment | Tokens/GPU | k | Routing | Capacity | Timed / traced | FlashMoE ms | Baseline ms | Alloc MiB | Mean live MiB | Peak live MiB | Dropped assignments % |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | 1024 | 6 | uniform | default | 20 / 10 | 1.438 | 1.826 | 150 | 17.48 | 26.66 | 4.11 |
| E2 | 512 | 6 | uniform | default | 20 / 10 | 1.341 | 1.120 | 150 | 8.95 | 13.27 | 5.59 |
| E5 | 1024 | 3 | uniform | default | 20 / 10 | 1.344 | 1.119 | 150 | 8.92 | 13.08 | 6.03 |
| E3 | 1024 | 6 | heavy | default | 20 / 10 | 1.374 | 1.826 | 150 | 12.06 | 17.85 | 35.76 |
| E3 | 1024 | 6 | heavy | nodrop | 20 / 10 | 2.200 | 2.446 | 1200 | 16.80 | 28.81 | 0.00 |
| E3 | 1024 | 6 | mild | default | 20 / 10 | 1.417 | 1.826 | 150 | 16.22 | 24.45 | 11.36 |
| E3 | 1024 | 6 | mild | nodrop | 20 / 10 | 1.801 | 2.312 | 1200 | 17.84 | 28.51 | 0.00 |
| E3 | 1024 | 6 | uniform | nodrop | 20 / 10 | 1.616 | 2.350 | 1200 | 17.84 | 28.84 | 0.00 |
| E5 | 1024 | 12 | uniform | default | 20 / 10 | 2.815 | 3.006 | 300 | 37.44 | 57.94 | 2.71 |
| E2 | 2048 | 6 | uniform | default | 20 / 10 | 2.850 | 3.015 | 300 | 37.01 | 57.60 | 3.09 |
| E2 | 4096 | 6 | uniform | default | 20 / 10 | 4.595 | 5.680 | 450 | 68.98 | 105.75 | 2.46 |

## E1 · Live workspace and assignment flow

![Allocated, peak live, and average live workspace by buffer](charts/E1_allocated_vs_live.png)

The dispatch inbox and combine output each reserve 32 MiB per GPU, and expert staging reserves 22 MiB. The two additional 32 MiB send regions remain idle on this single-node run. Peak bars are computed separately for each buffer and averaged across GPU ranks and repeats. The peak of total live memory uses a single point on each GPU’s timeline because the buffers peak at different times.

![Live workspace timeline for each GPU](charts/E1_live_memory_timeline.png)

One pilot trace shows how workspace changes during a forward pass. The inbox fills first, expert staging holds intermediate outputs, and the combine buffer fills as results arrive back at the source GPU. Each panel starts at the first event on its own GPU clock. Use the unprofiled measurements for runtime comparisons.

![Accepted assignments from each source GPU to each expert-host GPU, with drops by source](charts/E1_token_flow.png)

The heatmap groups the 64 routed experts by the four GPUs hosting them. In this sweep trace, all four sources sent similar numbers of assignments to each destination. Still, individual source-to-expert slots overflowed their capacity, resulting in 1,023 dropped assignments out of 24,576 attempted assignments.

![Expert and combine tile lifetimes by GPU](charts/E1_tile_timeline.png)

Each horizontal row tracks a 128-row tile. Colored segments mark the span of GEMM0, GEMM1, or combine work. Gray segments show time spent waiting in a buffer. The two halves of each panel distinguish tiles processed by local experts from the source GPU’s own results arriving for combine.

![Accepted rows, unfilled capacity, and tile rounding across source-to-expert slots](charts/E1_capacity_padding.png)

Each of the 256 source-to-expert slots can admit up to 96 assignments and reserves a full 128-row tile. In the same sweep trace, 23,553 rows held accepted assignments, 1,023 usable rows were unfilled, and 8,192 additional rows came from tile rounding. A slot can have spare room while a different slot drops assignments.

## E2 and E5 · Scaling token count and routed top-k

![FlashMoE runtime and allocated workspace by tokens per GPU and routed top-k](charts/E2_E5_scaling.png)

E2 holds top-k at six and varies tokens per GPU. E5 holds tokens per GPU at 1,024 and varies top-k. Allocation stays at 150 MiB from 512 to 1,024 tokens in E2 and from top-3 to top-6 in E5 because those configurations fit the same rounded slot size. Runtime can increase within an allocation step as more assignments are processed. Runtime points show the median and whiskers show the empirical 5th to 95th percentiles across 20 repeats.

## E3 · Routing skew and capacity

![Dropped assignments, FlashMoE runtime, and reserved memory by routing skew and capacity](charts/E3_routing_and_capacity.png)

Under default capacity, heavier skew fills the busiest experts’ slots and increases dropped assignments. The heavy-skew case averaged 35.76% drops. No-drop capacity accepts all assignments and reserves 1,200 MiB per GPU, compared with 150 MiB at default capacity. The time bars reflect the work completed under each policy. A shorter default-capacity run can reflect discarded expert assignments.

## Comparison across workloads

![Allocated, average live, and peak live workspace across all 11 routed configurations](charts/memory_use.png)

The log scale shows the live-versus-allocated gap across the full sweep. The gap is largest in the no-drop cases, where every slot reserves space for its worst-case load. Points and whiskers show the median and empirical 5th to 95th percentiles across ten trace repeats.

![FlashMoE and the non-fused baseline across all 11 routed configurations](charts/baseline_comparison.png)

FlashMoE had lower mean runtime in nine of the 11 configurations. The baseline led at 512 tokens per GPU with top-6 and at 1,024 tokens per GPU with top-3. The chart shows medians and empirical 5th to 95th percentiles. The default-capacity comparison uses CUDA graphs for both implementations. The no-drop baseline uses eager timing.

## Correctness and scope

The original random-weight FlashMoE check had up to 1.3056% of output elements outside its native elementwise tolerance. In a separate random-weight trial, an independent PyTorch calculation used the exact accepted tokens, expert weights, and routing probabilities. FlashMoE relative RMS differences were 0.358–0.362% across ranks. One of 8,388,608 elements exceeded the contribution-scaled bound. The source of that outlier remains unresolved. A controlled combine test with known expert outputs passed on all four ranks. These measurements characterize a synthetic routed layer, with this accuracy qualification.

Trace validation checks for lost events, impossible buffer lifetimes, and consistency between trace bytes and the independently counted dispatch, staging, and combine bytes. Allocated bytes cover the data buffers; weights, KV cache and scheduler metadata are outside the total.

[Repeat statistics](moonlight-16b_repeats_summary.csv)
