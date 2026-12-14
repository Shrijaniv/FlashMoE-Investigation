# Moonlight routed-layer memory experiments — E1 pilot

One Perlmutter node with four NVIDIA A100-SXM4-40GB GPUs ran the Team 12 FlashMoE harness and non-fused baseline. Each GPU owns 16 of 64 routed experts. The workload uses synthetic BF16 tokens and weights, hidden width 2,048, and expert width 1,408. The base configuration routes each token to six experts. The model’s two shared experts and native sigmoid router are outside these measurements.

## Findings

- At 1,024 tokens per GPU, tracked data buffers reserve 150 MiB per GPU. Live data averaged 17.46 MiB (11.6%) and peaked at 26.40 MiB (17.6%), averaging the four GPU values within each repeat. The 150 MiB comprises 128 MiB of heap and 22 MiB of expert staging. The heap includes two inter-node send regions that remain unused on this one-node workload.
- The base layer took 1.432 ms with FlashMoE and 1.832 ms with the non-fused baseline. Their baseline-to-FlashMoE time ratio was 1.28×. These timings exclude routing and tracing.

## Measurements

Times and live-memory values are means. Each row reports the number of independent timing and trace seeds. Baseline and FlashMoE use separate seeds. The accompanying repeat-summary CSV includes standard deviations and empirical p5/p95 across repeats on one node. GPU ranks are averaged within each repeat.

| Experiment | Tokens/GPU | k | Routing | Capacity | Timed / traced | FlashMoE ms | Baseline ms | Alloc MiB | Mean live MiB | Peak live MiB | Dropped assignments % |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | 1024 | 6 | uniform | default | 5 / 3 | 1.432 | 1.832 | 150 | 17.46 | 26.40 | 4.00 |

## Live workspace during one forward pass

The four panels show one pilot trace, aligned to the first event on each GPU. Blue, orange and green track the inbox, expert staging and combine output. The execution overlaps these stages, so the peak of the sum differs from the sum of the individual peaks.

![Per-GPU Moonlight timeline](live_memory_stacked.png)

## Correctness and scope

The original random-weight FlashMoE check had up to 1.3056% of output elements outside its native elementwise tolerance. In a separate random-weight trial, an independent PyTorch calculation used the exact accepted tokens, expert weights, and routing probabilities. FlashMoE relative RMS differences were 0.358–0.362% across ranks. One of 8,388,608 elements exceeded the contribution-scaled bound. The source of that outlier remains unresolved. A controlled combine test with known expert outputs passed on all four ranks. These measurements characterize a synthetic routed layer, with this accuracy qualification.

Trace validation checks for lost events, impossible buffer lifetimes, and consistency between trace bytes and the independently counted dispatch, staging, and combine bytes. Allocated bytes cover the data buffers; weights, KV cache and scheduler metadata are outside the total.

[Repeat statistics](moonlight-16b_repeats_summary.csv)
