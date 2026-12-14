# Moonlight with two shared experts

Perlmutter four-A100 run. This report covers 11 configurations, with five timing repeats per implementation and four ranks per repeat.

Both implementations run the 64-expert routed branch followed by a local BF16 gated SiLU MLP with width 2,816 and a final output addition. The shared branch uses synthetic weights and is replicated on every GPU, at 33 MiB of weights per GPU. Routing is outside the timed region. These measurements use serial execution of the two branches.

| Tokens per GPU | Routed k | Routing | Capacity | FlashMoE routed ms | FlashMoE combined ms | Baseline routed ms | Baseline combined ms | Shared activation peak MiB per GPU |
|---:|---:|---|---|---:|---:|---:|---:|---:|
| 512 | 6 | uniform | default | 1.349 | 1.468 | 1.120 | 1.232 | 8.25 |
| 1024 | 3 | uniform | default | 1.351 | 1.564 | 1.117 | 1.323 | 17.38 |
| 1024 | 6 | heavy | default | 1.375 | 1.587 | 1.830 | 2.053 | 17.38 |
| 1024 | 6 | heavy | nodrop | 2.233 | 2.443 | 2.506 | 2.724 | 17.38 |
| 1024 | 6 | mild | default | 1.424 | 1.636 | 1.828 | 2.052 | 17.38 |
| 1024 | 6 | mild | nodrop | 1.763 | 1.975 | 2.316 | 2.494 | 17.38 |
| 1024 | 6 | uniform | default | 1.439 | 1.649 | 1.827 | 2.051 | 17.38 |
| 1024 | 6 | uniform | nodrop | 1.623 | 1.835 | 2.314 | 2.493 | 17.38 |
| 1024 | 12 | uniform | default | 2.807 | 3.024 | 3.006 | 3.227 | 17.38 |
| 2048 | 6 | uniform | default | 2.839 | 3.262 | 3.013 | 3.428 | 35.88 |
| 4096 | 6 | uniform | default | 4.616 | 5.409 | 5.678 | 6.448 | 66.00 |

At the base setting, including the shared experts increased FlashMoE runtime by +0.210 ms and baseline runtime by +0.224 ms. The FlashMoE-to-baseline speedup changed from 1.27× to 1.24×.

Shared activation peak is the incremental PyTorch allocation during the standalone shared stage and final addition, with routed output already allocated. It excludes weights, CUDA allocator reserve, and FlashMoE NVSHMEM memory. The original routed traces describe the buffers inside FlashMoE. A single microsecond-resolved waveform for the combined layer was not measured.

Default-capacity timing uses CUDA graphs for both implementations. The no-drop baseline uses eager timing because its dispatch sizes require a host synchronization. The combined FlashMoE correctness check compares against the native routed reference plus the sum of two explicit FP32 shared MLPs.

## Shared-expert runtime and workspace

![Routed-only and combined runtimes, with peak shared activations per GPU](charts/shared_expert_comparison.png)

In the left panel, each open dot is the routed-only mean and each filled dot is the mean with both shared experts and the final addition. The horizontal segment shows the added time on the same implementation and setting. At 1,024 tokens per GPU and top-6 with uniform routing and default capacity, the shared branch added 0.210 ms to FlashMoE and 0.224 ms to the non-fused baseline. FlashMoE remained 1.24× faster with the shared branch included.

The right panel shows peak incremental shared activations per GPU. All eight settings with 1,024 tokens per GPU measured 17.38 MiB because both shared experts process every local token, regardless of routed top-k, skew, or capacity. The peak rose to 66 MiB at 4,096 tokens per GPU. The separate 33 MiB of shared weights per GPU is outside the activation bars.
