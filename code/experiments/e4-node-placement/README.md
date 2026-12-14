# E4 | Node placement

This test holds the GPU count at two and compares one NVLink node with two Slingshot nodes at 1,024 and 4,096 tokens per GPU. The non-fused baseline slowed by about 10–12% across nodes. The two-node FlashMoE job at 1,024 tokens failed during NVSHMEM startup, leaving no valid two-node FlashMoE time.

- [Setup, diagnostic attempts, and observations](E4_MULTINODE_HANDOFF.md)
- [E4 launcher](../../FlashMoE/scripts/run_e4_1gpn.sh) and [NVSHMEM diagnostics](../../FlashMoE/scripts/run_e4_diag.sh)
- [Single-node baseline CSV](../../FlashMoE/results/E4_1gpn_baseline_1node.csv), [two-node baseline CSV](../../FlashMoE/results/E4_1gpn_baseline_2node.csv), and [FlashMoE CSV](../../FlashMoE/results/E4_1gpn_mixtral-8x7b.csv)
- [Placement chart](../five-model-comparison/experiments/E4_node_placement.png)
