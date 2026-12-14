# Moonlight-16B

- [Routed sweep report](routed/full/moonlight-results.md), [pilot and correctness checks](routed/pilot/moonlight-results.md), and [one-pass memory timeline](routed/full/charts/E1_live_memory_timeline.png)
- [Repeat summaries](routed/full/moonlight-16b_repeats_summary.csv) and [model launcher](../../FlashMoE/scripts/run_model.sh)
- [Shared-expert report](shared/shared-62554364/moonlight-shared-results.md), [shared expert implementation](shared/shared_experts.py), and [source staging script](shared/stage_shared.py)

The main sweep measures the 64 routed experts. The separate shared-expert sweep measures the extra local branch, which processes every token, plus the sum of the branch outputs.

In the full reproduction archive, the `raw-sweep/` directory contains the original result CSVs and four-rank traces for all ten trace repeats in each of the 11 routed settings. The trimmed `original-run/` in the [additional source archive](../../additional-source.tar.gz) keeps only the files that differ from `FlashMoE/`. The full `original-run/` directory preserves the scratch checkout that ran the sweep, its launch scripts and verification utilities, and the exact shared-expert driver variants.
