# Team 12 | Investigating Memory and Performance in FlashMoE

[Poster](poster.pdf) by Harsh Desai, Madur Malliah, Shrijani Vemulapally, Allen Vinoy and Sai Vamsi Allada.

**Research question.** When does fusing a mixture-of-experts layer into one persistent megakernel help or hurt inference speed and memory use, and which properties of the model and workload decide the outcome?

We answer it with [FlashMoE](https://github.com/osayamenja/FlashMoE), which runs dispatch, expert GEMMs and combine as one GPU kernel. We compare it with a non-fused NCCL + cuBLAS baseline on the shapes of five MoE models, asking two things:
- How much of FlashMoE's reserved workspace holds useful data during a forward pass?
- Under what conditions does the fused kernel beat the baseline?

## Summary of findings

These follow the [poster comparison summary](code/experiments/five-model-comparison/RESULTS_SUMMARY.md) and the [cross-model report](code/experiments/five-model-comparison/RESULTS_ALL_MODELS.md).

**Two findings held across the comparison.**
- FlashMoE reserved substantially more workspace than it used at any instant.
- Keeping all assignments under heavy skew required much more memory.

The speed ranking varied even between models with the same expert count and top-k.

- **Which implementation wins depends on the experts' shape.**
  - With a few large experts (Mixtral-8x7B and 8x22B), the non-fused baseline is 1.5–1.9× faster than FlashMoE in every setting.
  - With many small experts (Moonlight-16B and Qwen3-30B), FlashMoE is faster in 9 of 11 settings each, taking as little as 0.58× the baseline's time.
  - The baseline also won 10 of 11 Qwen3-235B settings, with a near tie at top-16. Qwen3-30B and Qwen3-235B share 128 experts and top-8, but at the base setting Qwen3-30B favored FlashMoE (1.938 vs. 2.174 ms) while Qwen3-235B favored the baseline (6.968 vs. 4.808 ms). So expert dimensions belong in the explanation alongside expert count and top-k.
- **Reserved versus live workspace (E1).** At the base setting, the Mixtral shapes used roughly half of the reserved data-buffer space at peak, Moonlight about 18%, and both Qwen models about 11%. Three effects explain the gap:
  - Each slot reserves whole row tiles even when it admits fewer rows.
  - Both inter-node send regions stay idle on one node.
  - Dispatch, staging and combine peak at different times.
- **The cost of no-drop capacity (E3).** With heavy skew and default capacity, about 35–46% of assignments were dropped. No-drop brought drops to zero, increased the reserved workspace 4× (Mixtral) to 8× (Moonlight, Qwen), and multiplied FlashMoE runtime by 1.30–2.06×.
- **Padded tiles explain the small-expert losses.** Moonlight and Qwen3-30B lose only when each expert slot is less than 40% of a 128-row tile.
- **Follow-up: matching FlashMoE's tile to the slot fixes that.** With [adaptive tiles](code/experiments/adaptive-tiles/README.md), Qwen3-30B wins every setting tested and FlashMoE allocates up to 4× less. Qwen3-235B and Mixtral still lose, as the cross-model report explains:
  - Qwen3-235B is limited by re-reading expert weights once per source GPU.
  - Mixtral is limited by cuBLAS's faster large GEMMs.

Full tables, charts and caveats are in the [cross-model report](code/experiments/five-model-comparison/RESULTS_ALL_MODELS.md). Poster-figure data is in the [comparison summary](code/experiments/five-model-comparison/RESULTS_SUMMARY.md).

## How to navigate

The main benchmark, baseline and analysis code in `code/` can be browsed directly. Two archives hold the rest; extract both inside `code/` to restore their original relative paths:
- The [additional source archive](code/additional-source.tar.gz) contains the FlashMoE snapshot the harness tests need (`experiment_harness/vendor/FlashMoE`) and the files from the Moonlight scratch checkout that differ from `FlashMoE/`.
- The [measurement archive](code/measurement-csvs.tar.gz) contains the original result CSVs for all five models, in the layout `analysis/plot_scenarios.py --team-root` expects.

`code/` includes result summaries, charts and two example traces (`code/FlashMoE/traces/`). All other per-rank traces are in the team's full reproduction archive.

- **[Five-model comparison](code/experiments/five-model-comparison/README.md):** links the poster to the 55 model–scenario results and the E1–E5 charts. The [cross-model report](code/experiments/five-model-comparison/RESULTS_ALL_MODELS.md) adds the padded-tile analysis, adaptive tiles, the comparison with the paper and threats to validity.
- **[Adaptive tiles](code/experiments/adaptive-tiles/README.md):** follow-up experiment, code and data.
- **[Moonlight routed sweep](code/experiments/moonlight/routed/full/moonlight-results.md):** timing and trace summaries, a pilot with correctness checks, and plots for all 11 settings. The [shared-expert study](code/experiments/moonlight/shared/shared-62554364/moonlight-shared-results.md) measures the extra branch separately.
- **Mixtral-8×7B:** the [E1–E5 sweep report](code/experiments/mixtral-8x7b/report_mixtral-8x7b.md) and the detailed [early experiment report](code/experiments/mixtral-8x7b/report_mixtral-7B.md). The [run notes](code/notes/mixtral-experiment-process.md) record the method and corrections behind it.
- **[Mixtral-8×22B report](code/experiments/mixtral-8x22b/report_mixtral-8x22b.md)** (50 repeats).
- **[Qwen3-30B report](code/experiments/qwen3-30b/REPORT_qwen_30b_a3b.md)** (50 repeats).
- **Code:** [code/FlashMoE](code/FlashMoE/README.md) holds the CUDA implementation and Python bindings (`csrc/`, `flashmoe/`, with our patches) and our code, sorted by role:

  | Folder | Contents |
  |---|---|
  | [bench/](code/FlashMoE/bench) | Runners: `moe_harness.py` (one FlashMoE configuration: timing, memory, traces, checks), `moe_baseline.py` (non-fused baseline), `prebuild_kernels.py`, `nvshmem_init_test.py` |
  | [postprocess/](code/FlashMoE/postprocess) | Turn traces and runs into summaries: `moe_timeline.py`, `moe_buffers.py`, `moe_results.py`, `moe_repeats_summary.py`, `moe_allocator_sim.py` |
  | [plots/](code/FlashMoE/plots) | Chart generators: per-trace (`moe_plot.py`, `moe_plot_flow.py`), per-model (`moe_plot_model.py`), cross-model (`moe_plot_padding.py`, `moe_plot_tiles.py`), early Mixtral-8×7B report (`moe_plot_e1.py`, `moe_plot_summary.py`, `moe_plot_baseline.py`) |
  | [scripts/](code/FlashMoE/scripts) | Launchers: `run_model.sh` (E1–E5 for any model), `run_tile_sweep.sh` and `prebuild_tile_sweep.sh` (adaptive tiles), `run_e4_1gpn.sh` and `run_e4_diag.sh` (multi-node) |
  | [scripts/legacy/](code/FlashMoE/scripts/legacy) | The older launchers that produced the early Mixtral results |
  | `results/`, `traces/` | Result CSVs and two example traces |

  Run everything from `code/FlashMoE`. Each script finds the folder itself, so `import flashmoe` loads the patched package.
- **[Experiment harness](code/experiment_harness/README.md):** an independent, configuration-driven harness with cluster launch, native instrumentation, trace conversion and CPU tests.
- **Notes:**
  - [Setup and running](code/notes/FLASHMOE_SETUP.md): environment, build, every launcher, gotchas
  - [Methods](code/notes/METHODS.md): models, E1–E5, harness, memory layout, routing control, tracing
  - [Reproduction guide](code/analysis/README.md): redraw the comparisons from the included results and check the harness

### Quick start (Perlmutter, 4× A100 40 GB)

```bash
# once: a CUDA 13 conda env (see notes/FLASHMOE_SETUP.md)
cd code/FlashMoE
GPU='salloc -N 1 --gpus=4 -C gpu&hbm40g -A <account> -q interactive -t 01:30:00 srun -N 1 -n 1 --gpus-per-node=4'
$GPU scripts/run_model.sh qwen3-30b check      # correctness first
$GPU scripts/run_model.sh qwen3-30b E1         # also E2, E3, E5; REPEATS=N for distributions
scripts/run_model.sh qwen3-30b plots           # login node: charts into experiments/qwen3-30b/charts
scripts/prebuild_tile_sweep.sh qwen3-30b && $GPU scripts/run_tile_sweep.sh qwen3-30b   # adaptive tiles
python plots/moe_plot_padding.py && python plots/moe_plot_tiles.py                      # cross-model charts
```

NVSHMEM 3.4.5 (CUDA 13) and MathDx 26.10 are not included. Set `NVS` and `MATHDX_ROOT` before you `source flashmoe-env.sh`.

## Problem and methodology

A mixture-of-experts layer routes each token to a subset of expert networks. One token sent to one expert is an **assignment**. The GPU that owns an expert receives the token’s activation, performs two matrix-multiplication stages with an intermediate gated activation, and returns the expert result to the originating GPU for weighted combination. FlashMoE fuses those stages into a single device program so transfers and computation can overlap.

The main experiment used one Perlmutter node with four 40 GB NVIDIA A100 GPUs. We benchmarked one synthetic routed layer for each of five model shapes, controlling routing and using synthetic weights and activations. Timing excludes routing and event recording. Default-capacity timings use CUDA graphs for both implementations. The baseline switches to eager execution for no-drop because variable dispatch requires host synchronization.

The kernel traces mark when dispatch inputs arrive, expert intermediates are produced and consumed, and return values are combined. The analysis reconstructs live bytes on each GPU’s own timeline. Reserved workspace includes data buffers and idle inter-node send regions. Model weights, attention cache, and scheduler metadata are outside these totals.

## Experiments and observations (poster)

Open the individual guides for [E1](code/experiments/e1-live-memory/README.md), [E2](code/experiments/e2-token-scaling/README.md), [E3](code/experiments/e3-routing-capacity/README.md), [E4](code/experiments/e4-node-placement/README.md), and [E5](code/experiments/e5-top-k/README.md).

- **E1, live workspace.** The base case uses 1,024 tokens per GPU, native routed top-k, uniform routing, and default capacity. Peak live workspace was about 49–51% of the reservation for Mixtral, 18% for Moonlight, and 11–12% for the Qwen shapes. Poster Figures 5 and 6 show the different lifetimes of dispatch, staging, and combine.
- **E2, token scaling.** Increasing tokens increases attempted assignments. FlashMoE reserves whole 128-row tiles per source–expert slot, so allocation increases in steps. A workload can grow within the same allocation step.
- **E3, routing skew.** Default capacity dropped about 35–46% of assignments under heavy skew. No-drop accepted all assignments, raised FlashMoE reservation 4–8×, and increased FlashMoE runtime by 1.30–2.06×. Figure 2 shows percentage points of drops eliminated, the reservation ratio, and the runtime ratio separately.
- **E4, node placement.** In the project files, E4 moves a two-GPU Mixtral-8×7B test from one node to two. The baseline was about 10–12% slower across nodes. One two-node FlashMoE run failed during communication startup and the other was unrun. The poster reuses the E4 label for the top-k sweep.
- **E5, top-k.** Changing the number of expert selections per token changes the useful rows per tile. In poster Figure 4, Qwen3-30B at top-4, top-8, and top-16 occupied 25%, 50%, and 100% of one tile nominally. FlashMoE ran in roughly 1.87 to 2.16 ms while the baseline grew from 1.48 to 3.71 ms.

FlashMoE led in nine of 11 settings each for Moonlight and Qwen3-30B. Both Mixtrals favored the baseline throughout. The larger Qwen favored the baseline in ten settings and was effectively tied at top-16. The two Qwen shapes use the same expert count and top-k, but different matrix widths, so tile fill alone cannot explain the winner. The Qwen3-235B trace at 4,096 tokens lost events, so its live-memory values are blank in the comparison CSV.

In poster Figure 1, the ratio is baseline time divided by FlashMoE time. Figures 3 and 4 use the reciprocal. Figure 2’s runtime multiplier instead compares no-drop and default for the *same* implementation.

- **Follow-up, adaptive tiles.** This is an opt-in tile height, `FLASHMOE_TILE_M`, that matches the tile to the slot. On Qwen3-30B it turned the top-4 and 512-token losses (1.25–1.26×) into wins (0.90–0.91×), and improved the base case from 0.89 to 0.73. Qwen3-235B improved by 21–29% but still loses. See the [adaptive-tiles guide](code/experiments/adaptive-tiles/README.md).

## Model and experiment guides

- [Mixtral-8×7B](code/experiments/mixtral-8x7b/README.md) and [Mixtral-8×22B](code/experiments/mixtral-8x22b/README.md)
- [Moonlight-16B](code/experiments/moonlight/README.md), [Qwen3-30B](code/experiments/qwen3-30b/README.md), and [Qwen3-235B](code/experiments/qwen3-235b/README.md)
- [Adaptive tiles](code/experiments/adaptive-tiles/README.md), the [allocator replay study](code/experiments/allocator-study/allocator_study.md), and the [extended cross-model report](code/experiments/five-model-comparison/RESULTS_ALL_MODELS.md)

## Limitations

- One synthetic MoE layer, not an end-to-end model. Weights, tokens and routing are random, and skew comes from a router bias.
- The baseline runs one cuBLAS GEMM per expert, not a grouped GEMM. A grouped GEMM would narrow FlashMoE's wins on the many-expert models.
- Single node only. Two-node FlashMoE (E4) crashes inside NVSHMEM startup, before any FlashMoE code runs.
- Moonlight runs its routed experts with softmax routing. Its shared experts are measured separately.
- Repeats per configuration vary: Mixtral-8x7B has 1 seed, Moonlight 20, and Mixtral-8x22B and Qwen3-30B 50. The Qwen3-235B E1–E5 runs are archived but not written up.

## Credits

- FlashMoE by Osayamen Jonathan Aimuyo et al. See its [README](code/FlashMoE/README.md), [license](code/FlashMoE/LICENSE) and [citation](code/FlashMoE/CITATION.cff).
- [sm-profiler](https://github.com/leepoly/sm-profiler), vendored in `experiment_harness/vendor/sm-profiler/`, records the in-kernel events.
- Runs used NERSC Perlmutter (project m4999).
