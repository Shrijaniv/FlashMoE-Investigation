# Reproducing the results

Run the commands below from the `code/` directory. Keep the included observations and charts as the reference for the poster.

## Redraw the five-model charts from exported measurements

Install Python with NumPy and Matplotlib, then run:

```sh
python -m pip install numpy 'matplotlib>=3.7,<4'
python analysis/plot_scenarios.py \
  --scenario-csv experiments/five-model-comparison/scenario_data.csv \
  --out comparison-redrawn
```

This mode redraws the scenario and experiment comparisons from the saved point estimates. The export carries repeat counts. The original empirical p5–p95 whiskers require the original repeat summaries. Tile schematics and per-GPU traces are supplied as saved figures.

## Check the harness on a CPU

From `code/`, extract the bundled validation source snapshot with `tar -xzf additional-source.tar.gz` before running the tests.
```sh
python -m unittest discover -s experiment_harness/tests -v
python experiment_harness/run_experiment.py --config experiment_harness/configs/mixtral.json --dry-run
```

The [harness guide](../experiment_harness/README.md) documents the Slurm, CUDA, NVSHMEM, and compiler environment. Its validation fixtures demonstrate instrumentation and trace analysis. Run actual GPU jobs with an appropriate allocation and dependency setup.

## Recompute Moonlight’s shared-expert report from rank CSVs

```sh
python experiments/moonlight/shared/shared_report.py \
  experiments/moonlight/shared/shared-62554364 moonlight-shared-redrawn.md --full
```

## Original cluster inputs

The raw-input plotting path takes `--team-root` and optional `--qwen235-results`. It expects the original Perlmutter directory layout with the Mixtral run exports and `.npz` traces (full reproduction archive only), the Moonlight routed sweep, the Qwen timing/allocator exports and timeline summaries, and the `moe_timeline.py` tool. The Moonlight trace plotting script also imports `moe_plot_flow.py`. The shared-expert staging script generates patched runners from `moe_harness.py` and `moe_baseline.py`. The full reproduction archive contains the raw trace inputs in their original directory layout. From its `code/` directory, run:

```sh
python analysis/plot_scenarios.py --team-root . --out comparison-from-raw
```

**One known difference from the poster.** The poster export shows 5.93 ms for FlashMoE on the Mixtral-8x7B base case. Rerunning from the measurement archive gives 6.02 ms. The poster's input folder had the first E1 run, which landed on an 80 GB A100 (5.66 ms), under the plain filename. That run is now `FlashMoE/results/E1_mixtral-8x7b_80gb.csv`, and the 40 GB rerun is `E1_mixtral-8x7b.csv`. The base ratio moves from 0.667 to 0.657 (baseline ÷ FlashMoE), and every other value matches.

The Qwen3-235B lost-event warning at 4,096 tokens is expected. The measured timings and allocation are retained and live-memory fields stay blank.

The Moonlight shared-expert staging helper expects to run from a disposable copy of `FlashMoE/` with `shared_experts.py` alongside the runners. `stage_shared.py` writes the two shared runner variants there. The historical Slurm file records the exact launch setup and expects those generated runners under the submission directory's `FlashMoE/`.

## Redraw the Moonlight trace figures and padded-tile figures

The Moonlight command uses the raw-sweep directory in the full reproduction archive. The padded-tile command works directly with this compact submission.
```sh
PYTHONPATH=FlashMoE/postprocess:FlashMoE/plots \
  python experiments/moonlight/routed/plotting/plot_moonlight.py \
  experiments/moonlight/raw-sweep moonlight-redrawn
python FlashMoE/plots/moe_plot_padding.py \
  experiments/five-model-comparison/scenario_data.csv padding-redrawn
```

The Moonlight scratch snapshot under `experiments/moonlight/original-run/` (from the additional source archive) holds the launch scripts, the shared-expert runner variants and the pre-adaptive-tile bindings that ran the sweep. Files identical to `FlashMoE/` were removed; see its `FlashMoE/NOTE.md`.
