# Team 12 FlashMoE experiment harness

Terminal workflow for reproducible, model-shaped MoE-layer experiments on Perlmutter.
Everything lives in this directory; the upstream FlashMoE checkout and existing terminals
are not modified. Each execution creates a unique run directory with per-rank records.

## Current coverage

- JSON model/workload configurations, validation and 22 E1-E5 configurations.
- Slurm submission with resource requests derived from the configuration.
- A GPU runner using the selected FlashMoE source checkout and synthetic gated-MLP inputs/weights.
- Controlled balanced/mild/heavy-skew assignments with distinct experts per token and equal combine weights.
- Exact **requested payload capacities** for 17 native workspace allocations, obtained from native context
  dimensions and C++ `sizeof` expressions matching `bootstrap.cuh`. These are not allocator-reserved sizes.
- Input/output/weight tensor accounting, device/PyTorch memory snapshots, CUDA-event timings and reference-check mode.
- Raw SM-profiler/Chrome Trace JSON import, normalized memory-lifetime import, validated analysis, CSV export,
  and headless plotting.
- CPU-only fixtures and tests for the data pipeline. Fixtures are labeled and excluded from comparison CSVs by default.

**Boundary:** `execution.profile: true` (or `--profile`) enables SM-profiler and records producer/final-consumer
task completions for `gemm0_staging`. Useful bytes are tracked from producer CTA completion to final consumer
CTA completion; reuse boundaries are conservative at task granularity. This covers the intermediate
workspace only. Dispatch/combine heaps and scheduler/bookkeeping lifetimes still need additional hooks.
Without profiling the summary says `live_memory_status: unavailable`. It never estimates live bytes from CUDA
event timings or `nvidia-smi`. `trace_protocol.md` specifies the event contract.

This is a synthetic single-layer benchmark, not full Mixtral inference or vLLM integration. It does not use
pretrained router weights. Other backends would require separate adapters. Shared-expert architectures are
explicitly rejected until an adapter accounts for them. Configurable dimensions support other routed,
gated-SiLU BF16/FP16 MoE layers.

## First local validation (no GPU or third-party dependencies)

From the SYSML workspace:

```bash
python3 -m unittest discover -s experiment_harness/tests -v
python3 experiment_harness/run_experiment.py --config experiment_harness/configs/mixtral.json --dry-run
python3 experiment_harness/demo.py --output /tmp/team12-harness-demo
python3 experiment_harness/analyze.py --results /tmp/team12-harness-demo --include-fixtures
```

The demo refuses to overwrite an existing `SYNTHETIC-FIXTURE` directory. Use a fresh output directory to repeat it.
The dry-run allocates no GPU memory and creates no experiment results.

## Perlmutter setup

Copy `experiment_harness/` to your Perlmutter working directory. This validation harness defaults to the compatible snapshot in `vendor/FlashMoE/`. The poster benchmark drivers are in the separate top-level `FlashMoE/` tree. Set `HARNESS_FLASHMOE_ROOT` to override the validation snapshot with a compatible checkout.
The local checkout is used even when `flashmoe-py` is also installed in Conda.
The adapter normalizes enum formatting in process for Python 3.10 JIT compatibility.

Use the previously created `flashmoe` environment. GPU execution additionally requires a compatible CUDA
driver/toolkit, CMake >= 3.28, a C++20 compiler, Ninja, discoverable NVSHMEM and MathDx/cuBLASDx packages,
and working NVSHMEM communication. Package import success is not a GPU execution test.
The JIT can download CPM/pybind11/dependencies on its first build; cache them in advance if compute-node
network access is restricted. The code never starts GPU jobs on the login node.

On the login node:

```bash
module load conda
conda activate flashmoe
export HARNESS_CONDA_ENV=flashmoe
export HARNESS_ENV_FILE=/absolute/path/to/your-working-cuda-nvshmem-mathdx-environment.sh
export HARNESS_FLASHMOE_ROOT=/absolute/path/to/experiment_harness/vendor/FlashMoE
export HARNESS_BUILD_JOBS=4
```

`HARNESS_ENV_FILE` is optional if the allocation already has the correct environment. It should load your
working CUDA/compiler modules and set `NVSHMEM_LIB_HOME`, `MATHDX_ROOT`, `CMAKE_PREFIX_PATH`, and library
paths for your installation. Set NVSHMEM heap size large enough for the selected capacity. Multi-node runs
also need a site-validated NVSHMEM transport/bootstrap setup. The harness does not guess those paths or
alter shell startup files. Without an override, `launch.slurm` sources the included `perlmutter_env.sh`,
which uses Team 12's existing CUDA 13/NVSHMEM 3.4.5/MathDx 26.10 installation. The build uses the
MathDx-bundled CUTLASS and device-link LTO. Set `HARNESS_BUILD_TAG` when changing compilers/toolkits/libraries to force a new
JIT cache key; the source digest already invalidates source changes.

## GPU smoke test and first Mixtral run

First inspect the command, then submit the small correctness test:

```bash
python experiment_harness/submit.py --config experiment_harness/configs/smoke.json --results "$SCRATCH/team12-results"
python experiment_harness/submit.py --config experiment_harness/configs/smoke.json --results "$SCRATCH/team12-results" --submit
```

`submit.py` requests the configured node/GPU count and `gpu&hbm40g` by default. Change `--constraint`,
`--time`, or `--account` as needed. Keep GPU type constant for comparisons. Slurm stdout/stderr are written
under `results/slurm_logs/`; each log prints `RUN_DIR=...` once the distributed runner initializes.

For Mixtral correctness, copy `configs/mixtral.json` to a new config, set `execution.mode` to `check`,
and use a small global token count divisible by the GPU count (for example 128). Run that separately
from timing mode. Reference tensors intentionally do not exist during benchmark runs. Check mode reports
absolute errors and a relative RMS error, so a near-zero output cannot pass only because the absolute
tolerance is loose. It uses zero biases and a PyTorch reference with intermediate dtype rounding.

After correctness succeeds, submit the provided Mixtral baseline:

```bash
python experiment_harness/submit.py --config experiment_harness/configs/mixtral.json --results "$SCRATCH/team12-results" --submit
```

For a pre-existing, single-node GPU allocation exposing exactly the configured GPUs:

```bash
torchrun --standalone --nproc-per-node=1 experiment_harness/run_experiment.py \
  --config experiment_harness/configs/mixtral.json --results "$SCRATCH/team12-results"
```

Do not nest that command inside an `srun` that launches one copy per GPU. The Slurm script uses one
torchrun agent per node, with all assigned GPUs visible to that agent. It validates visibility and world size.
The multi-node path is supplied but still needs validation on the site's communication environment.

## Experiment sweeps

Use `submit.py` or provide the original harness directory as a third argument to `launch.slurm`.
Slurm copies scripts into a spool directory, so the batch script cannot infer its original location.

```bash
python experiment_harness/make_matrix.py --output experiment_harness/generated_configs
```

Inspect and submit selected files using `submit.py`. Generation never submits jobs automatically.
Start with E1 and E2/E4 before running the full set.

- E1: a baseline native allocation inventory. Detailed data liveness needs the additional hooks.
- E2/E4: global token counts 512, 1024, 2048, 4096 crossed with 1, 2, 4 GPUs.
- E3: uniform, mild skew and heavy skew with fixed tokens and top-k.
- E5: half/original/double top-k; Mixtral's 1 and 4 are architectural variations, native top-k is 2.
- E4 placement: four total GPUs arranged as 1x4, 2x2, 4x1 nodes x GPUs/node.

The runner keeps global token count fixed and divides it across ranks. Eight experts must divide evenly
across the EP group. Capacity is `tokens_per_rank` for every expert/source-rank pair in every routing mode:
this preserves all assignments, including heavy skew, and holds capacity constant within an E3 comparison.
It is intentionally larger than the upstream average-load default and must be reported in results.
Tile rounding can add additional padding. E5 can therefore change live demand without changing capacity.

`phase` is a descriptive `layer`, `prefill_like`, or `decode_like` label. It is not evidence of full-model
prefill/decode or a KV cache. Add real serving adapters before making those claims. The current runner
initializes a new context per run; it does not measure retained capacity across changing workload steps.

## Results and analysis

```text
results/<UTC timestamp>-<config hash>-<random suffix>/
  config.json                     # resolved experiment settings
  manifest.json                   # status, scope, expected ranks, measurement limits
  manifest.rank<N>.json            # GPU, source hash/commit, versions, host, Slurm, transport settings
  status.rank<N>.json              # explicit success/failure
  allocations.rank<N>.jsonl        # native workspace and Torch tensor capacities
  layout.rank<N>.json              # actual capacity/tile/block layout
  telemetry.rank<N>.jsonl          # aggregate memory snapshots, not liveness
  routing.rank<N>.json             # assignment counts, seed, hash, dropped-count validation
  timings.rank<N>.jsonl            # repetition/iteration CUDA-event timing
  correctness.rank<N>.json         # check result, or explicitly not run
  logs/                           # build output and failure traceback
  traces/                         # optional original SM traces and import provenance
  memory_trace.rank<N>.json        # optional clock/window/coverage metadata
  events.rank<N>.jsonl             # optional normalized physical-region lifetime events
  summary.json                    # derived metrics
  timeline.json                   # reconstructed, per-rank measured timelines
  figures/
```

Run analysis on a results root or a single run directory:

```bash
python experiment_harness/analyze.py --results "$SCRATCH/team12-results"
```

It writes per-run summaries and a root `summary.csv` plus `analysis_errors.json`. Failed/incomplete runs,
missing iterations, invalid routing, trace overflow, overlapping physical regions, and unmatched lifetime
events are rejected. The command returns nonzero when any run is rejected while preserving valid results.
The CSV excludes synthetic fixtures unless `--include-fixtures` is passed.

Performance uses CUDA events on FlashMoE's external CUDA stream around **forward including output reset**.
It excludes routing setup, initialization, JIT, warmup, host barriers, and reference checks. Every measured
iteration synchronizes ranks first. Distributed latency is the maximum duration of the matching iteration
across ranks. Report it as layer-forward latency, not full serving latency. The repetitions use one process
and allocation; submit independent runs to measure between-job variability.

Headless plots:

```bash
python -m pip install -r experiment_harness/requirements-analysis.txt
python experiment_harness/plot.py --run /absolute/path/to/results/RUN_ID
```

Plots show capacities by allocation scope and, when valid traces exist, live bytes over time per rank/step.
No GUI is needed. Raw SM traces can optionally be inspected with Perfetto later.

## Import SM-profiler and memory traces

```bash
python experiment_harness/import_trace.py --run /path/to/RUN_ID --rank 0 --kind sm --source /path/to/trace.json
python experiment_harness/import_trace.py --run /path/to/RUN_ID --rank 0 --kind memory \
  --source /path/to/events.jsonl --metadata /path/to/memory_trace.json
python experiment_harness/analyze.py --results /path/to/RUN_ID
```

Imports preserve the source files, record SHA256 provenance and refuse to overwrite attached traces.
SM trace event-duration sums may overlap across warps and are not wall time, hardware utilization, or
memory measurements. Cross-GPU peak live memory requires clock alignment and is deliberately not inferred.
The initial memory analyzer requires each region to be dead at a step boundary; represent a continuous
multi-step lifetime with one longer window until a cross-step allocator adapter is implemented.

## Profiling, prebuilding, and campaigns

Set `execution.profile` to `true` in a submitted config, or append `--profile` to a direct
`run_experiment.py` invocation. The adapter generates a private header overlay and uses
`vendor/sm-profiler` at revision `71fb1c1629ded75ada34422951f264aa2f3a0832`.
It exports `traces/sm.rank<N>.json`, raw `traces/tasks.rank<N>.json`, normalized memory events, and
`profiling.rank<N>.json` with profiler allocation sizes. Default capacity is 2048 tasks per CUDA block;
overflow fails the run. Raise `--trace-capacity` when needed.

Normal timing samples in a profiled binary have recording disabled. One extra step records events.
Compare that capture with a matched uninstrumented benchmark:

```bash
python experiment_harness/compare_overhead.py --baseline /path/to/baseline/RUN_ID \
  --profiled /path/to/profiled/RUN_ID --output /path/to/overhead.json
```

This is a single-capture overhead estimate. Repeat independent matched runs for robust statistics.

Prebuild an A100 kernel on a login node without initializing CUDA or running GPU work:

```bash
module load conda
conda activate flashmoe
source experiment_harness/perlmutter_env.sh
python experiment_harness/prebuild.py --config experiment_harness/configs/smoke.json \
  --cache "$SCRATCH/.cache/team12_harness" --log "$SCRATCH/team12-build-logs/smoke.log"
```

Add `--profile` for the instrumented variant. `HARNESS_BUILD_JOBS` defaults to four CPU build workers.
Prebuilding and GPU execution share an artifact cache.

Inside a one-node allocation exposing four GPUs, launch one campaign process:

```bash
python experiment_harness/run_campaign.py --suite validate --results "$SCRATCH/team12-harness-results"
python experiment_harness/run_campaign.py --suite single-node --results "$SCRATCH/team12-harness-results"
```

Validation runs smoke, traced smoke, Mixtral-shaped correctness on 1/2/4 GPUs, and matched baseline/profiled
benchmarks. The single-node suite runs the one-node E1-E5 cases with profiling enabled. Each suite stops at
the first failure and preserves earlier outputs. Each writes `campaign.json`, per-case launcher logs, and
organized run folders. It restricts visible GPUs per case while holding global tokens fixed. Allow enough
wall time for compilation and execution; prebuilding reduces GPU idle time. Submit multi-node placement cases separately.

## Validation status

CPU tests, configuration dry-runs, Slurm syntax, and the synthetic collection/analysis pipeline can be
validated locally. GPU JIT compilation, kernel correctness, measured timing, and multi-node communication
must be validated on Perlmutter. Deployment and measured validation status are recorded in
`PERLMUTTER_STATUS.md`; synthetic fixtures remain separate from GPU results.
