# Setup and running on Perlmutter

Verified 2026-11-02: `quickstart.py` passes with 0% error on 4x A100 (1 node).
All paths below are relative to `code/` in this submission.

What you need besides this repository:
- `flashmoe-env.sh`: environment script (in `code/`)
- cuBLASDx / MathDx 26.10 for CUDA 13 (`nvidia-mathdx-26.10.0-cuda13/`), set `MATHDX_ROOT`
- NVSHMEM 3.4.5 for CUDA 13 with CMake files (`libnvshmem-linux-x86_64-3.4.5_cuda13-archive/`), set `NVS`

Both archives are too large to ship here. On Perlmutter they are already unpacked in
`/global/cfs/cdirs/m4999/team12/`, and the env script uses those copies unless `NVS` / `MATHDX_ROOT` are set.

## 1. One-time: create your own conda env (login node)

```bash
module load conda
conda create -n flashmoe python=3.10 -y
conda activate flashmoe
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install "flashmoe-py[cu13]" mpi4py ninja
```

If your env has a different name, set `export FLASHMOE_ENV=<name>` before sourcing the env script (our runs used an env named `final`).

Check that torch is a CUDA 13 build and that no CUDA 12 packages slipped in:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda)"   # expect 2.x+cu130  13.0
pip list | grep -E 'cu12'                                                 # expect no output
```

## CUDA / torch version issues (why a separate env)

Everything in this stack has to be **CUDA 13**:

| Component | Version |
|---|---|
| CUDA toolkit (`module load cudatoolkit/13.2`, provides `nvcc`) | 13.2 |
| cuBLASDx / mathdx | 26.10, CUDA 13 build |
| `flashmoe-py[cu13]` (pulls `nvshmem4py-cu13`, `nvidia-nvshmem-cu13` 3.4.5) | CUDA 13 |
| NVSHMEM used by CMake (`libnvshmem-..._cuda13-archive`) | 3.4.5, CUDA 13 |
| torch | 2.x+cu130 (from the `cu130` index) |

What went wrong before:
- **We first installed FlashMoE into our vLLM env (`sysml`).** That env has torch 2.7.1+cu126 and
  `nvidia-*-cu12` libraries (cuBLAS, NVRTC, cudart, cupy-cuda12x), so CUDA 12 and CUDA 13 libraries
  ended up loaded in the same process. vLLM needs that CUDA 12 stack, so don't "upgrade" it.
  **Fix:** use a separate env (`flashmoe`) with the cu130 torch, as in step 1.
- **Plain `pip install torch` may install a CUDA 12 build.** Always pass
  `--index-url https://download.pytorch.org/whl/cu130`.
- **Installing over an existing env can leave `nvidia-*-cu12` packages behind.** If
  `pip list | grep cu12` shows anything in your FlashMoE env, remove it:
  ```bash
  pip uninstall -y torch torchvision torchaudio
  pip uninstall -y $(pip list --format=freeze | grep -E '^nvidia-.*-cu12' | cut -d= -f1)
  pip install torch --index-url https://download.pytorch.org/whl/cu130
  ```
- **The NERSC `nvshmem` module (3.2.5) is built for CUDA 12.** The pip NVSHMEM is CUDA 13 but has no
  CMake files. That's why the env script unloads the module and points at the shared
  `libnvshmem-..._cuda13-archive` (same 3.4.5 version as the pip runtime).

**Back up before changing an existing env:**
```bash
pip freeze > ~/<env>-backup.txt
conda env export > ~/<env>-backup.yml
# restore later with:  pip install -r ~/<env>-backup.txt
```

**Keep vLLM (CUDA 12) and FlashMoE (CUDA 13) in separate shells.** Once you've sourced
`flashmoe-env.sh`, open a new shell (or new `salloc`) for vLLM work.

## 2. Every time: get a GPU node and run

```bash
salloc --nodes 1 --qos interactive --time 01:00:00 --constraint gpu --gpus 4 --account m4999
module load conda
source flashmoe-env.sh
cd FlashMoE
torchrun --nproc_per_node=4 quickstart.py --torch-init
```

The first run compiles the kernel and takes a few minutes. The compiled kernel is cached in
`~/.cache/flashmoe_jit`, so later runs with the same shapes start right away.
A successful run ends with `Rank, error(%)` and `0.0000%` for every rank.

## 3. Run the experiments for any model

One script runs everything for one model, one experiment per call: `FlashMoE/scripts/run_model.sh`. It records traces, does timed runs, runs the non-fused baseline on the same configurations, and writes the summaries. Every output file carries the model's name, so runs for different models never overwrite each other.

**Steps for a model** (from a login node; each GPU step is its own allocation, one at a time):

```bash
cd FlashMoE
GPU='salloc -N 1 --gpus=4 -C gpu&hbm40g -A m4999 -q interactive -t 01:30:00 srun -N 1 -n 1 --gpus-per-node=4'
export FLASHMOE_ENV=<your conda env>

$GPU scripts/run_model.sh qwen3-30b check   # correctness first; stop if it fails
$GPU scripts/run_model.sh qwen3-30b E1      # base configuration
$GPU scripts/run_model.sh qwen3-30b E2      # S = 512, 1024, 2048, 4096
$GPU scripts/run_model.sh qwen3-30b E3      # routing uniform/mild/heavy x capacity default/nodrop
$GPU scripts/run_model.sh qwen3-30b E5      # k = half, model's own, double
scripts/run_model.sh qwen3-30b plots        # login node, no GPU: charts
```

The `srun` part matters: under `salloc`, a command without `srun` runs on the **login node**, which has one GPU. The script refuses to start if it sees fewer than 4 GPUs.

**Models.** The script accepts any name in `MODELS` at the top of `moe_harness.py`. To add a model, add one line with its shapes from the Hugging Face `config.json`:

```python
"my-model": dict(H=<hidden_size>, I=<moe_intermediate_size>, E=<num_experts>, k=<num_experts_per_tok>),
```

Current entries: `mixtral-8x7b`, `mixtral-8x22b`, `qwen3-30b`, `qwen3-235b`, `moonlight-16b`. FlashMoE has no shared experts, so Moonlight runs its routed experts only.

**Settings** (environment variables before `scripts/run_model.sh`):

| Setting | Default | What it does |
|---|---|---|
| `REPEATS=50` | 1 | Timed repeats per configuration, FlashMoE and baseline. Each repeat uses a new seed (new tokens and routing, same weights), inside one process |
| `TRACE_REPEATS=20` | 1 | Trace repeats per configuration, written to `traces/<...>_x20/repNN/` |
| `TIMING_ITERS=32` | 32 with repeats, else 128 | Forward passes per CUDA graph when timing; 4 graph replays are averaged |
| `BASELINE=0` | 1 | Skip the non-fused baseline |
| `TRACES=0` | 1 | Skip traces |
| `GPUS=4` | 4 | GPUs per node |

Example: `REPEATS=50 TRACE_REPEATS=50 scripts/run_model.sh mixtral-8x22b E1` (inside the `$GPU` launch above).

**Repeats** give a distribution instead of one number: mean, median, p5 and p95 of runtime, dropped tokens, imbalance and live memory. One run takes about a minute to start, then each FlashMoE repeat takes about one or two seconds at S=1024, so 50 repeats add only a few minutes. All repeats share one node and process, so they don't show differences between nodes; for that, run the same configuration as separate jobs. Single runs (`REPEATS=1`) write exactly the same files and columns as before.

**Outputs** (in `FlashMoE/`, `<m>` = model name):

| File | Contents |
|---|---|
| `results/check_<m>.csv`, `results/check_baseline_<m>.csv` | Correctness checks |
| `results/<EXP>_<m>.csv` | FlashMoE timed runs, one row per GPU |
| `results/<EXP>_<m>_rep.csv` | FlashMoE timed repeats, with `rep` and `seed` columns |
| `results/baseline_<m>.csv`, `results/baseline_<m>_rep.csv` | Baseline, same split |
| `traces/<m>_S<S>_<routing>_<capacity>_k<k>/` | One trace per configuration (`kmodel` = the model's own k) |
| `results/<m>_timelines.csv`, `_buffers.csv`, `_padding.csv` | Per-trace summaries |
| `results/<m>_repeats_summary.csv` | Distributions over repeats |
| `../experiments/<m>/charts/` | Charts from `plots` |

**The scripts behind it,** each usable on its own:

| Script | Does |
|---|---|
| `bench/moe_harness.py` | One FlashMoE configuration: timing, `--trace DIR`, `--check`, `--repeats N`, `--timing-iters N`, `--dry-run` (sizes, no GPU) |
| `bench/moe_baseline.py` | The non-fused baseline for one configuration: `--check`, `--repeats N` |
| `postprocess/moe_timeline.py`, `postprocess/moe_results.py`, `postprocess/moe_buffers.py` | Live memory over time and per-buffer summaries from traces |
| `postprocess/moe_repeats_summary.py <m>` | Distributions over repeats |
| `plots/moe_plot_model.py <m>` | Summary charts for any model (needs `module load python` for matplotlib) |
| `plots/moe_plot.py`, `plots/moe_plot_flow.py <trace folder>` | Per-trace charts: live memory, token flow, tile timeline, small buffers |

**Known limits:**
- `moe_buffers.py` stops for E > 8 (its router sizes aren't worked out) and for tile shapes it has no thread count for. The other steps still run; check its output for `FAILED`.
- New shapes compile first, about 2 to 4 minutes per kernel. Compiled kernels are cached in `~/.cache/flashmoe_jit`.
- Multi-node FlashMoE doesn't work yet; see [E4_MULTINODE_HANDOFF.md](../experiments/e4-node-placement/E4_MULTINODE_HANDOFF.md).

## 4. Adaptive tile sweep

`FLASHMOE_TILE_M` sets the tile height (rows per tile) of the MoE kernel, the router and the
reference kernel together: unset or `0` keeps FlashMoE's default (128 rows for S >= 128),
`16`/`32`/`64`/`128` force a height, and `auto` picks the smallest tile that holds one
expert slot (EC rows). `run_tile_sweep.sh` runs a model over a list of tiles and configurations:

```bash
cd FlashMoE
# 1. Build the kernels on the login node first (each takes 3-4 min; GPU time is too short for it)
scripts/prebuild_tile_sweep.sh qwen3-30b            # or pick: JOBS="64:1024:8 32:1024:4" (tile:S:k)
# 2. Time them (inside the $GPU launch above)
TILES="default 64 32" CONFIGS="base half 512 double" REPEATS=5 $GPU scripts/run_tile_sweep.sh qwen3-30b
# 3. Charts (login node)
python plots/moe_plot_tiles.py
```

Output: `results/tile_<m>.csv` (results for this study: [adaptive-tiles](../experiments/adaptive-tiles/README.md)) (one row per GPU, with a `tile` column) and `results/tile_check_<m>_bm*.csv`.
The sweep removes `.build.lock` files older than 30 minutes before it starts (see Gotchas).

## 5. Cross-model charts

```bash
cd FlashMoE
python plots/moe_plot_padding.py     # padded_tiles_A..D, from experiments/five-model-comparison/scenario_data.csv
python plots/moe_plot_tiles.py       # tiles_A_floor, tiles_B_ratio, why_C_limits
cd .. && python analysis/plot_scenarios.py --scenario-csv experiments/five-model-comparison/scenario_data.csv --out comparison-redrawn
```

The first two write to `experiments/five-model-comparison/results_all_models_files/charts/`; see [analysis/README.md](../analysis/README.md) for the scenario charts.

**Older launchers** (`run_experiments.sh`, `run_trace.sh`, `run_mixtral_sweep.sh`, `run_baseline.sh`, `run_mixtral_8x22b_sweep.sh`, `run_baseline_8x22b.sh`, `run_e4.sh`) are kept because the Mixtral-8x7B and early Mixtral-8x22B results came from them. Use `run_model.sh` for new work.

## Gotchas

- **Killed builds leave a `.build.lock`** in the kernel cache, and later runs of that shape wait on it
  until they time out. Delete the lock (and the half-built folder) by hand, or let `run_tile_sweep.sh` do it.
- **Use the scripts in place.** Each Python script puts `FlashMoE/` (the patched `flashmoe/`), `bench/`, `postprocess/` and `plots/` on its import path, and each launcher `cd`s to `FlashMoE/`. If you copy a script elsewhere, Python imports the unpatched pip `flashmoe` instead.
- **Don't use `srun --gpus-per-task=1 --gpu-bind=closest`.** Each rank then sees only one GPU, and
  NVSHMEM fails with `Peer GPU 0 is not accessible`. Use torchrun, or plain
  `srun -n 4 python3 quickstart.py` inside a 4-GPU allocation.
- **`Unable to dlopen libibverbs` and `nvlink info: ... partial LTO` messages are harmless.**
- **Don't source the team `.bashrc` or `module load nvshmem` in the same shell.** The env script
  needs CUDA 13 and NVSHMEM 3.4.5, while the module is NVSHMEM 3.2.5 for CUDA 12.
- **Keep the kernel cache out of your home directory.** Every new shape compiles into its own folder, and
  builds filled the 40 GiB home quota once ("Disk quota exceeded"). `run_model.sh` sets
  `FLASHMOE_CACHE_DIR=$PSCRATCH/flashmoe_kernels`; set it yourself for other scripts. Check space with `showquota`.
- **If a build fails,** delete the failed folder in the kernel cache (`$FLASHMOE_CACHE_DIR`, or
  `~/.cache/flashmoe_jit/` if unset) before retrying. A leftover `.build.lock` makes later runs wait up to 30 min.

## What we changed (`git diff` in `FlashMoE/`)

| Problem | Fix |
|---|---|
| CMake can't find the pip NVSHMEM (`find_package(NVSHMEM)`) | Env script points at the full NVSHMEM 3.4.5 CUDA 13 download |
| `/usr/bin/c++` is GCC 7.5, which has no C++20 | Env script sets `CC/CXX/CUDAHOSTCXX` to `gcc-14`/`g++-14` |
| `cuda.system.num_devices` doesn't exist in cuda-core 1.x | `cb.py`: use `get_num_devices()` |
| NVSHMEM's MPI startup doesn't work with Cray MPICH | `cb.py`: start NVSHMEM from a unique ID that rank 0 broadcasts over MPI |
| `identifier "Topology" is undefined` (Python 3.10 writes enum names, not numbers) | `jit.py`: enums print as integers |
| cuBLASDx errors (`SM100_MMA_... may not have a template argument list`) | `jit.py`: use the CUTLASS 4.8 bundled with mathdx 26.10 instead of FlashMoE's pinned 4.4.1 |
| `nvlink fatal: LTO objects found, use -dlto` | `flashmoe/CMakeLists.txt`: add `-dlto` to the device link step |
