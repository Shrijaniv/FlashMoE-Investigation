# How we ran the FlashMoE memory experiments

This explains the full process, from getting FlashMoE running on Perlmutter to the final report. Results are in [report_mixtral-7B.md](../experiments/mixtral-8x7b/report_mixtral-7B.md). Exact setup commands are in [FLASHMOE_SETUP.md](FLASHMOE_SETUP.md).

## The goal

We wanted to know how much GPU memory FlashMoE reserves for one MoE layer, how much of it holds useful data, and how that changes over a forward pass.

FlashMoE allocates its buffers once at startup and runs the whole layer inside one persistent CUDA kernel. Tools like `nvidia-smi` therefore show a flat line, so answering the question meant recording events from inside the kernel.

## The process at a glance

| Step | What we did | Date |
|---|---|---|
| 1 | Got FlashMoE running on Perlmutter | 2026-11-02 |
| 2 | Chose models and planned experiments E1 to E5 | 2026-11-02 to 11-04 |
| 3 | Wrote a harness that runs one layer and records memory and time | 2026-11-04 |
| 4 | Made FlashMoE build from our own source | 2026-11-05 |
| 5 | Added event recording inside the kernel | 2026-11-05 |
| 6 | Recorded a first trace and checked it | 2026-11-05 |
| 7 | Ran E1, E2, E3 and E5 on Mixtral-8x7B | 2026-11-05 |
| 8 | Built the buffer breakdown and charts offline | 2026-11-05 |
| 9 | Audited the results and reran the base trace | 2026-11-05 |
| 10 | Wrote the merged report | 2026-11-05 |
| 11 | Built and ran a non-fused baseline | 2026-11-05 |

## 1. Getting FlashMoE running

The whole stack has to be CUDA 13, so FlashMoE needs its own conda env, separate from our CUDA 12 vLLM env. `flashmoe-env.sh` loads CUDA 13.2, NVSHMEM 3.4.5, cuBLASDx from mathdx 26.10, and GCC 14.

We fixed these problems in our clone:

| File | Fix |
|---|---|
| `flashmoe/cb.py` | Device counting, and starting NVSHMEM under MPI |
| `flashmoe/jit.py` | Python 3.10 enum printing, and the CUTLASS version mathdx needs |
| `flashmoe/CMakeLists.txt` | Device link-time optimization |

`quickstart.py` then passed with 0% error on 4 A100s on 2026-11-02.

## 2. Planning the experiments

The default setup is Mixtral-8x7B shapes (H=4096, I=14336, E=8, k=2) with S=1024 tokens per GPU, 1 node with 4 A100s, uniform routing, and default capacity.

| Experiment | What varies                                           | Question                                                        |
| ---------- | ----------------------------------------------------- | --------------------------------------------------------------- |
| E1         | Nothing                                               | How does live memory compare with allocated memory, per buffer? |
| E2         | S = 512, 1024, 2048, 4096                             | How do memory and time scale with tokens?                       |
| E3         | Uniform, mild, heavy skew × default, no-drop capacity | What do skew and capacity cost?                                 |
|            |                                                       |                                                                 |
| E5         | k = 1, 2, 4                                           | How do memory and time scale with top-k?                        |

We started with 5 models and narrowed to Mixtral-8x7B because of the poster deadline.

**Input:** there are no text prompts. Each forward pass uses random vectors, 1,024 per GPU, sent straight into one MoE layer. Weights are random too. Buffer sizes depend on shapes, and live bytes depend on routing, so random data can answer the memory question.

**Skew:** `build_router` adds a bias to the router weights, tuned to reach a target ratio of busiest to average expert (1.5 for mild, 3.0 for heavy).

## 3. The harness

`FlashMoE/bench/moe_harness.py` runs one configuration per process:

1. Starts NVSHMEM with a big enough symmetric heap.
2. Allocates FlashMoE's buffers.
3. Creates random tokens and weights, keeping only each GPU's own experts.
4. Builds router weights for the requested routing.
5. Runs the router and one forward pass.
6. Collects `expert_counts` from every GPU, then calculates bytes per buffer and dropped tokens.
7. Times `flashmoe.forward` with a CUDA graph, 128 iterations × 4 launches. The router isn't included.
8. Appends one CSV row per GPU.

The first test (job 60826632) confirmed E=8, k=2 worked with 0% error. A separate job (60829622) measured how the kernel lays out router weights, which is `[E, H]`.

## 4. Building from our own source

FlashMoE's JIT was downloading `v0.1.2` and ignoring our edits, and its build cache ignored kernel source. We changed `jit.py` to build from our clone and added a hash of the headers to the cache key.

Our clone is 6 commits newer than `v0.1.2`, with real kernel changes, so timings from before this point can't be compared with later ones.

Kernels compile on login nodes in about 2 minutes per module, so build errors can be caught without using GPU time.

## 5. Recording inside the kernel

We used sm-profiler's buffer format and device calls, which timestamp events with the GPU's `globaltimer`.

- `infra/prof.cuh` holds the recording code. It compiles to nothing unless `FLASHMOE_PROFILE` is set.
- Hooks in `moe.cuh`, `processor.cuh` and `subscriber.cuh` mark dispatch, GEMM0, GEMM1, combine and arrivals. Each event also stores its expert, source GPU, tile and row count.
- `flashmoe/prof.py` allocates and reads the event buffers.
- We compared machine code (SASS) with and without the hooks, and the normal kernel is identical.

We made one change to sm-profiler's approach: arrival events use an atomic counter, because every subscriber thread can record them.

`moe_timeline.py` turns events into live bytes over time:

| Buffer | Becomes live when | Is freed when |
|---|---|---|
| Dispatch inbox | The arrival signal is seen | The last GEMM0 of that 128-row tile ends |
| Expert staging | Each GEMM0 tile ends | The last GEMM1 of that 128-row tile ends |
| Combine output | The arrival signal is seen | The combine task for that tile ends |

GPU clocks aren't synchronized, so each buffer is timed on the GPU that owns it, and we never compare timestamps across GPUs.

## 6. Checking the first trace

Job 60878381 was the first trace. We checked it before running anything else:

- Bytes recorded in the kernel matched the harness's separate calculation exactly.
- Event counts matched the expected 3,680 per GPU, with 0 lost.
- Every buffer returned to 0 at the end.

We kept this rule for every later trace: a row is usable only with 0 problems, 0 lost events and matching bytes.

## 7. Running the experiments

Each experiment ran as one interactive job on a 40 GB node. The interactive queue started within seconds, while the batch queue had waited over 30 minutes.

```bash
setsid nohup salloc --nodes 1 --qos interactive --time 01:00:00 --constraint "gpu&hbm40g" --gpus 4 --account m4999 \
  --job-name=flashmoe-E2 srun --nodes=1 --ntasks=1 --gpus=4 scripts/legacy/run_mixtral_sweep.sh E2 \
  > traces/interactive_E2.log 2>&1 < /dev/null &
```

`run_mixtral_sweep.sh` runs that experiment's traces first, then its timed runs. Traces and timed runs are separate because recording slows the kernel, so:

- **Times** come only from timed runs.
- **Live memory** comes only from traces.
- The two use different seeds, so their routing differs slightly.

The `gpu&hbm40g` constraint matters. An early E1 timed run (job 60879628) landed on an 80 GB A100, which has faster memory, and took 5.66 ms instead of about 6.0 ms. We reran it on a 40 GB node (job 60882880).

| Experiment | Job | Node |
|---|---|---|
| E1 timed | 60882880 | nid003344 |
| E2 | 60883064 | nid001112 |
| E3 | 60883980 | nid001157 |
| E5 | 60884800 | nid001285 |

E2, E3 and E5 ran from hd432's clone. Their CSVs are merged into `FlashMoE/results/` in the measurement archive (the first E1 run, from an 80 GB node, is `E1_mixtral-8x7b_80gb.csv`).

## 8. Building the breakdown and charts

These steps need no GPU:

| Script | Output |
|---|---|
| `moe_results.py` | Per-GPU summary of every trace, including the byte check |
| `moe_buffers.py` | Every allocation per GPU, task queue use, capacity padding |
| `moe_plot.py`, `moe_plot_e1.py`, `moe_plot_summary.py` | Memory charts |
| `moe_plot_flow.py` | Token flow, tile timeline, small-buffer charts |
| `report_mixtral-7B_files/moe_utilization.py` | Block use, idle time, padding waste, FLOP rate |
| `moe_plot_baseline.py` | FlashMoE vs. baseline chart |

`moe_buffers.py` sizes all 21 buffers, counting the heap's four regions separately, from the formulas in `bootstrap.cuh`. To check it, we compiled a small program against the kernel headers on a login node. It printed the real struct sizes, the thread count, and FlashMoE's own `getWorkspaceBytes`. The totals matched to the byte at EC=256, 300 and 1024.

Capacity padding comes from the row counts already in the traces, so it needed no new runs.

## 9. Auditing the results

We recomputed every table from the raw CSVs and traces. Most numbers matched. The audit found:

| Finding | What we did |
|---|---|
| The combined average was divided by too short a time window (39.6 instead of 39.2 MiB) | Fixed the scripts in `FlashMoE` and regenerated the charts |
| One conclusion compared a configuration with itself | Rewrote it |
| The base trace ran about 25% slower per task than every other trace | Reran it |
| Two results were marked "we don't know why" | Found that runtime follows the busiest GPU's tile count |

**The base rerun** (job 60887606, nid003756) used its own folder, `FlashMoE/traces/rerun_base/`, so the original stayed intact. It ran at the same speed as the other traces, so the slowdown didn't repeat, and we still don't know its cause. The rerun became the base trace, and the original stayed as a repeat. That repeat showed live memory varies between runs: peak live was 61.0 vs. 64.6 MiB.

**The runtime finding** came from fitting trace time against tile count across all 11 traces: 0.367 ms per tile, r² = 0.997. This is a correlation, not a controlled test.

## 10. Writing the report

[report_mixtral-7B.md](../experiments/mixtral-8x7b/report_mixtral-7B.md) merges `report_2.md`, `report.md` and the audit fixes. Its charts are in `experiments/mixtral-8x7b/report_mixtral-7B_files/`, and its CSVs are in `FlashMoE/results/` in the measurement archive. Use the `moe_plot_e1.py` and `moe_plot_summary.py` in `FlashMoE/`, which have the averaging fix.

## 11. The non-fused baseline

Everything above measures FlashMoE alone. To compare it with a normal MoE, `FlashMoE/bench/moe_baseline.py` runs the same single layer from separate steps: NCCL all-to-all, cuBLAS expert GEMMs, NCCL all-to-all back, then a weighted sum. Running the whole Mixtral model wouldn't be fair, because attention and other layers would be mixed into the timing.

To keep the comparison fair:

- **Same inputs:** the same shapes, GPUs, token generator and router weights code, with the same capacity limit per GPU and expert.
- **Same timed region:** the router isn't included, matching the harness. It's reported separately.
- **Same timing method where possible:** the capped version uses fixed slots and a CUDA graph. The dropless version needs a host sync, so it can't use a graph.
- **Strength check:** expert GEMMs are also timed alone, to confirm the baseline is competitive.

We tested the logic on a login node before using a GPU. Six CPU cases matched a dense reference, and three deliberately broken versions were all caught.

`run_baseline.sh` then ran the same configurations as FlashMoE. The first sweep (job 60888915) failed at startup in every configuration, because the script started NCCL alone and a CPU broadcast needs gloo too. The CPU test used gloo, so it couldn't catch this. After the fix, the second sweep (job 60889216, nid001489) ran all 11 timed configurations, and the real-shape check gave 0.36% error. Results are in `results/baseline_mixtral-8x7b.csv`, with the log in `traces/baseline.log`.

The baseline came out 1.5 to 1.8 times faster than FlashMoE, against what we expected. Before accepting that, we confirmed that both sides do the same FLOPs, that the stage times add up to the total, and that both ran on 40 GB nodes with the same timing method. A later job (60891017) checked dropless mode at real shapes on 4 GPUs for all three routing levels, with 0.24% to 0.31% error against a dense reference.

## Checking FlashMoE's output

The Mixtral-shape correctness check had been run on the old `v0.1.2` kernels only, so we repeated it on the current ones (job 60891198) with `moe_harness.py --check`. Output matched FlashMoE's reference with 0% error on all 4 GPUs, for uniform default and heavy no-drop. These runs keep every expert on every GPU, so their memory numbers aren't used.

## Why 4 GPUs

FlashMoE doesn't need 4 GPUs. Our quickstart runs all used 4 processes, so we checked: `quickstart.py` with one process on one GPU passed with 0% error (job 60889790, log `FlashMoE/traces/quickstart_1gpu.log`). We used 4 because expert parallelism and its communication are what we're studying, and a Perlmutter GPU node has 4 A100s on NVLink.

The number of processes must match the GPUs available. A 4-process launch needs 4 GPUs, each visible to every process.

We then ran Mixtral shapes on one GPU with all 8 experts on it, for FlashMoE and the baseline at S=1024 and S=4096 (job 60890322). We tested the baseline with one process on CPU first. Results are in `results/onegpu_*.csv` and `traces/onegpu_S{1024,4096}/`, separate from the 4-GPU data.

The whole Mixtral model can't run on FlashMoE on any GPU count, because FlashMoE only runs the MoE layer. Its experts also wouldn't fit on one 40 GB GPU.

## Practices worth keeping

- **Check one run before sweeping.** The first trace was fully verified before any sweep started.
- **Keep recording and timing separate.** Recording changes the speed.
- **Ask before using GPU time on m4999.** Login nodes can handle compiling and CPU tests.
- **Write reruns to a new folder.** Timed runs append to CSVs, so remove failed rows before rerunning.
- **Pin the node type.** Plain `gpu` can land on 80 GB A100s.
- **Prove a check can fail.** Break the code on purpose and confirm the check catches it.
- **Test the real launch path early.** A CPU test can't catch GPU-only setup errors.
- **Question surprising results, then report them.** The baseline beating FlashMoE was checked, not hidden.
- **Recompute from raw data before trusting a table.** This is how the averaging bug and the slow trace were found.

## Common problems

| Problem | Fix |
|---|---|
| `Peer GPU not accessible` | Don't use `srun --gpus-per-task=1 --gpu-bind=closest`. Use torchrun |
| A run waits up to 30 minutes at build | Delete the stale `.build.lock` in `~/.cache/flashmoe_jit` |
| `torchrun not found` | Set `FLASHMOE_ENV` to your conda env. It's `final` for sv554 and `flashmoe` by default |
| `Unable to dlopen libibverbs` messages | Harmless |
| A hang | Each configuration has a timeout, so it shows up as `FAILED` in the log |

## Where everything is

| What | Where |
|---|---|
| Final report | [report_mixtral-7B.md](../experiments/mixtral-8x7b/report_mixtral-7B.md) |
| Charts and summary data | `report_mixtral-7B_files/` |
| Plan and run instructions | [METHODS.md](METHODS.md) |
| Setup | [FLASHMOE_SETUP.md](FLASHMOE_SETUP.md), `flashmoe-env.sh` |
| Our FlashMoE clone, tools and base trace | `FlashMoE/` |
| E2, E3 and E5 results | `FlashMoE/results/` in the [measurement archive](../measurement-csvs.tar.gz); traces in the full reproduction archive |
| Profiler | `sm-profiler/` |
