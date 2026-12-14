# Methods

How the experiments were set up: models, experiment grid, the harness, how FlashMoE lays out
memory, how routing is controlled, and how live memory over time is recorded.
Setup and run commands are in [FLASHMOE_SETUP.md](FLASHMOE_SETUP.md); results are in [RESULTS_ALL_MODELS.md](../experiments/five-model-comparison/RESULTS_ALL_MODELS.md).

**Question.** When does fusing an MoE layer into a single megakernel help or hurt inference
speed and memory use, and what model and workload properties decide the outcome? We measure how much
GPU memory FlashMoE sets aside for one MoE layer, how much of it is used and when, and how its
runtime compares with a non-fused baseline on the same shapes.

## What changed from the original plan

| Topic | Original | Now |
|---|---|---|
| Models | Mixtral-8x22B only | 5 models, starting with Mixtral-8x7B |
| E4 | 1, 2, 4 GPUs | 1 and 2 nodes, 4 GPUs each (4 and 8 GPUs) |
| E4 token count | Undecided | Fixed total tokens, plus fixed tokens per GPU as a comparison |
| E3 capacity | Undecided | Run both default capacity and no-drop (EC=S) |
| E5 | k = 1, 2, 4 | Half, original and double each model's own k |
| Weights | Random | Still random. Real routing is an optional last case in E3 |
| Heap | Two regions | Four regions: dispatch and combine, each with send and receive |
| Router weights | Described by "row" | Stored [E, H], so the routing bias is a column |

## Models

Shapes come from each model's `config.json`. Experiments run one MoE layer at a time, because FlashMoE runs a single layer rather than a whole model.

| Order | Model | H | I (per expert) | E | k | Expert weights per layer |
|---|---|---|---|---|---|---|
| 1 | Mixtral-8x7B | 4096 | 14336 | 8 | 2 | 2.8 GB |
| 2 | Mixtral-8x22B | 6144 | 16384 | 8 | 2 | 4.8 GB |
| 3 | Qwen3-30B-A3B | 2048 | 768 | 128 | 8 | 1.2 GB |
| 4 | Qwen3-235B-A22B | 4096 | 1536 | 128 | 8 | 4.8 GB |
| 5 | Moonlight-16B-A3B | 2048 | 1408 | 64 routed | 6 routed | 1.1 GB |

The order goes from least to most new risk:
- **Mixtrals first:** E=8 uses the router's single-block path, which is the one already tested.
- **Qwen3 next:** E=128 uses the multi-block router path, which has never run here.
- **Moonlight last:** it doesn't match the real model. FlashMoE does not run shared experts, so its 2 shared experts are left out. Its config also uses sigmoid scoring, while FlashMoE's router appears to be softmax-based, and its first layer is dense. Any Moonlight results need to state this.

## Experiments

Defaults: S=1024 tokens per GPU, the model's own k, 1 node (4 GPUs), uniform routing, default capacity.

| Exp | Varies | Measures | Harness gives | Still needs |
|---|---|---|---|---|
| E1 Live vs. allocated | Nothing (defaults) | Allocated and filled memory per buffer class | Heap, staging and filled bytes | Nothing (`moe_buffers.py` splits the small buffers) |
| E2 Within-step timelines | S ∈ {512, 1024, 2048, 4096} | Peak live, allocated − live gap, utilization over time, how long data stays live | Peak numbers only | sm-profiler timelines |
| E3 Routing | Uniform, mild, heavy skew × default, no-drop capacity | Imbalance, filled memory, dropped tokens, runtime | All peak numbers | Data lifetime needs sm-profiler |
| E4 Multi-node | 1 and 2 nodes | Per-GPU memory, use of send buffers | Scripted | Blocked: NVSHMEM crashes at startup on 2 nodes ([E4_MULTINODE_HANDOFF.md](../experiments/e4-node-placement/E4_MULTINODE_HANDOFF.md)) |
| E5 Top-k | k = half, original, double | Filled memory and the gap to allocated | All peak numbers | Nothing |

E4 token settings:
- **Fixed total tokens:** 4096 in total, so S=1024 on 1 node and S=512 on 2 nodes.
- **Fixed tokens per GPU:** S=1024 on both.

## How to run

The usual entry point is `FlashMoE/scripts/run_model.sh MODEL check|E1|E2|E3|E5|plots` (see [FLASHMOE_SETUP.md](FLASHMOE_SETUP.md), section 3).
To run one configuration by hand, inside a 4-GPU allocation:

```bash
source flashmoe-env.sh && cd FlashMoE
torchrun --nproc_per_node=4 bench/moe_harness.py --model mixtral-8x7b --routing heavy --capacity nodrop

# Correctness check; don't use memory numbers from this run
torchrun --nproc_per_node=4 bench/moe_harness.py --model mixtral-8x7b --check --no-timing

# Baseline for the same configuration
torchrun --nproc_per_node=4 bench/moe_baseline.py --model mixtral-8x7b --routing heavy --capacity nodrop

# Sizes only, no GPU needed
python bench/moe_harness.py --model qwen3-235b --capacity nodrop --dry-run
```

Model names: `mixtral-8x7b`, `mixtral-8x22b`, `qwen3-30b`, `qwen3-235b`, `moonlight-16b`.

Notes:
- New shapes compile first (3-4 min per kernel); builds are cached in `$FLASHMOE_CACHE_DIR`.
- A crashed build leaves a stale `.build.lock`, and later runs of that shape wait up to 30 minutes for it.
- Don't launch with `srun --gpus-per-task=1 --gpu-bind=closest`: NVSHMEM fails with "Peer GPU not accessible".

## What the harness does

Each run covers one configuration:
1. Starts NVSHMEM with a symmetric heap big enough for the configuration.
2. Allocates FlashMoE's buffers and records GPU memory before and after.
3. Creates random tokens and expert weights. It keeps only local experts, unless `--check` is on.
4. Sets router weights to produce the requested routing.
5. Runs the router and one forward pass.
6. Collects `expert_counts` from every GPU, then calculates filled bytes per buffer and dropped tokens.
7. Times the forward pass with a CUDA graph (128 iterations × 4 launches).
8. Appends one CSV row per GPU.

Why random weights are fine: memory depends on shapes and on how many tokens reach each expert. It doesn't depend on weight values.

Main CSV columns:

| Column | Meaning |
|---|---|
| `imbalance` | Max ÷ mean tokens per expert, as actually achieved |
| `tokens_dropped`, `dropped_pct` | Tokens over capacity |
| `alloc_heap_bytes`, `alloc_staging_bytes` | Allocated sizes, from formulas matching `bootstrap.cuh` |
| `filled_*_bytes` | Bytes written to each buffer class |
| `allocated_total_bytes`, `filled_total_bytes` | Totals for working out utilization |
| `time_ms` | Time per forward pass |
| `error_pct` | Only with `--check` |
| `expert_totals` | Tokens per expert across all GPUs |

## Known limitations

| Item | What to know |
|---|---|
| `filled_*` | Total bytes written during the run, so an upper bound on what's live at any one moment. It isn't live memory over time |
| `filled_*_send` | Calculated from reading the code, not measured. The 0 on one node is a prediction; the timelines do not track send regions yet |
| `alloc_other_bytes` | Don't report. `init_delta_bytes` came back as exactly 64 and 256 MiB, which suggests CUDA pool rounding |
| `nvshmem_reserved_bytes` | Don't report yet. It shows 3.6 GB when 1 GiB was requested, and the extra is unexplained |
| Large no-drop runs | Qwen3-235B at S=4096 needs a 16 GiB heap, and shared memory limits may reject some configurations |
| Heavy skew limit | The ceiling is E/k, so a target of 3 is impossible at E=8, k=4 (ceiling 2). E5 uses uniform routing, so it isn't affected |
| Compute nodes | The test ran on 40 GB A100s |

## How FlashMoE uses memory

All buffers are allocated once in `initialize` (`csrc/include/flashmoe/bootstrap.cuh`), and the forward pass allocates nothing. So `nvidia-smi` and `torch.cuda.mem_get_info` stay flat during a run. "Live" means the parts of those fixed buffers holding data that's still needed.

Sizes depend on the expert capacity `EC`, the most tokens one GPU may send to one expert. The default is `ceil(S/E)·k`, rounded up to the tile height `bM` to give `roundEC`.

| Buffer class | Allocation | Size per GPU |
|---|---|---|
| Heap: dispatch and combine | NVSHMEM symmetric heap `sHeap` | 2 B × 4 × E × roundEC × H |
| Expert workspace | `GEMM0Staging` | 2 B × E × roundEC × I |
| Bookkeeping | `signals`, `pel/pli/eli/lxi`, `tps` | KB to a few MB |
| Scheduler metadata | `tQ/pTq`, `tqs`, `gtqHeads`, `tileSync`, `statusQ`, bitmaps, `stateNumbers`, `dispatchSync` | KB to a few MB |
| Capacity padding | Rows allocated but not filled | Derived |

The heap has four equal regions:

| Region | Used for |
|---|---|
| Stage 0, send | Staging dispatch data for a GPU on another node |
| Stage 0, receive | Dispatch inbox |
| Stage 1, send | Staging combine results for a GPU on another node |
| Stage 1, receive | Combine output |

Send regions are only used between nodes, so according to the code half the heap stays unused on one node. 2-node runs should start using it.

What follows from this:
- Allocated memory doesn't depend on routing or GPU count, only on S, k, E and capacity.
- Live memory is what changes with routing.
- Example: Mixtral-8x22B at S=1024 and k=2 has EC=256, with about 101 MB of heap and 67 MB of staging per GPU, plus its share of the expert weights.
- The heap must fit in `NVSHMEM_SYMMETRIC_SIZE` (default 1 GiB). The harness sets this automatically.

## Routing control

The router is a matrix multiply, softmax and top-k, with no bias term. Router weights are stored as [E, H], even though `quickstart.py` declares them as `(H, E)`. That difference doesn't matter for random values, but it does for controlled or real weights.

Measured on the kernel (job 60829622, 4 GPUs): with router logits at std 1.3, expert counts match reading the buffer as [E, H] exactly on every GPU, and differ by 570 to 718 of 2048 assignments when read as [H, E]. So real `gate.weight` must be passed without a transpose.

The kernel picks top-k on softmax probabilities, not logits. With very large logits (std about 67 in the test) losing experts underflow to exactly 0 and ties go to the lowest expert index, which piles extra tokens onto expert 0. Keep router logits at a normal scale. The harness uses std about 1.

The harness fixes token feature 0 to 1, so column 0 of the router weights acts as a per-expert bias. The other columns give each token random logits. It then searches for the bias strength that reaches the target, and shuffles the experts so the busiest ones don't all land on one GPU.

| Setting | Target max/mean |
|---|---|
| Uniform | No bias |
| Mild | 1.5 |
| Heavy | 3 |

Always report the imbalance achieved, not the target. CPU tests reached 2.9 to 3.1 for heavy on all 5 models.

## Live memory over time

The harness shows totals per run. To see data moving, the kernel records events with sm-profiler (https://github.com/leepoly/sm-profiler, vendored at `experiment_harness/vendor/sm-profiler/`).

```bash
# From FlashMoE/: record one forward pass per GPU and rebuild live(t) for each
torchrun --nproc_per_node=4 bench/moe_harness.py --model mixtral-8x7b --trace traces/mixtral-8x7b_S1024_uniform_default_kmodel
python postprocess/moe_timeline.py traces/mixtral-8x7b_S1024_uniform_default_kmodel   # (run_model.sh does both for every configuration)

# Chart, on a login node. matplotlib isn't in the final env
module load python
python plots/moe_plot.py traces/mixtral-8x7b_S1024_uniform_default_kmodel   # writes live_memory.png there
```

`moe_timeline.py` writes a CSV next to the trace and prints peak and time-averaged use per buffer. It lists a `PROBLEM` line, and exits non-zero, if events are missing or a buffer doesn't end at 0, so don't use a trace that reports problems. If it reports lost events, raise `--trace-events`.

| Part | File |
|---|---|
| Kernel recording, off unless `FLASHMOE_PROFILE` is defined | `csrc/include/flashmoe/infra/prof.cuh` |
| Hooks | `moe.cuh`, `processor.cuh`, `subscriber.cuh` |
| Buffers and reading them back | `flashmoe/prof.py` |
| Rebuilding live(t) | `moe_timeline.py` |
| Chart, one panel per GPU | `moe_plot.py` |
| Trace every configuration of an experiment | `run_model.sh` |

How a buffer's live bytes change:

| Buffer | Becomes live | Freed |
|---|---|---|
| Dispatch inbox | Dispatch signal seen by the subscriber | Last GEMM0 of that row tile ends |
| Staging | Each GEMM0 tile ends | Last GEMM1 of that row tile ends |
| Combine output | Arrival signal seen by the subscriber | Combine task for that tile ends |

Design notes:
- **Which GPU records what:** on NVLink, dispatch and GEMM1 write straight into another GPU's heap, so combine output lives on the token's source GPU, not on the GPU that ran the expert. Each buffer's changes are recorded on the GPU that owns it, so clocks are never compared across GPUs.
- **Tags:** sm-profiler events carry no data, so a parallel array holds the expert, peer and tile for each event.
- **Arrivals use an atomic slot:** sm-profiler's counter assumes one writer per warp, but the combine subscriber polls per thread. Arrivals use its buffer layout with an `atomicAdd` in place of its `sm_profiler_event_instant`.

Checked without a GPU (Mixtral-8x7B): the recording kernel compiles and loads. The normal kernel's SASS is identical to the build before the hooks, so runtime numbers aren't affected. The timeline math matches a hand-worked synthetic trace.

What to keep in mind:
- Recording changes the kernel (stack spills rise from 36 to 48 bytes stored, plus extra syncs at the end of dispatch and combine). Timelines show order and relative durations. Runtime numbers always come from runs without `--trace`.
- Data lands just before its signal, so inbox and combine start times are slightly late.
- 2-node paths have hooks but the timeline logic is only reasoned through for NVLink. Check it on the first E4 trace.

Time-averaged utilization = ∫live(t)dt ÷ (allocated × step time).

## Not done: real routing

This only answers "what does Mixtral's actual traffic look like?", and it can show which synthetic skew is realistic. Do it at the end of E3, for a few layers (early, middle, late). Everything below is a plan and hasn't been run.

1. Download the weights (93 GB for Mixtral-8x7B).
2. Run the model in Hugging Face `transformers` with a forward pre-hook on `model.model.layers[L].block_sparse_moe`, and save its inputs. Each GPU needs S tokens.
3. Use those inputs as tokens, with `gate.weight` as the router weights. Expert weight values don't affect memory, so random ones can stay. Load the real ones only to compare outputs.
4. Use EC=S, because real routing is skewed and would otherwise drop tokens.

To compare outputs with Hugging Face, the tensors map directly with no transposing:

| Mixtral tensor | Shape | FlashMoE input |
|---|---|---|
| `gate.weight` | [E, H] | `router_weights` |
| `experts.e.w1.weight` | [I, H] | `expert_up` (gets SiLU) |
| `experts.e.w3.weight` | [I, H] | `expert_up_v` |
| `experts.e.w2.weight` | [H, I] | `expert_down` |
| None | | All biases are zeros |

FlashMoE's routing math matches Mixtral: softmax, top-k, then renormalizing the top-k.

