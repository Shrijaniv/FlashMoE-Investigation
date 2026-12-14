# Allocator study: how much memory could FlashMoE save?

**Replaying our traces against three alternative allocators shows FlashMoE could run the same forward passes in 43% to 86% less buffer memory.** A shared pool sized for the busiest GPU would need 67 instead of 120 MiB for Mixtral-8x7B at default capacity, and 68 to 113 instead of 480 MiB at no-drop capacity. With the same memory as today, pooling capacity per GPU would also cut dropped tokens by about a third under skew.

As of 2026-11-22, with Mixtral-8x22B E3 included. Offline analysis: no kernel was changed and no GPU was used. The numbers are lower bounds for a design (see Caveats).

## The allocators

Each one keeps the previous one's change:

| Allocator | What changes | What it needs from FlashMoE |
|---|---|---|
| **Today** | Fixed slots of EC rows for every (source GPU, expert) pair, plus two send regions | Nothing |
| **Without send regions** | Drop the send regions on a single node; only traffic between nodes uses them | Skip them when every peer is reachable over NVLink |
| **Right-sized slots** | Each slot holds only the rows that arrived, rounded up to whole 128-row tiles | Carve slots from a tile pool after routing; the router already knows the counts before data moves |
| **One shared pool** | Inbox, staging and combine share one pool, which only holds what is live at the same moment | A tile allocator inside the persistent kernel that frees a tile when its last reader finishes |

NVSHMEM's symmetric heap must be the same size on every GPU, so a pool has to fit the **busiest GPU in the worst run**. All headline numbers use that.

## Memory: Mixtral-8x7B

![Memory each allocator would need, Mixtral-8x7B](allocator_study_files/charts/allocator_memory_mixtral-8x7b.png)

MiB per GPU for the data buffers. "Pool" is sized for the busiest GPU.

| Configuration | Today | Without send regions | Right-sized (mean GPU) | Pool, busiest GPU | Saving |
|---|---|---|---|---|---|
| Uniform, default capacity | 120 | 88 | 88 | 67 | 45% |
| Mild skew, default | 120 | 88 | 88 | 67 | 44% |
| Heavy skew, default | 120 | 88 | 66 | 41 | 66% |
| Uniform, no-drop | 480 | 352 | 109 | 68 | 86% |
| Mild skew, no-drop | 480 | 352 | 110 | 86 | 82% |
| Heavy skew, no-drop | 480 | 352 | 110 | 113 | 77% |
| S = 512 / 2048 / 4096, uniform, default | 60 / 240 / 480 | | | 33 / 136 / 270 | 43% to 45% |
| k = 1 / 4, uniform, default | 60 / 240 | | | 32 / 136 | 43% to 46% |

- **Send regions are a fixed 27% everywhere** on one node, and the easiest saving: nothing writes them.
- **Right-sizing does nothing at default capacity with uniform routing,** because every slot receives more than 128 tokens and so fills both of its tiles. **At no-drop capacity it is the big step,** 352 to about 110 MiB: almost every slot sits far below EC = S.
- **Pooling saves another 25% to 40%,** because the inbox empties as staging fills and staging empties as combine fills. The stages are rarely full at the same time.
- **The saving is steady across S and k** (43% to 46% at default capacity): it's a property of how FlashMoE moves data, not of one setting.

## Memory: Mixtral-8x22B (so far)

![Memory each allocator would need, Mixtral-8x22B](allocator_study_files/charts/allocator_memory_mixtral-8x22b.png)

| Configuration | Runs | Today | Pool, busiest GPU in worst run | Saving |
|---|---|---|---|---|
| Uniform, default capacity | 50 | 160 | 85.5 | 47% |
| Mild skew, default | 1 | 160 | 80.1 | 50% |
| Heavy skew, default | 1 | 160 | 66.9 | 58% |
| Uniform, no-drop | 1 | 640 | 88.8 | 86% |
| Mild skew, no-drop | 1 | 640 | 112.4 | 82% |
| Heavy skew, no-drop | 1 | 640 | 223.5 | 65% |
| S = 512 / 2048 / 4096, uniform, default | 1 each | 80 / 320 / 640 | 37.9 / 162.8 / 329.7 | 48% to 53% |

The 50-run row shows how much headroom routing variation needs: the worst run's busiest GPU needed 85.5 MiB, against a median of 77.8 for the mean GPU. **Heavy skew is where the busiest GPU matters:** the mean GPU needed 84 MiB at no-drop, but the busiest one needed 224, because the hot experts' GPU holds most of the data. Balancing expert placement would shrink the pool as well as the runtime tail.

## Drops: same memory, different capacity rule

Today, each (source GPU, expert) slot holds EC rows, and a full slot drops tokens even if the next slot is empty. Two alternatives with **exactly the same memory**:

- **Pooled per expert:** one expert's slots are shared across source GPUs (gpus × EC rows per expert).
- **Pooled per GPU:** all slots on a GPU are shared (experts per GPU × gpus × EC rows).

![Dropped tokens by capacity rule, Mixtral-8x7B](allocator_study_files/charts/allocator_drops_mixtral-8x7b.png)

| Mixtral-8x7B, S=1024, default capacity | Today | Pooled per expert | Pooled per GPU |
|---|---|---|---|
| Uniform | 2.0% | 0.9% | 0.6% |
| Mild skew | 13.2% | 13.2% | 8.8% |
| Heavy skew | 45.6% | 45.6% | 30.5% |

Mixtral-8x22B, 51 to 153 runs per row (medians): uniform 2.15% → 1.12% → 0.73%; mild 13.4% → 13.3% → 8.7%; heavy 45.9% → 45.9% → 27.5%. The same pattern as 8x7B, now with enough runs that the differences are well outside the noise.

**Capacity needed for zero drops,** as a share of today's no-drop allocation (EC = S):

| Routing | Pooled per expert | Pooled per GPU |
|---|---|---|
| Uniform | 26% | 26% |
| Mild skew | 37% | 32% to 33% |
| Heavy skew | 74% (8x22B: 75%) | 43% to 53% (8x22B: 42% to 45%) |

- **With uniform routing, pooling halves the drops for free,** and zero drops would need only about 4% more memory than today's default capacity, instead of 4x.
- **Under our skew, pooling per expert doesn't help:** the skew is a bias on the router weights, so every source GPU over-sends to the same experts. A hot expert overflows all its slots at once.
- **Pooling per GPU does help under skew** (a third fewer drops), because a hot expert borrows rows from the cold expert sharing its GPU.
- **Real routing may favour pooling per expert more:** real text could load different experts on different source GPUs. That is untested here (idea #3 in the experiment list).

## Caveats

- **Lower bounds.** Right-sized and pooled are what each run *needed*. A real design must reserve room in advance, so it needs headroom; trace repeats measure how much (see the 50-run 8x22B row).
- **Pooling needs a tile allocator inside the persistent kernel.** Blocks would allocate and free 128-row tiles with atomics. If the pool fills, a block must wait or drop; waiting needs care so all blocks can't stall at once.
- **Token rows, not tiles, for the pool.** Pooled sizes count token rows; tile tails add about 2%.
- **One trace per configuration for 8x7B,** and peak live memory varies about ±4% between runs (from the 8x22B repeats).
- **Skew is artificial** (see above).

## How to reproduce

```bash
cd code/FlashMoE
module load python
python postprocess/moe_allocator_sim.py mixtral-8x22b                                   # this folder's traces and runs
python postprocess/moe_allocator_sim.py mixtral-8x7b --charts ../experiments/allocator-study/allocator_study_files/charts
```

`scripts/run_model.sh <model> plots` also runs it for any model. Outputs: `results/<model>_allocator_memory.csv` (one row per trace, mean and busiest GPU per allocator) and `results/<model>_allocator_drops.csv` (one row per timed run). The 8x7B inputs are hd432's original runs, merged into `FlashMoE/results/` in the measurement archive; the traces it replays are in the full reproduction archive.
