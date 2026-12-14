# FlashMoE across five model shapes

We benchmarked one synthetic MoE layer per model on a Perlmutter node with four 40 GB A100s. The comparison covers Mixtral-8×7B, Mixtral-8×22B, Moonlight-16B-A3B, Qwen3-30B-A3B, and Qwen3-235B-A22B. Each model has 11 single-node settings across E1, E2, E3, and E5. The base setting uses 1,024 tokens per GPU, uniform routing, default capacity, and each model’s native routed top-k.

**Two findings held across the comparison.** FlashMoE reserved substantially more workspace than it used at any instant, and keeping all assignments under heavy skew required much more memory. The speed ranking varied even between models with the same expert count and top-k.

## FlashMoE speed depends on the model shape and workload

![FlashMoE speedup by model and scenario](insights/speedup_by_scenario.png)

Each cell divides non-fused baseline time by FlashMoE time. Values above 1× favor FlashMoE. Moonlight and Qwen3-30B each favored FlashMoE in **9 of 11** settings. The baseline won every setting for both Mixtral models. It also won 10 of 11 Qwen3-235B settings, with a near tie at routed top-16 (**7.334 ms** FlashMoE versus **7.360 ms** baseline).

The two Qwen models offer a useful comparison. Both have **128 routed experts** and native **top-8**. At the base setting, Qwen3-30B favored FlashMoE (**1.938 vs. 2.174 ms**), while Qwen3-235B favored the baseline (**6.968 vs. 4.808 ms**). Qwen3-235B has wider input and expert intermediate dimensions. Expert dimensions therefore belong in the explanation alongside expert count, top-k and the number of rows processed per expert. The comparison changes model shape as a whole, so it does not isolate the impact of either width. The Mixtral midpoint measured efficient cuBLAS expert GEMMs and a small communication share in its baseline, which helps explain why fusing and overlapping communication did not close its runtime gap.

## E1 · Reserved workspace versus live data

![Peak live data as a share of reserved workspace](insights/peak_workspace_utilization.png)

At the base setting, the two Mixtral shapes used roughly **half** of reserved data-buffer space at peak. Moonlight used about **18%** and both Qwen models about **11%**. Qwen3-235B reserved **560 MiB per GPU**, with **64.07 MiB live at peak**.

Three effects explain the gap. Source-to-expert slots reserve whole row tiles even when a slot admits fewer rows. Both inter-node send regions stay idle during the single-node tests. The dispatch inbox, expert staging and combine output peak at different points in the forward pass, so their individual peaks cannot be added to find the simultaneous peak.

## E2 and E5 · Scaling tokens per GPU and routed top-k

![Runtime at matched attempted assignments per GPU](insights/matched_assignment_scaling.png)

E2 varies tokens per GPU and E5 varies how many experts each token is routed to. Under uniform routing, matching `tokens per GPU × routed top-k` often gives similar timing within a model. For example, Moonlight’s **512 tokens at top-6** and **1,024 tokens at top-3** both attempt 3,072 assignments per GPU, reserve **150 MiB**, and run in about **1.34 ms**. The larger matched Moonlight pair, **2,048 tokens at top-6** and **1,024 tokens at top-12**, both reserve **300 MiB** and run in about **2.8 ms**.

The Qwen runs show why allocation can stay flat as runtime changes. In Qwen3-235B, top-4, top-8 and top-16 each fit within the same **128-row allocation per slot** at 1,024 tokens per GPU. All three reserve **560 MiB per GPU**, while FlashMoE runtime rises from **6.662 to 7.334 ms** across the top-k sweep.

## E3 · Routing skew and the cost of no-drop capacity

![Drops eliminated and runtime multiplier for FlashMoE and the non-fused baseline, alongside FlashMoE’s buffer reservation multiplier](insights/heavy_skew_no_drop_tradeoff.png)

Blue shows FlashMoE and orange shows the non-fused baseline. The outer panels show each implementation’s change from default to no-drop capacity. The center panel covers FlashMoE’s reserved data buffers. For the baseline, the runtime ratio compares its eager no-drop run with its CUDA-graph default run, so it reflects a change in timing mode as well as work.

With heavy skew and default capacity, **about 35–46%** of assignments were dropped across the five models. No-drop capacity brought drops to zero, increasing reserved workspace **4× for both Mixtral models and 8× for Moonlight and both Qwen models**. The FlashMoE runtime cost ranged from **1.30× to 2.06×**.

For Qwen3-235B, heavy-skew no-drop increased the data-buffer reservation from **560 to 4,480 MiB per GPU** and runtime from **6.808 to 8.861 ms**. The default-capacity run was faster while dropping **35.1%** of assignments. The faster time therefore reflects a different amount of useful work.

## E4 · Node placement

![Measured one-node and two-node Mixtral-8×7B timings](experiments/E4_node_placement.png)

The limited two-GPU Mixtral comparison kept two A100s and compared one NVLink node with two Slingshot nodes. The non-fused baseline was **10–12% slower** across nodes at the two tested token counts. The two-node FlashMoE run at 1,024 tokens per GPU stopped during NVSHMEM startup, and the 4,096-token FlashMoE case did not run. The chart leaves those points empty.

## How to interpret the measurements

- The single-node charts cover the routed branch using synthetic weights and controlled routing. Moonlight’s shared experts were measured in a separate sweep. Timings exclude routing and trace recording.
- Default-capacity comparisons use CUDA-graph timing on both implementations. The no-drop baseline uses eager timing because variable-size dispatch needs host synchronization.
- The Qwen3-235B trace at **4,096 tokens per GPU** lost events. The figures and CSV retain the measured runtime, dropped assignments and allocated workspace. Live memory is marked unavailable for that point.
- Repeat counts vary across models. The [scenario CSV](scenario_data.csv) records counts where available. The images use repeat medians where the team has repeat summaries and rank-averaged point estimates from the legacy Mixtral-8×7B data.

[Experiment figures](experiments/) · [Scenario figures](scenarios/) · [Regeneration instructions](../../analysis/README.md)
