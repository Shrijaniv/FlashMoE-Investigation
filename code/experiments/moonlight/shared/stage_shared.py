"""Build scratch-only variants of the team runners, preserving their routed paths."""
from pathlib import Path


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one patch site for {old!r}")
    return source.replace(old, new)


harness = Path("moe_harness.py").read_text()
harness = replace(harness, "iters: int = 128) -> float:", "iters: int = 128, shared_forward=None) -> float:")
harness = replace(harness, "    graph = torch.cuda.CUDAGraph()\n", """    if shared_forward:
        with torch.cuda.stream(capture):
            shared_forward()
        capture.synchronize()
    graph = torch.cuda.CUDAGraph()
""")
harness = replace(harness, "            flashmoe.forward(handle, fwd_args)\n", """            flashmoe.forward(handle, fwd_args)
            if shared_forward:
                shared_forward()
""")
harness = replace(harness, "    # one seed per repeat", """    from shared_experts import SharedExperts

    # one seed per repeat""")
harness = replace(harness, '    moe_out = torch.empty(sizes.S, sizes.H, device=torch_device, dtype=dtype)', '''    moe_out = torch.empty(sizes.S, sizes.H, device=torch_device, dtype=dtype)
    shared_mlp = SharedExperts(tokens, sizes.I)
    def shared_forward():
        return shared_mlp.forward(tokens, moe_out)
''')
harness = replace(harness, '            matches = torch.isclose', '''            relative_l2 = shared_mlp.check(tokens, moe_out, ref_out)
            print(f"SHARED CHECK rank={rank} relative_l2={relative_l2:.6f}", flush=True)
            matches = torch.isclose''')
harness = replace(harness, '        row_bytes = {', '''        shared_peak = shared_mlp.peak_bytes(tokens, moe_out)
        combined_ms = "" if args.no_timing or args.trace else round(
            time_forward(flashmoe, flash_handle, fwd_args, stream_ptr, torch_device,
                         args.timing_iters, shared_forward=shared_forward), 5)
        row_bytes = {''')
harness = replace(harness, '            time_ms=time_ms, error_pct=error_pct,', '''            time_ms=time_ms, combined_ms=combined_ms, shared_peak_bytes=shared_peak,
            shared_weight_bytes=shared_mlp.weight_bytes, error_pct=error_pct,''')
Path("moe_harness_shared.py").write_text(harness)

baseline = Path("moe_baseline.py").read_text()
baseline = replace(baseline, "    if gpu:\n        torch.cuda.synchronize()", """    from shared_experts import SharedExperts

    shared_mlp = SharedExperts(tokens, I)
    if gpu:
        torch.cuda.synchronize()""")
baseline = replace(baseline, "            if not fixed:", """            row["shared_peak_bytes"] = shared_mlp.peak_bytes(tokens, out)
            row["shared_weight_bytes"] = shared_mlp.weight_bytes

            def run_combined():
                return shared_mlp.forward(tokens, path.forward(plan, tokens, w, no_mark))

            row["combined_eager_ms"] = round(time_eager(run_combined), 5)
            row["combined_graph_ms"] = ""
            if not fixed:""")
baseline = replace(baseline, '                row["time_graph_ms"] = round(time_graph(run), 5)', '''                row["time_graph_ms"] = round(time_graph(run), 5)
                row["combined_graph_ms"] = round(time_graph(run_combined), 5)''')
Path("moe_baseline_shared.py").write_text(baseline)
