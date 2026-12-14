"""Run a synthetic model-shaped FlashMoE layer under torchrun on GPU nodes."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import traceback
import uuid

from common import append_jsonl, config_hash, load_config, make_routes, write_json

HERE = Path(__file__).resolve().parent


def plan(config):
    execution = config["execution"]
    world = execution["nodes"] * execution["gpus_per_node"]
    tokens = config["workload"]["global_tokens"] // world
    model = config["model"]
    return {
        "config_hash": config_hash(config), "world_size": world,
        "tokens_per_rank": tokens, "expert_peer_capacity": tokens,
        "local_experts": model["num_experts"] // world,
        "local_expert_weight_bytes": 3 * model["hidden_size"] * model["intermediate_size"]
                                      * (model["num_experts"] // world) * 2,
        "benchmark_scope": "synthetic_gated_moe_layer_forward_with_fixed_controlled_routes",
        "live_memory": "gemm0_staging task-boundary trace" if execution.get("profile", False) else "unavailable without --profile",
        "workspace_capacity": "native per-allocation payload sizes; excludes allocator overhead",
    }


def command_output(command):
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.STDOUT, timeout=15).strip()
    except (OSError, subprocess.SubprocessError) as error:
        return f"unavailable: {error}"


def run(config, args):
    import torch
    import torch.distributed as dist
    import cuda.core as cuda
    from native_adapter import install

    execution, model, workload = (config[k] for k in ("execution", "model", "workload"))
    expected = execution["nodes"] * execution["gpus_per_node"]
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world != expected:
        raise RuntimeError(f"Expected {expected} ranks, got {world}; use launch.slurm/torchrun")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; execute this runner inside a GPU allocation")
    visible = torch.cuda.device_count()
    if visible != execution["gpus_per_node"]:
        raise RuntimeError(f"Expected {execution['gpus_per_node']} visible GPUs per node, found {visible}; check Slurm GPU binding")
    torch.cuda.set_device(local_rank)
    if "RANK" not in os.environ:
        raise RuntimeError("Launch with torchrun even for one GPU; this avoids the site's unsupported NVSHMEM MPI bootstrap")
    dist.init_process_group(backend="cpu:gloo,cuda:nccl")
    run_id = (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-"
              + config_hash(config) + "-" + uuid.uuid4().hex[:8]) if rank == 0 else None
    if world > 1:
        shared = [run_id]
        dist.broadcast_object_list(shared, src=0)
        run_id = shared[0]
    out = args.results.resolve() / run_id
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
        for directory in ("logs", "traces", "figures"):
            (out / directory).mkdir()
        write_json(out / "config.json", config)
        write_json(out / "manifest.json", {
            "schema_version": 1, "run_id": run_id, "status": "running", "data_kind": "gpu_measurement",
            "expected_ranks": world, "plan": plan(config), "created_utc": datetime.now(timezone.utc).isoformat(),
            "timing_method": "CUDA events around single forward calls, synchronized per iteration; no CUDA graph",
            "routing_method": "controlled synthetic assignments with equal top-k weights; router GEMM excluded",
            "limitations": ["Single layer, synthetic weights; not full-model inference",
                            "Lifetime coverage is gemm0_staging only when profiling is enabled; other buffer lifetimes are not measured"],
        })
        print(f"RUN_DIR={out}", flush=True)
    if world > 1:
        dist.barrier()

    def snapshot(stage):
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        append_jsonl(out / f"telemetry.rank{rank}.jsonl", {
            "stage": stage, "rank": rank, "torch_allocated_bytes": torch.cuda.memory_allocated(),
            "torch_reserved_bytes": torch.cuda.memory_reserved(), "device_free_bytes": free,
            "device_total_bytes": total,
            "note": "Aggregate snapshot; not live memory or precise attribution",
        })

    handle = stream = None
    succeeded = False
    try:
        flashmoe, fingerprint = install(args.flashmoe_root, args.cache, out / "logs" / f"build.rank{rank}.log",
                                       profile=execution.get("profile", False))
        packages = {}
        for package in ("torch", "cuda-core", "nvshmem4py-cu13", "nvshmem4py-cu12", "mpi4py"):
            try:
                packages[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        properties = torch.cuda.get_device_properties(local_rank)
        write_json(out / f"manifest.rank{rank}.json", {
            "rank": rank, "local_rank": local_rank, "world_size": world, "host": socket.gethostname(),
            "python": platform.python_version(), "packages": packages, "torch_cuda": torch.version.cuda,
            "gpu": properties.name, "total_memory": properties.total_memory,
            "compute_capability": [properties.major, properties.minor], "sm_count": properties.multi_processor_count,
            "gpu_inventory": command_output(["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.total", "--format=csv,noheader"]),
            "source_root": str(args.flashmoe_root.resolve()), "source_sha256": fingerprint,
            "source_commit": command_output(["git", "-C", str(args.flashmoe_root), "rev-parse", "HEAD"]),
            "source_changes": command_output(["git", "-C", str(args.flashmoe_root), "status", "--short"]),
            "slurm": {key: os.environ[key] for key in ("SLURM_JOB_ID", "SLURM_JOB_NODELIST", "SLURM_NNODES") if key in os.environ},
            "communication_environment": {key: value for key, value in os.environ.items()
                                           if key.startswith(("NVSHMEM_", "NCCL_", "FI_"))},
        })
        seed = execution["seed"]
        torch.manual_seed(seed + rank)
        tokens_per_rank = workload["global_tokens"] // world
        h, intermediate, experts, top_k = (model[k] for k in ("hidden_size", "intermediate_size", "num_experts", "top_k"))
        routes, counts = make_routes(tokens_per_rank, experts, top_k, workload["routing"], seed + rank,
                                     global_offset=rank * tokens_per_rank)
        device = cuda.Device(local_rank)
        device.set_current()
        stream = device.create_stream()
        ptr = int(stream.handle)
        dtype = getattr(torch, model["dtype"])
        snapshot("before_flashmoe_initialize")
        init = flashmoe.InitArgs(
            data_type=flashmoe.DataType.BF16 if dtype == torch.bfloat16 else flashmoe.DataType.FP16,
            mlp_type=flashmoe.MLPType.GATED, act_type=flashmoe.ActivationType.SILU,
            tokens_per_rank=tokens_per_rank, token_dim=h, ffn_size=intermediate,
            num_experts=experts, top_k=top_k, gpu_arch=int(device.arch) * 10,
            stream_ptr=ptr, device_id=local_rank, expert_peer_capacity=tokens_per_rank)
        handle = flashmoe.initialize(init)
        snapshot("after_flashmoe_initialize")
        allocations_path = out / f"allocations.rank{rank}.jsonl"
        for row in handle.mod.harness_allocations(handle.context):
            append_jsonl(allocations_path, {**dict(row), "rank": rank, "schema_version": 1})
        layout = dict(handle.mod.harness_layout(handle.context))
        write_json(out / f"layout.rank{rank}.json", layout)

        def tensor(name, shape, category, random_values=False):
            value = torch.empty(shape, dtype=dtype, device=f"cuda:{local_rank}")
            if random_values:
                if category == "weights":
                    # Preserve each global expert's weights across EP world sizes.
                    kind = {"up": 0, "up_v": 1, "down": 2}[name]
                    for local in range(shape[0]):
                        generator = torch.Generator(device=value.device)
                        generator.manual_seed(seed + 10000 + (rank * shape[0] + local) * 3 + kind)
                        value[local].normal_(mean=0.0, std=0.02, generator=generator)
                else:
                    value.normal_(mean=0.0, std=1.0)
            else:
                value.zero_()
            append_jsonl(allocations_path, {
                "schema_version": 1, "rank": rank, "allocation_id": name, "buffer_class": category,
                "bytes": value.numel() * value.element_size(), "scope": "model_weights" if category == "weights" else "layer_io",
                "allocator": "torch", "source": "tensor_numel_times_element_size",
            })
            return value

        tokens = tensor("input", (tokens_per_rank, h), "input", True)
        output = tensor("output", (tokens_per_rank, h), "combine_output")
        local_experts = experts // world
        up = tensor("up", (local_experts, intermediate, h), "weights", True)
        up_v = tensor("up_v", (local_experts, intermediate, h), "weights", True)
        down = tensor("down", (local_experts, h, intermediate), "weights", True)
        bias_up = tensor("bias_up", (local_experts, intermediate), "weights")
        bias_up_v = tensor("bias_up_v", (local_experts, intermediate), "weights")
        bias_down = tensor("bias_down", (local_experts, h), "weights")
        expert_counts = torch.zeros(experts, dtype=torch.int32, device=f"cuda:{local_rank}")
        append_jsonl(allocations_path, {"schema_version": 1, "rank": rank, "allocation_id": "expert_counts",
            "buffer_class": "routing_metadata", "bytes": experts * 4, "scope": "layer_io", "allocator": "torch",
            "source": "tensor_numel_times_element_size"})
        torch.cuda.synchronize()
        handle.mod.harness_set_routes(handle.context, routes, expert_counts.data_ptr(), ptr)
        realized = expert_counts.cpu().tolist()
        if realized != counts:
            raise RuntimeError("Uploaded expert counts differ from requested routing")
        write_json(out / f"routing.rank{rank}.json", {
            "rank": rank, "mode": workload["routing"], "seed": seed + rank,
            "counts": realized, "assignment_count": sum(realized), "expected_assignments": tokens_per_rank * top_k,
            "capacity_per_expert_per_source_rank": tokens_per_rank, "dropped_assignments": 0,
            "route_sha256": __import__("hashlib").sha256(json.dumps(routes).encode()).hexdigest(),
        })
        forward_args = flashmoe.ForwardArgs(
            mt=flashmoe.MLPType.GATED, tokens=tokens.data_ptr(), expert_counts=expert_counts.data_ptr(),
            local_expert_up=up.data_ptr(), local_expert_up_v=up_v.data_ptr(), local_expert_down=down.data_ptr(),
            local_bias_up=bias_up.data_ptr(), local_bias_up_v=bias_up_v.data_ptr(),
            local_bias_down=bias_down.data_ptr(), moe_out=output.data_ptr(), stream_ptr=ptr)

        def barrier():
            flashmoe.cb.sync_all(ptr)
            stream.sync()

        snapshot("ready")
        external = torch.cuda.ExternalStream(ptr, device=local_rank)
        for _ in range(execution["warmup"]):
            flashmoe.forward(handle, forward_args)
        barrier()
        if execution["mode"] == "check":
            flashmoe.forward(handle, forward_args)
            stream.sync()
            # Reference tensors are allocated only in check mode, outside benchmark runs.
            all_tokens = [torch.empty_like(tokens) for _ in range(world)]
            route_tensor = torch.tensor(routes, dtype=torch.int64, device=tokens.device)
            all_routes = [torch.empty_like(route_tensor) for _ in range(world)]
            if world > 1:
                dist.all_gather(all_tokens, tokens)
                dist.all_gather(all_routes, route_tensor)
            else:
                all_tokens[0], all_routes[0] = tokens, route_tensor
            x, ids = torch.cat(all_tokens), torch.cat(all_routes)
            reference = torch.zeros((x.shape[0], h), dtype=torch.float32, device=x.device)
            contribution_magnitudes = torch.zeros_like(reference)
            for local in range(local_experts):
                indices = (ids == rank * local_experts + local).any(dim=1).nonzero().flatten()
                if indices.numel():
                    rows = x[indices].float()
                    gate = torch.nn.functional.silu(rows @ up[local].float().T).to(dtype)
                    value = rows @ up_v[local].float().T
                    activated = (gate.float() * value).to(dtype)
                    contribution = (activated.float() @ down[local].float().T).to(dtype).float() / top_k
                    reference.index_add_(0, indices, contribution)
                    contribution_magnitudes.index_add_(0, indices, contribution.abs())
            if world > 1:
                dist.all_reduce(reference)
                dist.all_reduce(contribution_magnitudes)
            expected_output = reference[rank * tokens_per_rank:(rank + 1) * tokens_per_rank]
            absolute_contributions = contribution_magnitudes[rank * tokens_per_rank:(rank + 1) * tokens_per_rank]
            diff = (output.float() - expected_output).abs()
            reference_rms = expected_output.square().mean().sqrt()
            error_rms = diff.square().mean().sqrt()
            relative_rms_error = error_rms / reference_rms.clamp_min(1e-12)
            original_elementwise = torch.isclose(output.float(), expected_output, rtol=0.08, atol=0.008)
            # Top-k contributions are rounded independently before BF16 atomic sums.
            # With cancellation, final |sum| is not the scale of those rounding errors.
            # Use the triangle-inequality scale sum(|contribution|), plus a strict 1% RMS limit.
            cancellation_aware = diff <= (0.008 + 0.08 * absolute_contributions)
            good = (torch.isfinite(output).all() & cancellation_aware.all() & (relative_rms_error < 0.01))
            write_json(out / f"correctness.rank{rank}.json", {
                "passed": bool(good.item()), "max_abs_error": diff.max().item(),
                "mean_abs_error": diff.mean().item(), "reference_rms": reference_rms.item(),
                "relative_rms_error": relative_rms_error.item(),
                "relative_rms_limit": 0.01,
                "original_elementwise_mismatch_fraction": 1.0 - original_elementwise.float().mean().item(),
                "cancellation_aware_mismatch_fraction": 1.0 - cancellation_aware.float().mean().item(),
                "elementwise_error_scale": "sum of absolute expert contributions, before cancellation",
                "rtol": 0.08, "atol": 0.008,
                "reference": "PyTorch gated MLP with intermediate BF16/FP16 rounding; zero biases",
            })
            if not good.item():
                raise RuntimeError("Correctness comparison failed")
        else:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for repetition in range(execution["repetitions"]):
                for iteration in range(execution["iterations"]):
                    barrier()
                    with torch.cuda.stream(external):
                        start.record()
                        flashmoe.forward(handle, forward_args)
                        end.record()
                    end.synchronize()
                    append_jsonl(out / f"timings.rank{rank}.jsonl", {
                        "rank": rank, "repetition": repetition, "iteration": iteration,
                        "duration_ms": start.elapsed_time(end), "scope": "forward_including_output_reset",
                    })
            if not bool(torch.isfinite(output).all().item()):
                raise RuntimeError("Nonfinite benchmark output")
            write_json(out / f"correctness.rank{rank}.json", {
                "passed": None, "finite_output": True,
                "note": "No reference check in timing mode; run the same configuration in check mode separately",
            })
        barrier()
        if execution.get("profile", False):
            from trace_conversion import convert_staging_trace, save_trace
            profiler_sizes = dict(handle.mod.harness_trace_begin(handle.context, args.trace_capacity, ptr))
            trace_start, trace_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(external):
                trace_start.record()
                flashmoe.forward(handle, forward_args)
                trace_end.record()
            trace_end.synchronize()
            raw = dict(handle.mod.harness_trace_end(ptr, str(out / "traces" / f"sm.rank{rank}.json")))
            raw["records"] = [dict(record) for record in raw["records"]]
            write_json(out / "traces" / f"tasks.rank{rank}.json", raw)
            write_json(out / f"profiling.rank{rank}.json", {
                "traced_forward_ms": trace_start.elapsed_time(trace_end), "profiler_payload_bytes": profiler_sizes,
                "trace_capacity_per_block": args.trace_capacity,
                "sm_profiler_revision": "71fb1c1629ded75ada34422951f264aa2f3a0832",
                "note": "Regular timing samples use this compiled binary with recording disabled; compare to a separate uninstrumented run for total overhead",
            })
            allocations = __import__("common").read_jsonl(allocations_path)
            events, metadata = convert_staging_trace(raw, layout, allocations, intermediate, h, 2, rank,
                f"{socket.gethostname()}/cuda{local_rank}/globaltimer-ns", include_heap=(world == 1))
            save_trace(out, rank, events, metadata)
        barrier()
        snapshot("after_measurement")
        flashmoe.finalize(handle, ptr)
        handle = None
        stream.close()
        stream = None
        write_json(out / f"status.rank{rank}.json", {"status": "complete"})
        if world > 1:
            dist.barrier()
        if rank == 0:
            manifest = json.loads((out / "manifest.json").read_text())
            manifest["status"] = "complete"
            write_json(out / "manifest.json", manifest)
            print(f"Completed: {out}", flush=True)
        succeeded = True
    except Exception:
        details = traceback.format_exc()
        (out / "logs" / f"error.rank{rank}.txt").write_text(details)
        write_json(out / f"status.rank{rank}.json", {"status": "failed", "error": details})
        if rank == 0:
            manifest = json.loads((out / "manifest.json").read_text())
            manifest["status"] = "failed"
            write_json(out / "manifest.json", manifest)
        # Avoid collective cleanup on an error: torchrun terminates peers.
        raise
    finally:
        if succeeded and dist.is_initialized():
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--flashmoe-root", type=Path, default=HERE / "vendor" / "FlashMoE")
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("SCRATCH", str(HERE))) / ".cache/team12_harness")
    parser.add_argument("--dry-run", action="store_true", help="Validate/describe configuration without importing GPU packages")
    parser.add_argument("--profile", action="store_true", help="Compile kernel hooks and capture one SM/workspace lifetime trace")
    parser.add_argument("--trace-capacity", type=int, default=2048, help="Maximum recorded tasks per CUDA block")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.profile:
        config["execution"]["profile"] = True
    if args.trace_capacity < 1:
        parser.error("--trace-capacity must be positive")
    if args.dry_run:
        print(json.dumps(plan(config), indent=2))
        return
    run(config, args)


if __name__ == "__main__":
    main()
