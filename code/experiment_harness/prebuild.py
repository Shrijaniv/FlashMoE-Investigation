"""Compile a known GPU architecture's kernel without initializing CUDA/NVSHMEM.

Run on a login node with the build environment loaded, before using GPU time.
No forward call or CUDA device query is performed by this script.
"""
import argparse
from pathlib import Path

from common import load_config
from native_adapter import HERE, install


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--flashmoe-root", type=Path, default=HERE / "vendor" / "FlashMoE")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--arch", type=int, default=800, help="FlashMoE architecture code; A100=800")
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    model, workload, execution = (config[k] for k in ("model", "workload", "execution"))
    args.log.parent.mkdir(parents=True, exist_ok=True)
    fm, fingerprint = install(args.flashmoe_root, args.cache, args.log,
                              profile=args.profile or execution.get("profile", False))
    from flashmoe.bindings import flashmoe_bindings
    from flashmoe import jit
    world = execution["nodes"] * execution["gpus_per_node"]
    s = workload["global_tokens"] // world
    arg = fm.InitArgs(data_type=fm.DataType.BF16 if model["dtype"] == "bfloat16" else fm.DataType.FP16,
                     tokens_per_rank=s, token_dim=model["hidden_size"], ffn_size=model["intermediate_size"],
                     num_experts=model["num_experts"], top_k=model["top_k"], gpu_arch=args.arch,
                     mlp_type=fm.MLPType.GATED, act_type=fm.ActivationType.SILU, stream_ptr=0,
                     device_id=0, expert_peer_capacity=s)
    arg.topo = fm.Topology.NVLINK_ONLY if execution["nodes"] == 1 else fm.Topology.MIXED
    prefix = "flashmoe_moe"
    name = (f"{prefix}_s{s}_h{arg.token_dim}_i{arg.ffn_size}_e{arg.num_experts}"
            f"_ec{arg.expert_peer_capacity}_k{arg.top_k}_topo{arg.topo}_mt{arg.mlp_type}"
            f"_dt{arg.data_type}_act{arg.act_type}_arch{arg.gpu_arch}")
    src = flashmoe_bindings.substitute(arch=arg.gpu_arch, s=s, h=arg.token_dim, i=arg.ffn_size,
        e=arg.num_experts, ec=s, tk=arg.top_k, mod_name=name, topo=arg.topo,
        mt=arg.mlp_type, dt=arg.data_type, act=arg.act_type)
    print(f"Prebuilding {name}; source={fingerprint[:16]}; log={args.log}", flush=True)
    module = jit._get_compiled(arg, src, prefix, name)
    print(f"Compiled: {module.__file__}", flush=True)


if __name__ == "__main__":
    main()
