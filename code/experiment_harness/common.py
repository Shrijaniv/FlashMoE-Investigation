"""Portable configuration, routing, and append-only run records (stdlib only)."""
import hashlib
import json
import math
from pathlib import Path
import random

SCHEMA_VERSION = 1


def load_config(path):
    config = json.loads(Path(path).read_text())
    validate_config(config)
    return config


def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def validate_config(config):
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported configuration schema_version")
    model, workload, execution = (config[k] for k in ("model", "workload", "execution"))
    for key in ("hidden_size", "intermediate_size", "num_experts", "top_k"):
        positive_int(model[key], f"model.{key}")
    for key in ("nodes", "gpus_per_node", "iterations", "repetitions"):
        positive_int(execution[key], f"execution.{key}")
    if type(execution["warmup"]) is not int or execution["warmup"] < 0:
        raise ValueError("warmup must be a nonnegative integer")
    if type(execution["seed"]) is not int:
        raise ValueError("seed must be an integer")
    if execution["gpus_per_node"] > 4:
        raise ValueError("Perlmutter has at most four GPUs per node")
    world = execution["nodes"] * execution["gpus_per_node"]
    if model["num_experts"] % world:
        raise ValueError("num_experts must be divisible by the expert-parallel world size")
    if model["top_k"] > model["num_experts"]:
        raise ValueError("top_k cannot exceed num_experts")
    if model.get("shared_experts", 0) != 0:
        raise ValueError("Shared experts need a model adapter; this adapter supports routed experts only")
    if model["dtype"] not in ("bfloat16", "float16") or model["activation"] != "silu":
        raise ValueError("The initial adapter supports BF16/FP16 gated SiLU layers")
    positive_int(workload["global_tokens"], "workload.global_tokens")
    if workload["global_tokens"] % world:
        raise ValueError("global_tokens must be divisible by world size")
    if workload["routing"] not in ("uniform", "mild_skew", "heavy_skew"):
        raise ValueError("Unknown controlled routing mode")
    if workload["capacity_policy"] != "no_drop":
        raise ValueError("Only no_drop capacity is supported: EC = tokens_per_rank")
    if workload["phase"] not in ("layer", "prefill_like", "decode_like"):
        raise ValueError("phase must be layer, prefill_like, or decode_like")
    if execution["mode"] not in ("benchmark", "check"):
        raise ValueError("mode must be benchmark or check")
    if type(execution.get("profile", False)) is not bool:
        raise ValueError("execution.profile must be a boolean")
    return config


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def append_jsonl(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


def write_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def read_jsonl(path):
    rows = []
    with Path(path).open() as stream:
        for line_number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_number}: {error}") from error
    return rows


def make_routes(tokens, experts, top_k, mode, seed, global_offset=0):
    """Distinct experts per token; uniform mode balances counts exactly when possible.

    These are controlled synthetic assignments, not a pretrained router's output.
    Probabilities are normalized equal weights for all selected experts.
    """
    if mode not in ("uniform", "mild_skew", "heavy_skew"):
        raise ValueError(f"Unknown routing mode: {mode}")
    rng = random.Random(seed)
    routes = []
    for token in range(tokens):
        base = ((global_offset + token) * top_k) % experts
        ids = [(base + j) % experts for j in range(top_k)]
        if mode != "uniform":
            hot_probability = {"mild_skew": 0.35, "heavy_skew": 0.9}[mode]
            if rng.random() < hot_probability:
                ids = list(range(top_k))
            else:
                ids = rng.sample(range(experts), top_k)
        routes.append(ids)
    counts = [0] * experts
    for ids in routes:
        for expert in ids:
            counts[expert] += 1
    assert sum(counts) == tokens * top_k
    return routes, counts


def percentile(values, fraction):
    if not values:
        return None
    values = sorted(values)
    location = (len(values) - 1) * fraction
    lo, hi = math.floor(location), math.ceil(location)
    return values[lo] + (values[hi] - values[lo]) * (location - lo)
