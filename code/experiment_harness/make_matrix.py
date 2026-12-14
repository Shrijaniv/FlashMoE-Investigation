"""Generate one-factor-at-a-time E1-E5 configs without submitting jobs."""
import argparse
import copy
from pathlib import Path

from common import load_config, validate_config, write_json


def generate(base):
    cases = []

    def add(label, **changes):
        case = copy.deepcopy(base)
        case["experiment"] = label
        for section, fields in changes.items():
            case[section].update(fields)
        validate_config(case)
        cases.append(case)

    add("E1-baseline")
    for tokens in (512, 1024, 2048, 4096):
        for gpus in (1, 2, 4):
            add(f"E2-E4-t{tokens}-g{gpus}", workload={"global_tokens": tokens},
                execution={"nodes": 1, "gpus_per_node": gpus})
    for routing in ("uniform", "mild_skew", "heavy_skew"):
        add(f"E3-{routing}", workload={"routing": routing})
    k = base["model"]["top_k"]
    for top_k in sorted({max(1, k // 2), k, 2 * k}):
        if top_k <= base["model"]["num_experts"]:
            add(f"E5-k{top_k}", model={"top_k": top_k})
    for nodes, per_node in ((1, 4), (2, 2), (4, 1)):
        add(f"E4-placement-n{nodes}-gpn{per_node}",
            execution={"nodes": nodes, "gpus_per_node": per_node})
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(__file__).parent / "configs/mixtral.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases = generate(load_config(args.base))
    # Refuse collisions rather than overwriting earlier experiment settings.
    if args.output.exists():
        raise SystemExit(f"Output already exists: {args.output}; choose a new directory")
    args.output.mkdir(parents=True)
    for case in cases:
        write_json(args.output / f"{case['experiment']}.json", case)
    print(f"Generated {len(cases)} configurations in {args.output}")


if __name__ == "__main__":
    main()
