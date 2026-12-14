"""Run a sequential single-node validation or experiment suite inside one allocation."""
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from common import load_config, validate_config, write_json
from make_matrix import generate

HERE = Path(__file__).resolve().parent


def cases_for_suite(base, suite):
    cases = []
    if suite == "validate":
        smoke = load_config(HERE / "configs/smoke.json")
        cases.append(("smoke-check", smoke))
        traced_smoke = copy.deepcopy(smoke)
        traced_smoke["execution"]["profile"] = True
        cases.append(("smoke-traced-check", traced_smoke))
        for gpus in (1, 2, 4):
            case = copy.deepcopy(base)
            case["experiment"] = f"mixtral-correctness-g{gpus}"
            case["workload"]["global_tokens"] = 128
            case["execution"].update(nodes=1, gpus_per_node=gpus, mode="check", warmup=2)
            cases.append((f"mixtral-check-g{gpus}", case))
        for profile in (False, True):
            case = copy.deepcopy(base)
            case["execution"].update(nodes=1, gpus_per_node=1, mode="benchmark", profile=profile)
            cases.append(("mixtral-profiled" if profile else "mixtral-baseline", case))
    else:
        for case in generate(base):
            if case["execution"]["nodes"] == 1:
                case["execution"]["profile"] = True
                cases.append((case["experiment"], case))
    for _, case in cases:
        validate_config(case)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("validate", "single-node"), default="validate")
    parser.add_argument("--base", type=Path, default=HERE / "configs/mixtral.json")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--flashmoe-root", type=Path, default=HERE / "vendor" / "FlashMoE")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--start-at", help="Start a new campaign from this named case; earlier cases are omitted")
    args = parser.parse_args()
    cases = cases_for_suite(load_config(args.base), args.suite)
    if args.start_at:
        labels = [label for label, _ in cases]
        if args.start_at not in labels:
            parser.error(f"Unknown case: {args.start_at}")
        cases = cases[labels.index(args.start_at):]
    if args.dry_run:
        print(json.dumps([{"case": label, "world_size": config["execution"]["gpus_per_node"],
                           "profile": config["execution"].get("profile", False)} for label, config in cases], indent=2))
        return
    # This process is a single agent on one node, not a torchrun worker.
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise SystemExit("Launch run_campaign.py once per allocation, not inside torchrun")
    if int(os.environ.get("SLURM_NNODES", "1")) != 1:
        raise SystemExit("This campaign runner is single-node; submit placement cases separately")
    import torch
    visible = torch.cuda.device_count()
    required = max(config["execution"]["gpus_per_node"] for _, config in cases)
    if visible < required:
        raise SystemExit(f"Suite requires {required} visible GPUs, found {visible}")
    visibility = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(str(i) for i in range(visible))).split(",")
    if len(visibility) < required:
        raise SystemExit("CUDA_VISIBLE_DEVICES does not expose enough GPUs")
    campaign_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + args.suite + "-" + uuid.uuid4().hex[:6]
    out = args.results.resolve() / campaign_id
    out.mkdir(parents=True, exist_ok=False)
    campaign = {"suite": args.suite, "status": "running", "cases": []}
    for label, config in cases:
        case_dir = out / label
        case_dir.mkdir()
        write_json(case_dir / "config.json", config)
        campaign["cases"].append({"case": label, "status": "pending", "directory": str(case_dir)})
    write_json(out / "campaign.json", campaign)
    print(f"CAMPAIGN_DIR={out}", flush=True)
    for index, ((label, config), entry) in enumerate(zip(cases, campaign["cases"])):
        case_dir = Path(entry["directory"])
        entry["status"] = "running"
        write_json(out / "campaign.json", campaign)
        environment = dict(os.environ)
        gpus = config["execution"]["gpus_per_node"]
        environment["CUDA_VISIBLE_DEVICES"] = ",".join(visibility[:gpus])
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={gpus}",
                   str(HERE / "run_experiment.py"), "--config", str(case_dir / "config.json"),
                   "--results", str(case_dir / "runs"), "--flashmoe-root", str(args.flashmoe_root.resolve())]
        print(f"[{index+1}/{len(cases)}] {label}: {gpus} GPU(s)", flush=True)
        with (case_dir / "launcher.log").open("w") as log:
            result = subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        entry["exit_code"] = result.returncode
        entry["status"] = "complete" if result.returncode == 0 else "failed"
        write_json(out / "campaign.json", campaign)
        if result.returncode:
            campaign["status"] = "failed"
            write_json(out / "campaign.json", campaign)
            print((case_dir / "launcher.log").read_text()[-12000:], flush=True)
            raise SystemExit(f"Campaign stopped at {label}; earlier results are preserved in {out}")
        from analyze import collect
        summaries, errors = collect(case_dir / "runs")
        if errors or len(summaries) != 1:
            raise RuntimeError(f"Unexpected analysis result: {errors}")
        entry["run_directory"] = str(next((case_dir / "runs").glob("*/manifest.json")).parent)
        write_json(out / "campaign.json", campaign)
    if args.suite == "validate" and any(e["case"] == "mixtral-baseline" for e in campaign["cases"]):
        from compare_overhead import compare
        by_case = {entry["case"]: entry["run_directory"] for entry in campaign["cases"]}
        write_json(out / "overhead.json", compare(by_case["mixtral-baseline"], by_case["mixtral-profiled"]))
    campaign["status"] = "complete"
    write_json(out / "campaign.json", campaign)
    subprocess.run([sys.executable, str(HERE / "analyze.py"), "--results", str(out)], check=True)
    print(f"Campaign complete: {out}", flush=True)


if __name__ == "__main__":
    main()
