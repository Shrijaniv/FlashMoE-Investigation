"""Print or submit a Slurm command whose resources match the configuration."""
import argparse
from pathlib import Path
import shlex
import subprocess

from common import load_config


def make_command(config_path, results, account, constraint, time_limit):
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    execution = config["execution"]
    here = Path(__file__).resolve().parent
    log_root = Path(results).resolve() / "slurm_logs"
    return [
        "sbatch", f"--account={account}", f"--constraint={constraint}",
        f"--nodes={execution['nodes']}", "--ntasks-per-node=1",
        f"--gpus-per-node={execution['gpus_per_node']}", "--cpus-per-task=16",
        f"--time={time_limit}", f"--output={log_root}/%x-%j.out",
        f"--error={log_root}/%x-%j.err", "--job-name=team12-flashmoe",
        str(here / "launch.slurm"), str(config_path), str(Path(results).resolve()), str(here),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--account", default="m4999")
    parser.add_argument("--constraint", default="gpu&hbm40g")
    parser.add_argument("--time", default="00:30:00")
    parser.add_argument("--qos", help="Optional site QoS, e.g. debug for a short validation job")
    parser.add_argument("--submit", action="store_true", help="Submit; otherwise print only")
    args = parser.parse_args()
    command = make_command(args.config, args.results, args.account, args.constraint, args.time)
    if args.qos:
        command.insert(1, f"--qos={args.qos}")
    print(shlex.join(command), flush=True)
    if args.submit:
        (args.results / "slurm_logs").mkdir(parents=True, exist_ok=True)
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
