"""Run all paired seeds, then evaluate the locked dataset matrix."""

import argparse
import fcntl
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STAGE = Path(__file__).resolve().parent
DEFAULT_OUTPUT = STAGE.parent / "runs_local" / "cross_graph"
MODES = ("sender", "receiver", "gine")
SEEDS = (0, 1, 2)


def run(config, action, name, *args):
    dataset = config.dataset
    script = "zinc_experiment.py" if dataset == "zinc" else "experiment.py"
    path = config.output / "logs" / f"{dataset}_{name}.log"
    command = [
        sys.executable, "-u", str(STAGE / script), action, dataset,
        "--output", str(config.output), "--device", config.device,
        "--epochs", str(config.epochs), *args,
    ]
    with path.open("a") as log:
        try:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"{dataset} {action} failed. See {path}") from exc


def train_seed(config, seed):
    for offset in SEEDS:
        mode = MODES[(seed + offset) % len(MODES)]
        record = config.output / config.dataset / f"{mode}_{seed}"
        if not (record / "lock.json").is_file() or not (record / "best.pt").is_file():
            print(f"Training {config.dataset} {mode} seed={seed}", flush=True)
            run(config, "train", f"{mode}_{seed}", "--mode", mode, "--seed", str(seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("zinc", "dd"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:N")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3))
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.output = args.output.resolve()
    if args.output == (STAGE / "runs").resolve():
        parser.error("use a new --output directory for server runs")
    workers = args.workers or (1 if args.device.startswith("cuda") else len(SEEDS))
    logs = args.output / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / f"{args.dataset}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, "smoke", "smoke")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda seed: train_seed(args, seed), SEEDS))
        run(args, "test", "test")
        print(f"Complete {args.dataset}: {args.output / args.dataset / 'test.json'}", flush=True)


if __name__ == "__main__":
    main()
