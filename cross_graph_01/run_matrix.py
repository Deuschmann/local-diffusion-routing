"""Run all paired seeds, then evaluate the locked dataset matrix."""

import argparse
import fcntl
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STAGE = Path(__file__).resolve().parent
MODES = ("sender", "receiver", "gine")
SEEDS = (0, 1, 2)
LOGS = STAGE / "logs"


def run(dataset, action, name, *args):
    script = "zinc_experiment.py" if dataset == "zinc" else "experiment.py"
    with (LOGS / f"{dataset}_{name}.log").open("a") as log:
        subprocess.run([sys.executable, "-u", str(STAGE / script), action,
                        dataset, *args], stdout=log, stderr=subprocess.STDOUT, check=True)


def train_seed(dataset, seed):
    for offset in SEEDS:
        mode = MODES[(seed + offset) % len(MODES)]
        finished = STAGE / "runs" / dataset / f"{mode}_{seed}" / "lock.json"
        if not finished.exists():
            print(f"Training {dataset} {mode} seed={seed}", flush=True)
            run(dataset, "train", f"{mode}_{seed}", "--mode", mode, "--seed", str(seed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("zinc", "dd"))
    args = parser.parse_args()
    dataset = args.dataset
    LOGS.mkdir(exist_ok=True)
    with (LOGS / f"{dataset}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(dataset, "smoke", "smoke")
        with ThreadPoolExecutor(max_workers=len(SEEDS)) as pool:
            list(pool.map(lambda seed: train_seed(dataset, seed), SEEDS))
        run(dataset, "test", "test")
        print(f"Complete {dataset}", flush=True)


if __name__ == "__main__":
    main()
