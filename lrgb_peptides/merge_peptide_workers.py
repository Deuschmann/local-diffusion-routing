"""Validate separate seed ledgers and collect the checkpoints for held-out testing."""

import argparse
import json
import shutil
from pathlib import Path

from peptide_data import TASKS, sha256
from peptide_models import MODES
from train_peptides import atomic_save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    settings, records = None, []
    for path in sorted((args.run/"workers").glob("*/training.json")):
        worker = json.loads(path.read_text())
        if settings is None:
            settings = worker["settings"]
        if settings != worker["settings"]:
            raise RuntimeError("Workers used different settings")
        for row in worker["runs"]:
            source = path.parent/row["checkpoint"]
            if sha256(source) != row["sha256"]:
                raise RuntimeError("A worker checkpoint has changed")
            records.append((row, source))
    if settings is None:
        raise RuntimeError("No training workers completed")
    expected = {(s, t, m) for s in settings["seeds"] for t in TASKS for m in MODES}
    observed = {(r["seed"], r["task"], r["mode"]) for r, _ in records}
    if observed != expected or len(observed) != len(records):
        raise RuntimeError(f"Training matrix incomplete: {len(observed)}/{len(expected)}")
    for row, source in records:
        dest = args.run/row["checkpoint"]
        if dest.exists():
            if sha256(dest) != row["sha256"]:
                raise RuntimeError(f"Conflicting collected checkpoint: {dest}")
        else:
            shutil.copyfile(source, dest)
    atomic_save(args.run/"training.json", {"settings": settings, "runs": [r for r, _ in records]})
    print(f"Collected {len(records)} validated checkpoints")


if __name__ == "__main__":
    main()
