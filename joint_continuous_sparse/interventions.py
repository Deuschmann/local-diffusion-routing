"""Remove score refresh, content scores, or relays without retraining."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from executor import JointDiffusion
from run_joint import coordinates, holdout, measure, save, source_hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((args.run / "02_calibration.json").read_text())
    if protocol["settings"]["sha256"] != source_hashes():
        raise RuntimeError("The calibrated implementation changed")
    torch.set_num_threads(protocol["settings"]["threads"])
    torch.use_deterministic_algorithms(True)
    args.test_groups = protocol["settings"]["test_groups"]
    data, audit = holdout(args)
    pos = coordinates(args.test_groups, "extended", 80210)
    results = []
    for entry in protocol["runs"]:
        if entry["route"] != "adaptive":
            continue
        seed = entry["seed"]
        path = args.run / f"adaptive_{seed}.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["weight_sha256"]:
            raise RuntimeError("A calibrated checkpoint changed")
        model = JointDiffusion("adaptive").eval()
        model.load_state_dict(torch.load(path, weights_only=True))
        outcomes = {"full": measure(model, data, pos, 8),
                    "without_relays": measure(model, data, pos[:, :2], 8)}
        model.route = "once"
        outcomes["content_scores_frozen_after_initial"] = measure(model, data, pos, 8)
        model.route = "distance"
        model.mode = "local_distance"
        outcomes["only_geometry_scores"] = measure(model, data, pos, 8)
        results.append({"seed": seed, "runs": outcomes})
        print(seed, {key: round(row["xor"], 5) for key, row in outcomes.items()}, flush=True)
    save(args.run / "04_interventions.json",
         {"settings": protocol["settings"], "data_audit": audit, "seeds": results})


if __name__ == "__main__":
    main()
