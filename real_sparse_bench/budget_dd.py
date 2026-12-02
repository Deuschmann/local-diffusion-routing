"""Evaluate all trained models under common estimated MAC limits."""

import argparse
import json
from pathlib import Path

import torch

from data_dd import load_data
from models import GraphModel
from run_dd import OBSERVATIONS, digest, predict, prepare_batches, save


CAPS = (3_000_000, 5_000_000, 9_000_000)
DEPTHS = (1, 2, 3, 4)


def set_depth(model, depth):
    model.steps = depth
    if model.mode == "ggnn":
        model.conv.num_layers = depth


def load_checkpoint(run, row, width):
    path = run / row["weights"]
    if digest(path) != row["weight_sha256"]:
        raise RuntimeError("Checkpoint changed after the validation lock")
    model = GraphModel(row["mode"], width).eval()
    model.load_state_dict(torch.load(path, weights_only=True))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    trained = json.loads((args.run / "02_training.json").read_text())
    settings = trained["settings"]
    torch.set_num_threads(settings["threads"])
    torch.use_deterministic_algorithms(True)
    root = Path(__file__).parent
    if any(digest(root/name) != val for name, val in settings["code_sha256"].items()):
        raise RuntimeError("Model or training code differs from the recorded run")
    expected = {(seed, mode) for seed in settings["seeds"] for mode in settings["modes"]}
    if {(row["seed"], row["mode"]) for row in trained["records"]} != expected:
        raise RuntimeError("Training matrix is incomplete")
    data = load_data(args.archive, args.run)
    width = data["train"][0].x.size(1)
    val = {condition: prepare_batches(data["val"], condition) for condition in OBSERVATIONS}
    calibrated = []
    for row in trained["records"]:
        model = load_checkpoint(args.run, row, width)
        selections = {}
        for condition in OBSERVATIONS:
            choices = []
            for depth in DEPTHS:
                set_depth(model, depth)
                result = predict(model, val[condition], trace=True, calibrate=True)
                choices.append({"depth": depth, **result})
            decisions = {}
            for cap in CAPS:
                feasible = [r for r in choices if r["mac_per_graph"] <= cap]
                decisions[str(cap)] = max(feasible, key=lambda r: (r["auc"], -r["mac_per_graph"])) if feasible else None
            selections[condition] = {"sweep": choices, "selection": decisions}
        calibrated.append({"mode": row["mode"], "seed": row["seed"], "validation": selections})
    save(args.run / "04_budget_calibration.json", {"caps": CAPS, "depths": DEPTHS,
                                                  "budget_script_sha256": digest(Path(__file__)),
                                                  "records": calibrated})
    test = {condition: prepare_batches(data["test"], condition) for condition in OBSERVATIONS}
    profiles = []
    for row, choice in zip(trained["records"], calibrated):
        model = load_checkpoint(args.run, row, width)
        results = {}
        for condition in OBSERVATIONS:
            predictions = {}
            for cap, decision in choice["validation"][condition]["selection"].items():
                if decision is None:
                    predictions[cap] = None
                else:
                    depth = decision["depth"]
                    set_depth(model, depth)
                    report = predict(model, test[condition], trace=True, threshold=decision["threshold"])
                    predictions[cap] = {"depth": depth, **report}
            results[condition] = predictions
        profiles.append({"mode": row["mode"], "seed": row["seed"], "test": results})
        print(row["seed"], row["mode"], "budget test complete", flush=True)
    save(args.run / "04_budget_test.json", {"caps": CAPS, "profiles": profiles})


if __name__ == "__main__":
    main()
