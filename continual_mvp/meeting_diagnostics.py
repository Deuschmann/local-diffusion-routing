"""Measure parity-head agreement and intervene on trained token aggregation."""

import argparse
import json
from pathlib import Path
from statistics import mean

import torch

import continual_mvp as mvp
import token_meeting as joint


@torch.inference_mode()
def evaluate(model, test):
    model.eval()
    x, y = test
    y = y.bool()
    rows, contacts, separated = [], [], []
    for batch in x.split(joint.BATCH):
        logits, info = model(batch, trace=True)
        rows.append(logits)
        if "combined" in info:
            contacts.append(info["combined"])
            counterfactual, trace = model(batch, trace=True, force_separate=True)
            if not torch.equal(trace["junction_ids"], info["junction_ids"]):
                raise RuntimeError("The aggregation intervention changed routes")
            separated.append(counterfactual)
    logits = torch.cat(rows)
    guess = logits > 0
    right = guess == y
    derived_xor = guess[:, 0] ^ guess[:, 1]
    a, b = right[:, 0], right[:, 1]
    p_a, p_b = a.double().mean().item(), b.double().mean().item()
    out = {
        "left_accuracy": p_a, "right_accuracy": p_b,
        "xor_head_accuracy": right[:, 2].double().mean().item(),
        "xor_from_head_predictions": (derived_xor == y[:, 2]).double().mean().item(),
        "independent_estimate": p_a * p_b + (1 - p_a) * (1 - p_b),
        "both_wrong": ((~a) & (~b)).double().mean().item(),
        "prediction_agreement": (derived_xor == guess[:, 2]).double().mean().item(),
        "xor_all_four": right[:, 2].reshape(-1, 4).all(1).double().mean().item(),
    }
    if contacts:
        contact = torch.cat(contacts)
        diagnostic = torch.cat(separated)
        separated_correct = (diagnostic[:, 2] > 0) == y[:, 2]
        out.update(
            contact_by_pair=dict(zip(("EE", "EO", "OE", "OO"),
                                     contact.reshape(-1, 4).double().mean(0).tolist())),
            contact_rate=contact.double().mean().item(),
            contact_as_same_parity=(contact == ~y[:, 2]).double().mean().item(),
            forced_separate_xor=separated_correct.double().mean().item(),
            forced_separate_all_four=separated_correct.reshape(-1, 4).all(1).double().mean().item(),
            interaction=interaction_magnitude(logits),
            forced_separate_interaction=interaction_magnitude(diagnostic),
        )
        if (~contact).any():
            out["original_noncontact_xor"] = right[~contact, 2].double().mean().item()
            out["separate_noncontact_xor"] = separated_correct[~contact].double().mean().item()
            out["noncontact_majority"] = max(y[~contact, 2].double().mean().item(),
                                             (~y[~contact, 2]).double().mean().item())
    return out


def interaction_magnitude(logits):
    a, b, c, d = logits[:, 2].double().reshape(-1, 4).unbind(1)
    return (a - b - c + d).abs().mean().item()


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=here / "token_meeting_results.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())["settings"]
    torch.set_num_threads(reference["threads"])
    torch.use_deterministic_algorithms(True)
    train = joint.load_pairs(args.data_dir, "train", 60000, reference["train_groups"], 42)
    test = joint.load_pairs(args.data_dir, "t10k", 10000, reference["test_groups"], 43)
    modes = ("no_merge", "fixed_merge", "adaptive_merge", "adaptive_no_coincidence",
             "transformer", "concat_mlp")
    runs = []
    for seed in reference["seeds"]:
        for mode in modes:
            torch.manual_seed(seed)
            model = joint.make_model(mode)
            joint.train_model(model, train, reference["epochs"], seed)
            stats = evaluate(model, test)
            runs.append({"seed": seed, "mode": mode, "metrics": stats})
            print(f"{seed} {mode} {stats}", flush=True)
    summary = {}
    for mode in modes:
        rows = [r["metrics"] for r in runs if r["mode"] == mode]
        summary[mode] = {
            key: ({k: mean(row[key][k] for row in rows) for k in value}
                  if isinstance(value, dict) else mean(row[key] for row in rows))
            for key, value in rows[0].items()
            if all(key in row for row in rows)
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    settings = {**reference, "torch": str(torch.__version__), "deterministic_algorithms": True}
    mvp.save_report(args.output, {"settings": settings, "runs": runs, "summary": summary})


if __name__ == "__main__":
    main()
