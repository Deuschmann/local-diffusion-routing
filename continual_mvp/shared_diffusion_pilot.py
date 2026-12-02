"""Check shared soft transport with adaptive, distance-only, and disabled routing."""

import argparse
from pathlib import Path
from statistics import mean, stdev

import torch
from torch.nn import functional as F

import continual_mvp as mvp
import token_meeting as joint
from shared_diffusion import SharedDiffusion


def check_architecture():
    torch.manual_seed(123)
    model = SharedDiffusion(mvp.DIM, width=12, side=5, steps=3)
    model.add_head("old")
    sample = torch.randn(4, 2, mvp.DIM)
    positions = torch.tensor([[-0.71, 0.1], [0.57, -0.2]])
    outputs, activity = model(sample, positions, trace=True)
    previous = outputs["old"].detach()
    error = (activity.sum(-1) - 1).abs().max().item()
    if error > 1e-6 or not (activity > 0).all():
        raise RuntimeError("Local transport failed to conserve positive activity")
    mass, state = model.inject(sample, positions)
    _, _, fractions = model.transition(mass, state)
    if (fractions[:, ~model.valid] != 0).any() or not torch.allclose(fractions.sum(-1), torch.ones_like(mass)):
        raise RuntimeError("Transport weights must be normalized over valid local edges")
    if not (fractions[:, model.valid] > 0).all():
        raise RuntimeError("Valid local edges must have positive soft weights")
    outputs["old"].sum().backward()
    for name, parameter in model.named_parameters():
        if parameter.grad is None or not torch.isfinite(parameter.grad).all():
            raise RuntimeError(f"{name} failed to receive a finite gradient")
    if torch.count_nonzero(model.entry_offset.weight.grad) == 0 or torch.count_nonzero(model.query.weight.grad) == 0:
        raise RuntimeError("Injection and transport must receive a nonzero gradient")
    model.add_head("new", outputs=3)
    if not torch.equal(model(sample, positions)["old"], previous):
        raise RuntimeError("Appending an output head changed the old logits")
    wider = SharedDiffusion(mvp.DIM, width=12, side=9, steps=6)
    wider.add_head("old")
    wider.add_head("new", outputs=3)
    if mvp.parameter_count(wider) != mvp.parameter_count(model):
        raise RuntimeError("Parameters must be shared across all sites and steps")
    return {"max_activity_conservation_error": error, "head_append_preserves_logits": True,
            "local_normalized_soft_edges": True, "finite_gradients": True,
            "same_parameter_count_for_5x5_and_9x9_with_more_steps": True}


def fit(model, train, epochs, seed, routing):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    order = torch.Generator().manual_seed(seed)
    x, y = train
    weights = x.new_tensor([0.25, 0.25, 1.0])
    history = []
    for _ in range(epochs):
        losses = []
        for indices in torch.randperm(len(y), generator=order).split(joint.BATCH):
            scores = torch.cat(tuple(model(x[indices], routing=routing).values()), dim=1)
            loss = F.binary_cross_entropy_with_logits(scores, y[indices], weight=weights)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach().item())
        history.append(mean(losses))
    return history


@torch.inference_mode()
def evaluate(model, test, routing):
    model.eval()
    x, y = test
    logits = torch.cat([torch.cat(tuple(model(batch, routing=routing).values()), dim=1)
                        for batch in x.split(joint.BATCH)])
    correct = (logits > 0) == y.bool()
    out = dict(zip(joint.TASK_NAMES, correct.double().mean(0).tolist()))
    out["xor_all_four"] = correct[:, 2].reshape(-1, 4).all(1).double().mean().item()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-groups", type=int, default=1200)
    parser.add_argument("--test-groups", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    if min(args.epochs, args.train_groups, args.test_groups) < 1:
        parser.error("Group and epoch counts must be positive")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    checks = check_architecture()
    train = joint.load_pairs(args.data_dir, "train", 60000, args.train_groups, 42)
    test = joint.load_pairs(args.data_dir, "t10k", 10000, args.test_groups, 43)
    runs = []
    width, side, steps = 32, 3, 3
    modes = ("adaptive", "fixed", "off")
    for seed in args.seeds:
        for mode in modes:
            torch.manual_seed(seed)
            model = SharedDiffusion(mvp.DIM, width=width, side=side, steps=steps)
            for name in joint.TASK_NAMES:
                model.add_head(name)
            losses = fit(model, train, args.epochs, seed, mode)
            metrics = evaluate(model, test, mode)
            runs.append({"seed": seed, "mode": mode, "parameters": mvp.parameter_count(model),
                         "parameters_with_gradient": sum(p.numel() for p in model.parameters()
                                                         if p.grad is not None),
                         "loss": losses, "test": metrics})
            print(f"{seed} {mode} {metrics}", flush=True)
            if mode == "adaptive":
                without_transport = evaluate(model, test, "off")
                runs[-1]["test_transport_disabled"] = without_transport
                print(f"{seed} adaptive, disabled at test {without_transport}", flush=True)
    summary = {}
    for mode in modes:
        group = [result for result in runs if result["mode"] == mode]
        xor = [row["test"]["xor"] for row in group]
        summary[mode] = dict(xor=mean(xor), xor_sd=stdev(xor) if len(xor) > 1 else None,
                             xor_all_four=mean(row["test"]["xor_all_four"] for row in group))
    settings = {"train_groups": args.train_groups, "test_groups": args.test_groups,
                "epochs": args.epochs, "seeds": args.seeds, "width": width, "side": side,
                "steps": steps, "pair_seeds": [42, 43], "torch": str(torch.__version__),
                "deterministic_algorithms": True}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    mvp.save_report(args.output, {"settings": settings, "architecture_checks": checks,
                                 "runs": runs, "summary": summary})


if __name__ == "__main__":
    main()
