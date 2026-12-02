"""Held-out crossed-MNIST comparison and exact dispatch audit."""

import argparse
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch

from executor import BACKENDS, ROUTES, JointDiffusion
from experiment import crossed_pairs, fingerprint, fit, geometry, read_split, save, split_pool
from sparse_dispatch_audit import make_input


SEEDS = (0, 1, 2)
CAPS = (100_000, 200_000, 425_000)
CASES = ("near", "extended")
BATCH = 128


def source_hashes():
    import diffusion
    import experiment

    paths = {name: Path(module.__file__) for name, module in
             (("diffusion", diffusion), ("experiment", experiment))}
    paths.update(executor=Path(__file__).with_name("executor.py"), runner=Path(__file__))
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


def training(args):
    train = read_split(args.data, "train", 60000)
    seen = set()
    eligible = []
    for i, image in enumerate(train[0]):
        digest = fingerprint(image)
        if digest not in seen:
            seen.add(digest)
            eligible.append(i)
    eligible = np.array(eligible)
    rng = np.random.default_rng(80203)
    draw = [rng.permutation(eligible[train[1][eligible] % 2 == bit]) for bit in (0, 1)]
    tr = np.concatenate([ids[:2 * args.train_groups] for ids in draw])
    va = np.concatenate([ids[2 * args.train_groups:2 * (args.train_groups + args.val_groups)]
                         for ids in draw])
    if len(tr) != 4 * args.train_groups or len(va) != 4 * args.val_groups or np.intersect1d(tr, va).size:
        raise RuntimeError("Training and validation must use separate images")
    return crossed_pairs(*train, tr, args.train_groups, 80204), crossed_pairs(
        *train, va, args.val_groups, 80205)


def holdout(args):
    train = read_split(args.data, "train", 60000)
    test = read_split(args.data, "t10k", 10000)
    _, usable, audit = split_pool(train, test)
    rng = np.random.default_rng(1053)
    agent1 = np.concatenate([rng.choice(usable[test[1][usable] % 2 == bit],
                                       (1000, 2), replace=False).flatten() for bit in (0, 1)])
    agent2 = torch.randperm(10000, generator=torch.Generator().manual_seed(4250))[:3000].numpy()
    excluded = {fingerprint(test[0][i]) for i in np.concatenate((agent1, agent2))}
    usable = np.array([i for i in usable if fingerprint(test[0][i]) not in excluded])
    available = np.bincount(test[1][usable] % 2, minlength=2).tolist()
    if 2 * args.test_groups > min(available):
        raise RuntimeError(f"Not enough fresh groups ({available} available by parity)")
    audit.update(available_after_both_previous_holdouts=available,
                 previous_agent1_formal_images=len(agent1), previous_agent2_formal_images=len(agent2),
                 overlap_with_both_previous_formal_holdouts=0)
    return crossed_pairs(*test, usable, args.test_groups, 80206), audit


def coordinates(groups, case, seed):
    pos = geometry(groups, case, seed)
    if case == "near":
        # Keep the same tensor shape. These three extra sites are beyond range.
        far = pos.new_tensor([[7, 0], [10, 0], [13, 0]]).expand(len(pos), -1, -1)
        pos = torch.cat((pos, far), dim=1)
    return pos


@torch.inference_mode()
def measure(model, data, pos, steps, backend="edges"):
    x, y = data
    output, totals = [], Counter()
    for xb, pb in zip(x.split(BATCH), pos.split(BATCH)):
        logits, stats = model(xb, pb, steps=steps, backend=backend, record=True)
        output.append(logits)
        totals.update(stats)
    logits = torch.cat(output)
    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite evaluation predictions")
    ok = (logits[:, 2] > 0) == y[:, 2].bool()
    return {"steps": steps, "xor": ok.double().mean().item(),
            "four_correct": ok.reshape(-1, 4).all(1).double().mean().item(),
            "mac_per_pair": model.mac_estimate(totals) / len(x),
            "counts_per_pair": {name: value / len(x) for name, value in totals.items()}}


@torch.inference_mode()
def time_pair(model, x, pos, steps, batch, repeats=9):
    x, pos = x[:batch], pos[:batch]
    times = {b: [] for b in BACKENDS}
    for _ in range(3):
        for backend in BACKENDS:
            model(x, pos, steps=steps, backend=backend)
    for trial in range(repeats):
        for backend in BACKENDS[::1 if trial % 2 else -1]:
            start = perf_counter()
            model(x, pos, steps=steps, backend=backend)
            times[backend].append((perf_counter() - start) * 1e3)
    return {backend: median(samples) for backend, samples in times.items()}


@torch.inference_mode()
def audit_pair(model, x, pos, steps=8):
    logits, rows = {}, {}
    for backend in BACKENDS:
        called = []
        hook = model.reaction.register_forward_pre_hook(
            lambda _, args: called.append(args[0].numel() // args[0].shape[-1]))
        try:
            logits[backend], rows[backend] = model(x, pos, steps=steps, backend=backend, record=True)
        finally:
            hook.remove()
        if rows[backend]["reaction_rows"] != sum(called):
            raise RuntimeError(f"Reaction count disagrees with executed rows for {backend}")
    errors = {b: (logits["dense"] - logits[b]).abs().max().item() for b in BACKENDS[1:]}
    if any(not torch.allclose(logits["dense"], logits[b], atol=2e-5, rtol=2e-5) for b in BACKENDS[1:]):
        raise RuntimeError(f"Compaction changed logits: {model.route} {errors}")
    return {"max_error": errors, "counts_per_pair": {
        b: {key: value / len(x) for key, value in row.items()} for b, row in rows.items()}}


def audit(args):
    results = []
    for seed in SEEDS:
        for route in ROUTES:
            torch.manual_seed(seed)
            model = JointDiffusion(route).eval()
            for carriers in (8, 32, 64):
                x, pos = make_input(carriers, batch=64, seed=808)
                results.append({"seed": seed, "route": route, "carriers": carriers,
                                **audit_pair(model, x, pos),
                                "latency_ms_batch64": time_pair(model, x, pos, 8, 64)})
    save(args.output / "01_audit.json", {"hashes": source_hashes(), "runs": results})
    print("Verified 36 synthetic same-weight cases", flush=True)


def train(args, settings):
    train_data, val = training(args)
    near, long = (coordinates(args.train_groups, case, 80207) for case in CASES)
    rng = torch.Generator().manual_seed(80209)
    near_group = torch.randperm(args.train_groups, generator=rng) < args.train_groups // 2
    mixed = torch.where(near_group.repeat_interleave(4)[:, None, None], near, long)
    val_pos = {case: coordinates(args.val_groups, case, 80208) for case in CASES}
    records = []
    for seed in args.seeds:
        for route in ROUTES:
            torch.manual_seed(seed)
            model = JointDiffusion(route)
            losses = fit(model, train_data, mixed, args.epochs, seed)
            model.eval()
            params = sum(p.numel() for p in model.parameters())
            if params != 8419:
                raise RuntimeError(f"Mismatched parameters: {route} has {params}")
            val_rows, locks = {}, {}
            for case, pos in val_pos.items():
                val_rows[case] = [measure(model, val, pos, steps) for steps in range(1, 9)]
                choices = {}
                for budget in CAPS:
                    feasible = [r for r in val_rows[case] if r["mac_per_pair"] <= budget]
                    selected = (max(feasible, key=lambda r: (r["xor"], -r["mac_per_pair"])) if feasible
                                else min(val_rows[case], key=lambda r: r["mac_per_pair"]))
                    choices[str(budget)] = {**selected, "budget_feasible": bool(feasible)}
                locks[case] = choices
            output = args.output / f"{route}_{seed}.pt"
            torch.save(model.state_dict(), output)
            records.append({"seed": seed, "route": route, "params": params, "loss": losses,
                            "weight_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
                            "validation": val_rows, "locked": locks})
            save(args.output / "02_calibration.json", {"settings": settings, "runs": records})
            print(f"{seed} {route} validation near/long, 8 steps: "
                  f"{val_rows['near'][-1]['xor']:.3f} / {val_rows['extended'][-1]['xor']:.3f}", flush=True)


def test(args, settings):
    locked = json.loads((args.output / "02_calibration.json").read_text())
    if locked["settings"] != settings or len(locked["runs"]) != len(args.seeds) * len(ROUTES):
        raise RuntimeError("Training and calibration must be complete with the same protocol")
    for item in locked["runs"]:
        path = args.output / f"{item['route']}_{item['seed']}.pt"
        if item["weight_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise RuntimeError(f"Weight file changed after calibration: {path}")
    test_data, split_audit = holdout(args)
    results = []
    for item in locked["runs"]:
        seed, route = item["seed"], item["route"]
        model = JointDiffusion(route).eval()
        model.load_state_dict(torch.load(args.output / f"{route}_{seed}.pt", weights_only=True))
        forecasts = {}
        for case in CASES:
            pos = coordinates(args.test_groups, case, 80210)
            steps = {row["steps"] for row in item["locked"][case].values()} | {8}
            metrics = {}
            for depth in sorted(steps):
                out = measure(model, test_data, pos, depth)
                out["equivalence"] = audit_pair(model, test_data[0][:BATCH], pos[:BATCH], depth)
                out["latency_ms"] = {str(batch): time_pair(model, test_data[0], pos, depth, batch)
                                     for batch in (1, 64)}
                metrics[str(depth)] = out
            forecasts[case] = {"fixed_eight": metrics["8"], "budgets": {
                cap: {**metrics[str(row["steps"])], "budget_feasible_on_validation": row["budget_feasible"]}
                for cap, row in item["locked"][case].items()}}
        results.append({"seed": seed, "route": route, "cases": forecasts})
        save(args.output / "03_holdout.json", {"settings": settings, "data_audit": split_audit,
                                             "runs": results})
        print(f"{seed} {route} test 8 steps: "
              + " / ".join(f"{forecasts[c]['fixed_eight']['xor']:.3f}" for c in CASES), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("audit", "train", "test"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-groups", type=int, default=1600)
    parser.add_argument("--val-groups", type=int, default=400)
    parser.add_argument("--test-groups", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if args.phase != "audit" and args.data is None:
        parser.error("MNIST IDX path is required for training or test")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    settings = {"train_groups": args.train_groups, "val_groups": args.val_groups,
                "test_groups": args.test_groups, "epochs": args.epochs, "seeds": list(args.seeds),
                "steps": 8, "width": 32, "radius": 0.8, "caps": list(CAPS), "threads": 2,
                "torch": str(torch.__version__), "system": platform.platform(), "sha256": source_hashes()}
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "audit":
        audit(args)
    elif args.phase == "train":
        train(args, settings)
    else:
        test(args, settings)


if __name__ == "__main__":
    main()
