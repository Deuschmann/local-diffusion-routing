"""Compare continuous, shared diffusion variants on crossed MNIST pairs."""

import argparse
import gzip
import hashlib
import json
import platform
import struct
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from diffusion import ATTENTION_MODES, MODES, SharedDiffusion


BATCH = 128
WIDTH = 32
PHASES = {"matched": ("mixed", 4), "long": ("extended", 8)}
RADIUS = 0.80


def read_idx(path, shape):
    with gzip.open(path, "rb") as stream:
        header = struct.pack(f">{len(shape) + 1}I", 0x0800 + len(shape), *shape)
        if stream.read(len(header)) != header:
            raise ValueError(f"Unexpected IDX header in {path}")
        return np.frombuffer(stream.read(), dtype=np.uint8).reshape(shape)


def read_split(directory, prefix, size):
    images = read_idx(directory / f"{prefix}-images-idx3-ubyte.gz", (size, 28, 28))
    labels = read_idx(directory / f"{prefix}-labels-idx1-ubyte.gz", (size,))
    return images, labels


def fingerprint(image):
    return hashlib.blake2b(image.data, digest_size=16).digest()


def pilot_image_ids(labels):
    # Recreate the earlier, with-replacement pilot and smoke draws.
    observed = set()
    for groups in (1000, 24):
        rng = np.random.default_rng(43)
        for parity in (0, 1):
            choice = rng.choice(np.flatnonzero(labels % 2 == parity), (groups, 2))
            observed.update(choice.ravel().tolist())
    return observed


def split_pool(train, test):
    train_images, train_labels = train
    test_images, test_labels = test
    seen = set()
    train_ids = []
    for index, image in enumerate(train_images):
        digest = fingerprint(image)
        if digest not in seen:
            seen.add(digest)
            train_ids.append(index)
    pilot = pilot_image_ids(test_labels)
    pilot_hashes = {fingerprint(test_images[i]) for i in pilot}
    used_test = set()
    test_ids = []
    train_overlap = 0
    for index, image in enumerate(test_images):
        digest = fingerprint(image)
        if digest in seen:
            train_overlap += 1
            continue
        if digest not in pilot_hashes and digest not in used_test:
            used_test.add(digest)
            test_ids.append(index)
    train_ids, test_ids = np.array(train_ids), np.array(test_ids)
    # Recreate the eight-group, no-replacement smoke run on the pre-exclusion pool.
    smoke_rng = np.random.default_rng(1053)
    safe_smoke_ids = np.concatenate([
        smoke_rng.choice(test_ids[test_labels[test_ids] % 2 == parity], 16, replace=False)
        for parity in (0, 1)
    ])
    safe_smoke_hashes = {fingerprint(test_images[i]) for i in safe_smoke_ids}
    test_ids = test_ids[~np.isin(test_ids, safe_smoke_ids)]
    pilot_hashes |= safe_smoke_hashes
    used_test -= safe_smoke_hashes
    if used_test & (seen | pilot_hashes):
        raise RuntimeError("Holdout pixels overlap training or pilot test images")
    audit = {
        "official_train_unique_pixels": len(train_ids),
        "pilot_and_smoke_test_indices": len(pilot) + len(safe_smoke_ids),
        "official_test_exact_train_duplicates_removed": train_overlap,
        "holdout_unique_pixels_after_exclusion": len(test_ids),
        "holdout_available_by_parity": np.bincount(test_labels[test_ids] % 2, minlength=2).tolist(),
        "training_available_by_parity": np.bincount(train_labels[train_ids] % 2, minlength=2).tolist(),
        "holdout_train_pixel_overlap": len(used_test & seen),
        "holdout_pilot_pixel_overlap": len(used_test & pilot_hashes),
        "sampling": "no replacement within each split, before the four-way crossing",
    }
    return train_ids, test_ids, audit


def crossed_pairs(images, labels, eligible, groups, seed):
    rng = np.random.default_rng(seed)
    choices = np.stack([rng.choice(eligible[labels[eligible] % 2 == p], (groups, 2), replace=False)
                        for p in (0, 1)], axis=2)
    if len(np.unique(choices)) != 4 * groups:
        raise RuntimeError("The same original image was used in more than one group")
    indices = np.stack((choices[:, 0, [0, 0, 1, 1]], choices[:, 1, [0, 1, 0, 1]]), axis=2)
    pixels = torch.from_numpy(images[indices.reshape(-1)]).float().unsqueeze(1) / 255
    pooled = F.adaptive_avg_pool2d(pixels, (8, 8)).flatten(1)
    x = F.normalize(pooled - pooled.mean(1, keepdim=True), dim=-1).reshape(-1, 2, 64)
    parity = torch.from_numpy(labels[indices].reshape(-1, 2) % 2).bool()
    y = torch.cat((parity, parity[:, :1] ^ parity[:, 1:]), dim=1)
    expected = torch.tensor([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=torch.bool)
    if not torch.equal(y.reshape(-1, 4, 3), expected.expand(groups, -1, -1)):
        raise RuntimeError("Crossed pairs must contain EE, EO, OE and OO in every group")
    return x, y.float()


def geometry(groups, kind, seed):
    generator = torch.Generator().manual_seed(seed)
    span = torch.rand(groups, 1, generator=generator)
    yaw = 0.8 * torch.rand(groups, 1, generator=generator) - 0.4
    shift = 0.5 * torch.rand(groups, 1, 2, generator=generator) - 0.25
    near_span = 0.52 + 0.18 * span
    far_span = 1.84 + 0.28 * span
    if kind == "mixed":
        order = torch.randperm(groups, generator=generator)
        near = (order < groups // 2).unsqueeze(1)
        length = torch.where(near, near_span, far_span)
    else:
        length = near_span if kind == "near" else far_span
    relay_count = {"far_no_relays": 0, "extended": 6}.get(kind, 3)
    if kind == "extended":
        length = length * (relay_count + 1) / 4
    fractions = torch.arange(1, relay_count + 1).float().expand(groups, -1) / (relay_count + 1)
    fractions = fractions + 0.02 * (torch.rand(groups, relay_count, generator=generator) - 0.5)
    endpoints = torch.tensor([0., 1.]).expand(groups, -1)
    offset = (torch.cat((endpoints, fractions), dim=1) - 0.5) * length
    direction = torch.cat((yaw.cos(), yaw.sin()), dim=1)
    positions = shift + offset.unsqueeze(-1) * direction.unsqueeze(1)
    return positions.repeat_interleave(4, dim=0)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


def check_mechanism():
    torch.manual_seed(82)
    model = SharedDiffusion("local_flow", WIDTH, RADIUS, 4)
    design = geometry(8, "far", 81)
    positions = design.clone().requires_grad_()
    x = torch.randn(len(positions), 2, 64)
    outputs, history = model(x, positions, record=True)
    outputs[:, -1].sum().backward()
    errors = [(mass.sum(1) - 1).abs().max().item() for mass, _ in history]
    weights = model.transport(torch.zeros(len(positions), 5, WIDTH), positions.detach())
    distances = torch.cdist(positions.detach(), positions.detach())
    local_zero = bool((weights[distances >= RADIUS] == 0).all())
    local_positive = bool((weights[distances < RADIUS] > 0).all())
    row_error = (weights.sum(-1) - 1).abs().max().item()
    gradients = {"coordinates": positions.grad}
    gradients.update({name: getattr(model, name).weight.grad for name in ("query", "key", "velocity")})
    finite_nonzero = all(g is not None and torch.isfinite(g).all() and g.abs().max() > 0
                         for g in gradients.values())
    budgets = {mode: count_parameters(SharedDiffusion(mode, WIDTH, RADIUS, 9)) for mode in MODES}
    same_budget = set(budgets.values()) == {count_parameters(model)}
    perm = torch.tensor([0, 1, 4, 2, 3])
    with torch.inference_mode():
        relay_permutation_error = (outputs - model(x, positions[:, perm])).abs().max().item()
        longer = model(x, geometry(8, "extended", 81), steps=8)
    if (max(errors) >= 1e-6 or row_error >= 1e-6 or not (local_zero and local_positive and finite_nonzero
            and same_budget and torch.isfinite(longer).all()) or relay_permutation_error >= 1e-5):
        raise RuntimeError("Shared transport mechanism check failed")
    return {"max_mass_error": max(errors), "max_row_error": row_error,
            "exact_zero_outside_radius": local_zero, "positive_inside_radius": local_positive,
            "finite_nonzero_gradients": list(gradients), "same_budget_with_more_steps_and_carriers": same_budget,
            "max_error_reordering_relay_storage": relay_permutation_error,
            "mode_parameter_counts": budgets}


def fit(model, train, positions, epochs, seed):
    x, y = train
    permutation = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    weight = x.new_tensor([0.25, 0.25, 1.0])
    history = []
    model.train()
    for _ in range(epochs):
        losses = []
        for index in torch.randperm(len(x), generator=permutation).split(BATCH):
            logits = model(x[index], positions[index])
            loss = F.binary_cross_entropy_with_logits(logits, y[index], weight=weight)
            if not torch.isfinite(loss):
                raise RuntimeError("Training produced non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.detach().item())
        history.append(mean(losses))
    return history


@torch.inference_mode()
def evaluate(model, test, positions, **intervention):
    model.eval()
    x, y = test
    logits = torch.cat([model(xb, pb, **intervention)
                        for xb, pb in zip(x.split(BATCH), positions.split(BATCH))])
    if not torch.isfinite(logits).all():
        raise RuntimeError("Evaluation produced non-finite logits")
    pred = logits > 0
    correct = (pred == y.bool()).double()
    left, right, xor = correct.mean(0).tolist()
    xor_from_bits = ((pred[:, 0] ^ pred[:, 1]) == y[:, 2].bool()).double().mean().item()
    crossed = logits[:, 2].double().reshape(-1, 4)
    interaction = (crossed[:, 0] - crossed[:, 1] - crossed[:, 2] + crossed[:, 3]).abs().mean().item()
    return {"left": left, "right": right, "xor": xor, "xor_from_parity_heads": xor_from_bits,
            "all_four": correct[:, 2].reshape(-1, 4).bool().all(1).double().mean().item(),
            "logit_interaction": interaction}


@torch.inference_mode()
def time_forward(model, x, positions):
    for _ in range(8):
        model(x, positions)
    times = []
    for _ in range(30):
        start = perf_counter()
        model(x, positions)
        times.append((perf_counter() - start) * 1e6 / len(x))
    return median(times)


def summarize(runs):
    results = {}
    for mode in dict.fromkeys(row["mode"] for row in runs):
        rows = [row for row in runs if row["mode"] == mode]
        tests = {}
        for case in rows[0]["tests"]:
            metrics = {}
            for metric in rows[0]["tests"][case]:
                values = [row["tests"][case][metric] for row in rows]
                metrics[metric] = {"mean": mean(values), "sd": stdev(values) if len(values) > 1 else None}
            tests[case] = metrics
        results[mode] = {"parameters": rows[0]["parameters"], "tests": tests}
    return results


def save(path, report):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--phase", choices=PHASES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-groups", type=int, default=2400)
    parser.add_argument("--test-groups", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.train_groups, args.test_groups, args.epochs, args.threads) < 1:
        parser.error("Use positive groups, epochs, and thread count")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    training_case, steps = PHASES[args.phase]
    train_split = read_split(args.data_dir, "train", 60000)
    test_split = read_split(args.data_dir, "t10k", 10000)
    train_ids, test_ids, audit = split_pool(train_split, test_split)
    report = {"settings": {"phase": args.phase, "training_geometry": training_case,
                           "train_groups": args.train_groups, "test_groups": args.test_groups,
                           "batch": BATCH, "epochs": args.epochs, "seeds": args.seeds,
                           "modes": args.modes, "width": WIDTH, "steps": steps, "radius": RADIUS,
                           "mnist_seeds": [42, 1053], "geometry_seeds": [142, 143],
                           "threads": args.threads, "torch": str(torch.__version__),
                           "machine": platform.machine(), "deterministic_algorithms": True},
              "checks": check_mechanism(), "data_audit": audit, "runs": []}
    for groups, key in ((args.train_groups, "training_available_by_parity"),
                        (args.test_groups, "holdout_available_by_parity")):
        if 2 * groups > min(audit[key]):
            parser.error(f"Insufficient independent images for {groups} groups in {key}")
    train = crossed_pairs(*train_split, train_ids, args.train_groups, 42)
    test = crossed_pairs(*test_split, test_ids, args.test_groups, 1053)
    training_geometry = geometry(args.train_groups, training_case, 142)
    cases = {case: geometry(args.test_groups, case, 143)
             for case in ("near", "far", "far_no_relays", "extended")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"phase": args.phase, "data_audit": audit, "checks": report["checks"]}), flush=True)
    for seed in args.seeds:
        for mode in args.modes:
            start = perf_counter()
            torch.manual_seed(seed)
            model = SharedDiffusion(mode, WIDTH, RADIUS, steps)
            losses = fit(model, train, training_geometry, args.epochs, seed)
            tests = {name: evaluate(model, test, positions) for name, positions in cases.items()}
            tests["far_transport_off"] = evaluate(model, test, cases["far"], disable_transport=True)
            for rounds in (0, 1, 2, 3, 4):
                tests[f"far_steps_{rounds}"] = evaluate(model, test, cases["far"], steps=rounds)
            for rounds in (3, 4, 6, 8, 12):
                tests[f"extended_steps_{rounds}"] = evaluate(model, test, cases["extended"], steps=rounds)
            tests["extended_transport_off"] = evaluate(model, test, cases["extended"], disable_transport=True)
            if mode in ATTENTION_MODES:
                tests["far_geometry_only"] = evaluate(model, test, cases["far"], geometry_only=True)
            if mode == "local_flow":
                tests["far_positions_frozen"] = evaluate(model, test, cases["far"], freeze_positions=True)
            if args.phase == "long":
                farthest = cases["extended"]
                tests["extended_no_relays"] = evaluate(model, test, farthest[:, :2])
                if mode in ATTENTION_MODES:
                    tests["extended_geometry_only"] = evaluate(model, test, farthest, geometry_only=True)
                if mode == "local_flow":
                    tests["extended_positions_frozen"] = evaluate(model, test, farthest, freeze_positions=True)
            for case in ("near", "far", "extended"):
                tests[case]["forward_us_per_pair"] = time_forward(model, test[0][:BATCH], cases[case][:BATCH])
            report["runs"].append({"mode": mode, "seed": seed, "parameters": count_parameters(model),
                                   "train_loss": losses, "tests": tests, "elapsed_seconds": perf_counter() - start})
            report["summary"] = summarize(report["runs"])
            save(args.output, report)
            print(f"{seed} {mode:17s}  " + "  ".join(f"{name}={tests[name]['xor']:.2%}"
                  for name in (*cases, "far_transport_off")) +
                  f"  elapsed={perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
