import argparse
import gzip
import json
import platform
import struct
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from model import Backbone, Router


SEEDS = (0, 1, 2)
MODES = ("one", "local", "adaptive")
BUDGETS = (0.10, 0.20, 0.35)
BATCH = 32
SIDE = 8


def idx(path, shape):
    with gzip.open(path, "rb") as stream:
        header = struct.pack(">" + "I" * (len(shape)+1), 0x0800+len(shape), *shape)
        if stream.read(len(header)) != header:
            raise ValueError(f"Wrong IDX header in {path}")
        return torch.from_numpy(np.frombuffer(stream.read(), dtype=np.uint8).copy().reshape(shape))


def read_split(directory, prefix, count):
    return (idx(directory / f"{prefix}-images-idx3-ubyte.gz", (count, 28, 28)),
            idx(directory / f"{prefix}-labels-idx1-ubyte.gz", (count,)))


def patches(images, labels, ids, shift_seed):
    rng = torch.Generator().manual_seed(shift_seed)
    offsets = torch.randint(0, 9, (len(ids), 2), generator=rng)
    xy = torch.arange(36)
    iy = xy[None, :, None] - offsets[:, :1, None]
    ix = xy[None, None, :] - offsets[:, None, 1:]
    valid = (iy >= 0) & (ix >= 0) & (iy < 28) & (ix < 28)
    pixels = images[ids[:, None, None], iy.clamp(0, 27), ix.clamp(0, 27)]
    tile = (pixels * valid).unfold(1, 8, 4).unfold(2, 8, 4)
    return tile.reshape(len(ids), SIDE*SIDE, 64).float().div_(255), labels[ids].long()


def training_splits(args):
    images, labels = read_split(args.data, "train", 60000)
    sizes = (args.train_n, args.router_n, args.val_n)
    ids = torch.randperm(len(labels), generator=torch.Generator().manual_seed(4201))[:sum(sizes)]
    return [patches(images, labels, block, 4301+i) for i, block in enumerate(ids.split(sizes))]


def test_split(args):
    images, labels = read_split(args.data, "t10k", 10000)
    ids = torch.randperm(len(labels), generator=torch.Generator().manual_seed(4250))[:args.test_n]
    return patches(images, labels, ids, 4350)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def count(model):
    return sum(p.numel() for p in model.parameters())


@torch.inference_mode()
def dense_accuracy(model, data):
    x, y = data
    logits = torch.cat([model(batch) for batch in x.split(BATCH)])
    return (logits.argmax(1) == y).double().mean().item()


def pretrain(args, train, val, seed):
    torch.manual_seed(seed)
    backbone = Backbone(SIDE, args.hidden)
    optimizer = torch.optim.AdamW(backbone.parameters(), lr=0.002)
    rng = torch.Generator().manual_seed(5000+seed)
    x, y = train
    history = []
    for epoch in range(args.dense_epochs):
        losses = []
        for ix in torch.randperm(len(x), generator=rng).split(BATCH):
            loss = F.cross_entropy(backbone(x[ix]), y[ix])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.detach().item())
        entry = {"epoch": epoch+1, "loss": mean(losses), "val_accuracy": dense_accuracy(backbone, val)}
        history.append(entry)
        print(f"dense seed={seed} {entry}", flush=True)
    return backbone, {"seed": seed, "parameters": count(backbone), "curve": history}


def open_backbone(args, seed):
    model = Backbone(SIDE, args.hidden)
    model.load_state_dict(torch.load(args.output / f"dense_{seed}.pt", weights_only=True))
    return model.eval().requires_grad_(False)


@torch.no_grad()
def encode(backbone, data):
    x, y = data
    cheap, heavy = [], []
    for batch in x.split(BATCH):
        region, blank = backbone.encode(batch)
        cheap.append(region)
        heavy.append(backbone.features(region.flatten(0, 1), backbone.region(blank)).reshape_as(region))
    return torch.cat(cheap), torch.cat(heavy), y


def train_router(backbone, mode, cache, epochs, seed, bounded, anchored):
    torch.manual_seed(6000+seed)
    router = Router(SIDE, mode, bounded=bounded, anchored=anchored)
    optimizer = torch.optim.AdamW(router.parameters(), lr=0.005)
    rng = torch.Generator().manual_seed(7000+seed)
    cheap, heavy, labels = cache
    history = []
    for _ in range(epochs):
        losses = []
        for i, ix in enumerate(torch.randperm(len(cheap), generator=rng).split(64)):
            x, h, y = cheap[ix], heavy[ix], labels[ix]
            target = BUDGETS[i % len(BUDGETS)]
            with torch.no_grad():
                scores = router.initial_scores(x)
                q = 1 - target * (0.65 if mode != "one" else 1)
                bias = torch.quantile(scores.flatten(), q) - (router.seed_margin if mode != "one" else 0)
            scores, gates = router.from_cache(backbone, x, h, bias)
            predicted_usage = (1 - (-12 * gates).exp()).mean()
            loss = F.cross_entropy(scores, y) + 4 * F.relu(predicted_usage-target).square()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in router.parameters())
            optimizer.step()
            losses.append(loss.detach().item())
        history.append(mean(losses))
    return router, history


@torch.inference_mode()
def calibrate(backbone, router, cache):
    cheap, heavy, labels = cache
    scores = router.initial_scores(cheap)
    quantiles = torch.linspace(0, 1, 121)
    candidates = torch.quantile(scores.flatten(), quantiles).tolist()
    candidates += [min(candidates)-0.5, max(candidates)+0.5]
    # Refine around each target using fresh validation support counts.
    def measure(threshold):
        logits, gates = router.from_cache(backbone, cheap, heavy, threshold)
        return {"threshold": threshold, "fraction": (gates > 0).double().mean().item(),
                "accuracy": (logits.argmax(1) == labels).double().mean().item()}
    candidates = sorted(set(candidates))
    rows = [measure(t) for t in candidates]
    for target in BUDGETS:
        brackets = [(a, b) for a, b in zip(rows[:-1], rows[1:])
                    if (a["fraction"]-target)*(b["fraction"]-target) < 0]
        extra = []
        for lo, hi in brackets:
            for _ in range(11):
                mid = measure((lo["threshold"]+hi["threshold"])*0.5)
                extra.append(mid)
                if (lo["fraction"]-target)*(mid["fraction"]-target) > 0:
                    lo = mid
                else:
                    hi = mid
        rows = sorted(rows+extra, key=lambda item: item["threshold"])
    selected = {}
    for target in BUDGETS:
        feasible = [r for r in rows if r["fraction"] <= target]
        if feasible:
            row = max(feasible, key=lambda r: (r["fraction"], r["accuracy"]))
        else:
            row = min(rows, key=lambda r: (r["fraction"], -r["accuracy"]))
        selected[str(target)] = {**row, "on_budget": bool(feasible)}
    return selected


@torch.inference_mode()
def audit_sparse(backbone, router, x, threshold):
    calls = []
    handle = backbone.region.register_forward_pre_hook(lambda _, values: calls.append(len(values[0])))
    cheap, blank = backbone.encode(x)
    blank_feature = backbone.region(blank)
    calls.clear()
    sparse, counts = router.execute(backbone, x, threshold, trace=True, blank_feature=blank_feature)
    executed_rows = sum(calls)
    handle.remove()
    dense, gates = router.from_cache(backbone, cheap, backbone.features(cheap.flatten(0, 1),
                                       blank_feature).reshape_as(cheap), threshold)
    expected = (gates > 0).sum(1)
    if (counts[:, -1].sum() != executed_rows or not torch.equal(counts[:, -1], expected)
            or not torch.allclose(sparse, dense, atol=1e-5, rtol=1e-5)):
        raise RuntimeError("Sparse execution differs from masked dense reference")
    return {"executed_rows": executed_rows, "full_rows": x.shape[0]*x.shape[1],
            "max_logit_error": (sparse-dense).abs().max().item(),
            "fractional_gate_share": ((gates > 0) & (gates < 1)).sum().item()/max(1, executed_rows)}


@torch.inference_mode()
def latency(execute, reference, x, batch):
    blocks = [x[i*batch:(i+1)*batch] for i in range(24)]
    for block in blocks[:4]:
        reference(block)
        execute(block)
    a, b = [], []
    for i, block in enumerate(blocks):
        functions = ((execute, a), (reference, b))
        for func, times in functions[::(-1 if i % 2 else 1)]:
            start = perf_counter()
            func(block)
            times.append((perf_counter()-start)*1000)
    return {"batch": batch, "sparse_ms": median(a), "dense_ms": median(b),
            "sparse_p95_ms": float(np.quantile(a, 0.95)), "dense_p95_ms": float(np.quantile(b, 0.95)),
            "paired_batches": len(blocks)}


@torch.inference_mode()
def benchmark(backbone, routers, configs, test, timing):
    x, y = test
    _, blank = backbone.encode(x[:1])
    blank_feature = backbone.region(blank)

    def dense(batch):
        return backbone.dense_execute(batch, blank_feature)

    expected_logits = torch.cat([dense(batch) for batch in x.split(BATCH)])
    result = {"dense_accuracy": (expected_logits.argmax(1) == y).double().mean().item(),
              "dense_backbone_parameters": count(backbone), "routes": {}}
    predictions = {}
    for mode, router in routers.items():
        result["routes"][mode] = {}
        for budget, row in configs[mode].items():
            threshold = row["threshold"]
            logits, counts = [], []
            rows_measured = []
            hook = backbone.region.register_forward_pre_hook(
                lambda _, values: rows_measured.append(len(values[0])))
            try:
                for batch in x.split(BATCH):
                    output, steps = router.execute(backbone, batch, threshold, True, blank_feature)
                    logits.append(output)
                    counts.append(steps)
            finally:
                hook.remove()
            pred = torch.cat(logits).argmax(1)
            predictions[mode, budget] = pred == y
            paths = torch.cat(counts)
            executed_rows = sum(rows_measured)
            if executed_rows != paths[:, -1].sum().item():
                raise RuntimeError("The counted and executed regions disagree on the full split")
            measures = {"accuracy": (pred == y).double().mean().item(),
                        "dense_agreement": (pred == expected_logits.argmax(1)).double().mean().item(),
                        "region_fraction": paths[:, -1].double().mean().item()/(SIDE*SIDE),
                        "executed_rows": executed_rows,
                        "validation_budget_feasible": row.get("on_budget", True),
                        "rows_by_round": paths.double().mean(0).tolist(),
                        "no_region": (paths[:, -1] == 0).double().mean().item(),
                        "p95_regions": torch.quantile(paths[:, -1].float(), .95).item(),
                        "frozen_region_audit": audit_sparse(backbone, router, x[:BATCH], threshold)}
            if timing:
                def sparse(batch):
                    return router.execute(backbone, batch, threshold, blank_feature=blank_feature)
                measures["timing"] = [latency(sparse, dense, x, b) for b in (1, BATCH)]
            result["routes"][mode][budget] = measures
            print(f"{mode} {budget}: accuracy={measures['accuracy']:.4f}, "
                  f"executed={measures['region_fraction']:.4f}", flush=True)
    result["paired"] = {}
    for budget in configs["adaptive"]:
        actual = predictions["adaptive", budget]
        result["paired"][budget] = {}
        for mode in ("one", "local"):
            control = predictions[mode, budget]
            result["paired"][budget][mode] = {
                "adaptive_only_correct": (actual & ~control).sum().item(),
                "control_only_correct": (~actual & control).sum().item(),
                "size": len(y),
            }
    return result


def main():
    p = argparse.ArgumentParser(description="Compare shared dense and sparse execution")
    p.add_argument("phase", choices=("dense", "route", "test"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train-n", type=int, default=6000)
    p.add_argument("--router-n", type=int, default=3000)
    p.add_argument("--val-n", type=int, default=1000)
    p.add_argument("--test-n", type=int, default=3000)
    p.add_argument("--dense-epochs", type=int, default=6)
    p.add_argument("--router-epochs", type=int, default=10)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--validation-only", action="store_true")
    p.add_argument("--bounded", action="store_true")
    p.add_argument("--anchored", action="store_true")
    args = p.parse_args()
    sizes = (args.train_n, args.router_n, args.val_n, args.test_n)
    if min(sizes) <= 0 or sum(sizes[:3]) > 60000 or args.test_n > 10000:
        p.error("Invalid dataset sizes")
    if args.anchored and not args.bounded:
        p.error("--anchored requires --bounded")
    if args.phase == "test" and not args.validation_only and args.test_n < BATCH*24:
        p.error("Test set must supply 24 full timing batches")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    settings = {"dense_epochs": args.dense_epochs, "router_epochs": args.router_epochs,
                "hidden": args.hidden, "sizes": sizes, "side": SIDE, "data_split_seed": 4201,
                "test_order_seed": 4250, "seeds": list(args.seeds), "threads": args.threads,
                "torch": str(torch.__version__), "system": platform.platform()}
    if args.bounded:
        settings["bounded_router"] = True
    if args.anchored:
        settings["anchored_router"] = True
    args.output.mkdir(parents=True, exist_ok=True)
    settings_path = args.output / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != json.loads(json.dumps(settings)):
        p.error("Use the original settings or a fresh output directory")
    save_json(settings_path, settings)
    if args.phase != "test" or args.validation_only:
        train, router_train, val = training_splits(args)
    if args.phase == "test":
        # Validate all routes and settings before opening the official test split.
        configs = {seed: json.loads((args.output / f"route_{seed}.json").read_text()) for seed in args.seeds}
        if not args.validation_only:
            test = test_split(args)
        else:
            test = val
    for seed in args.seeds:
        if args.phase == "dense":
            backbone, record = pretrain(args, train, val, seed)
            torch.save(backbone.state_dict(), args.output / f"dense_{seed}.pt")
            save_json(args.output / f"dense_{seed}.json", record)
        elif args.phase == "route":
            backbone = open_backbone(args, seed)
            train_data, cal_data = encode(backbone, router_train), encode(backbone, val)
            results = {}
            for mode in MODES:
                router, curve = train_router(backbone, mode, train_data, args.router_epochs,
                                             seed, args.bounded, args.anchored)
                calibration = calibrate(backbone, router, cal_data)
                audits = [audit_sparse(backbone, router, val[0][:BATCH], row["threshold"])
                          for row in calibration.values()]
                torch.save(router.state_dict(), args.output / f"{mode}_{seed}.pt")
                results[mode] = {"parameters": count(router), "curve": curve,
                                 "calibration": calibration, "val_audits": audits}
                print(seed, mode, calibration, flush=True)
            save_json(args.output / f"route_{seed}.json", results)
        else:
            backbone = open_backbone(args, seed)
            routers = {m: Router(SIDE, m, bounded=args.bounded, anchored=args.anchored).eval() for m in MODES}
            for mode, router in routers.items():
                router.load_state_dict(torch.load(args.output / f"{mode}_{seed}.pt", weights_only=True))
            config = {m: configs[seed][m]["calibration"] for m in MODES}
            result = benchmark(backbone, routers, config, test, not args.validation_only)
            filename = f"validation_{seed}.json" if args.validation_only else f"test_{seed}.json"
            save_json(args.output / filename, result)


if __name__ == "__main__":
    main()
