"""Run matched diffusion and GINE on both official LRGB Peptides tasks."""

import argparse
import json
import math
import os
import platform
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch
import torch_geometric
from torch.nn import functional as F

from peptide_data import Dataset, SIZES, TASKS, sha256
from peptide_models import MODES, QUERY_WIDTH, REACTION_WIDTH, WIDTH, PeptideModel


SEEDS = (0, 1, 2)


def atomic_save(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    tmp.replace(path)


def objective(task, logits, targets):
    if task == "func":
        return F.binary_cross_entropy_with_logits(logits, targets)
    return F.l1_loss(logits, targets)


def macro_ap(y, scores):
    aps = []
    for target, score in zip(y.T, scores.T):
        order = score.argsort(descending=True, stable=True)
        s, t = score[order], target[order].double()
        positives = t.sum()
        if positives == 0 or positives == len(t):
            continue
        last_of_ties = torch.cat((s[1:] != s[:-1], torch.tensor([True])))
        at = torch.where(last_of_ties)[0]
        hits = t.cumsum(0)[at]
        new_hits = torch.diff(hits, prepend=hits.new_zeros(1))
        aps.append(float((new_hits*(hits/(at+1))).sum()/positives))
    if len(aps) != y.shape[1]:
        raise RuntimeError("An official evaluation label has no positive or negative example")
    return mean(aps)


def report_metric(task, y, scores):
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite output")
    return macro_ap(y, scores) if task == "func" else float(F.l1_loss(scores, y))


def make_model(mode, data, task, steps):
    return PeptideModel(mode, data.node_width, data.bond_width, TASKS[task][1], steps)


def execution_device(value):
    try:
        device = torch.device(value)
    except (RuntimeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if device.type not in ("cpu", "cuda"):
        raise argparse.ArgumentTypeError("use cpu, cuda, or cuda:N")
    if device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if not torch.cuda.is_available():
            raise argparse.ArgumentTypeError("CUDA is unavailable in this PyTorch environment")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise argparse.ArgumentTypeError(f"CUDA device {device.index} is unavailable")
    return device


def batch_to(batch, device):
    return tuple(value.to(device) for value in batch)


@torch.inference_mode()
def evaluate(model, batches, task, **kwargs):
    model.eval()
    outputs, targets = [], []
    device = next(model.parameters()).device
    for batch in batches:
        outputs.append(model(batch_to(batch, device), **kwargs).cpu())
        targets.append(batch[-1].cpu())
    y = torch.cat(targets)
    scores = torch.cat(outputs)
    return report_metric(task, y, scores), y, scores


def state_settings(args, cache):
    root = Path(__file__).parent
    return {
        "seeds": args.seeds, "epochs": args.epochs, "steps": args.steps, "threads": args.threads,
        "node_batch_limit": args.max_nodes, "width": WIDTH, "query_width": QUERY_WIDTH,
        "reaction_hidden": REACTION_WIDTH, "adamw_lr": args.lr, "weight_decay": 0.0001,
        "torch": str(torch.__version__), "pyg": torch_geometric.__version__, "platform": platform.platform(),
        "dataset": sha256(cache/"manifest.json"),
        "code": {name: sha256(root/name) for name in ("peptide_data.py", "peptide_models.py", "train_peptides.py")},
    }


def measure_step(task, model, batch, opt):
    t0 = perf_counter()
    opt.zero_grad(set_to_none=True)
    batch = batch_to(batch, next(model.parameters()).device)
    loss = objective(task, model(batch), batch[-1])
    if not torch.isfinite(loss):
        raise ValueError("Non-finite training loss")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()), float(grad_norm), perf_counter()-t0


def smoke(args, train, val):
    # Known equal-score case: two thresholds, each at 1/2 precision.
    y = torch.tensor([[1.], [0.], [1.], [0.]])
    assert abs(macro_ap(y, torch.tensor([[0.], [0.], [1.], [1.]])) - 0.5) < 1e-12
    b = train.batch(list(range(24)), "struct")
    torch.manual_seed(0)
    dynamic = make_model("dynamic", train, "struct", args.steps).eval()
    fixed = make_model("fixed", train, "struct", args.steps).eval()
    fixed.load_state_dict(dynamic.state_dict())
    with torch.inference_mode():
        torch.testing.assert_close(dynamic(b, freeze_scores=True), fixed(b), atol=0, rtol=0)
    rng = torch.Generator().manual_seed(81203)
    order = torch.randperm(len(train), generator=rng).tolist()
    for threads in (2, 4, 6, 8):
        torch.set_num_threads(threads)
        count_batch = 0
        nodes = 0
        for seq in train.batches(order, "func", args.max_nodes):
            count_batch += 1
            nodes += seq[0].size(0)
            if count_batch == 4:
                break
        for mode in MODES:
            torch.manual_seed(0)
            model = make_model(mode, train, "func", args.steps)
            assert sum(p.numel() for p in model.parameters()) == sum(
                p.numel() for p in make_model("dynamic", train, "func", args.steps).parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
            times = []
            for i, batch in enumerate(train.batches(order, "func", args.max_nodes)):
                _, _, timing = measure_step("func", model, batch, opt)
                times.append(timing)
                if i == 4:
                    break
            print(f"SMOKE threads={threads} mode={mode} median_training_step={median(times[1:]):.3f}s "
                  f"throughput_estimate={nodes/sum(times[1:]):.0f} nodes/s", flush=True)
    torch.set_num_threads(args.threads)
    for task in TASKS:
        net = make_model("dynamic", train, task, args.steps)
        batch = val.batch(list(range(64)), task)
        logits = net(batch)
        if logits.shape != batch[-1].shape or not torch.isfinite(objective(task, logits, batch[-1])):
            raise RuntimeError(f"Failed objective smoke test for {task}")
        print(f"SMOKE objective shape: {task}={tuple(logits.shape)}", flush=True)


def train_models(args, train, val, settings):
    ledger = args.run/"training.json"
    if ledger.exists():
        if not args.resume:
            raise RuntimeError("Use --resume or a fresh output directory")
        record = json.loads(ledger.read_text())
        if record["settings"] != settings:
            raise RuntimeError("Recorded training settings changed")
    else:
        record = {"settings": settings, "runs": []}
    done = set()
    for row in record["runs"]:
        if sha256(args.run/row["checkpoint"]) != row["sha256"]:
            raise RuntimeError("Recorded checkpoint changed")
        done.add((row["seed"], row["task"], row["mode"]))
    eval_data = {task: list(val.batches(range(len(val)), task, args.max_nodes)) for task in TASKS}
    for seed in args.seeds:
        if args.only_seed is not None and seed != args.only_seed:
            continue
        for task in TASKS:
            for mode in MODES:
                if (seed, task, mode) in done:
                    continue
                torch.manual_seed(seed)
                model = make_model(mode, train, task, args.steps)
                params = sum(p.numel() for p in model.parameters())
                rng = torch.Generator().manual_seed(seed+87231)
                opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0001)
                filename = f"{task}_{mode}_{seed}.pt"
                best_key = -math.inf
                best_epoch = 0
                history = []
                print(f"START seed={seed} task={task} mode={mode} params={params}", flush=True)
                for epoch in range(1, args.epochs+1):
                    started = perf_counter()
                    model.train()
                    order = torch.randperm(len(train), generator=rng).tolist()
                    losses = []
                    for batch in train.batches(order, task, args.max_nodes):
                        loss, _, _ = measure_step(task, model, batch, opt)
                        losses.append(loss)
                    v, _, _ = evaluate(model, eval_data[task], task)
                    value = v if task == "func" else -v
                    if value > best_key:
                        best_key, best_epoch = value, epoch
                        torch.save(model.state_dict(), args.run/filename)
                    elapsed = perf_counter()-started
                    history.append({"epoch": epoch, "train_loss": mean(losses), "validation": v,
                                    "seconds": elapsed, "batches": len(losses)})
                    print(f"{seed}/{task}/{mode} e{epoch:02d} val={v:.5f} time={elapsed:.1f}s", flush=True)
                record["runs"].append({"seed": seed, "task": task, "mode": mode,
                                       "parameters": params, "best_epoch": best_epoch,
                                       "validation": best_key if task == "func" else -best_key,
                                       "checkpoint": filename, "sha256": sha256(args.run/filename),
                                       "history": history})
                atomic_save(ledger, record)


def test_models(args, settings, train, cache, manifest):
    locked = json.loads((args.run/"training.json").read_text())
    wanted = {(seed, task, mode) for seed in args.seeds for task in TASKS for mode in MODES}
    if (locked["settings"] != settings
            or {(v["seed"], v["task"], v["mode"]) for v in locked["runs"]} != wanted):
        raise RuntimeError("The requested training matrix and checkpoint lock are incomplete")
    for row in locked["runs"]:
        if sha256(args.run/row["checkpoint"]) != row["sha256"]:
            raise RuntimeError("A selected checkpoint changed")
    test = Dataset(cache, "test", manifest)
    seen = set(manifest["splits"]["train"]["fingerprints"]) | set(manifest["splits"]["val"]["fingerprints"])
    disjoint = torch.tensor([fp not in seen for fp in manifest["splits"]["test"]["fingerprints"]])
    output = {"settings": settings, "official_test_graphs": len(test), "test_without_exact_seen": int(disjoint.sum()),
              "runs": []}
    for row in locked["runs"]:
        seed, task, mode = (row[k] for k in ("seed", "task", "mode"))
        model = make_model(mode, train, task, args.steps)
        model.load_state_dict(torch.load(args.run/row["checkpoint"], weights_only=True))
        batches = list(test.batches(range(len(test)), task, args.max_nodes))
        value, y, pred = evaluate(model, batches, task)
        detail = {k: row[k] for k in ("seed","task","mode","parameters","best_epoch","validation")}
        detail.update(official_test=value, test_without_exact_seen=report_metric(task, y[disjoint], pred[disjoint]))
        if mode == "dynamic":
            frozen, _, _ = evaluate(model, batches, task, freeze_scores=True)
            detail["same_weight_freeze_scores"] = frozen
        output["runs"].append(detail)
        atomic_save(args.run/"test.json", output)
        print(f"TEST {seed}/{task}/{mode} score={value:.5f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "train", "test"))
    parser.add_argument("--cache", type=Path, default=Path("data/packed_official"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--max-nodes", type=int, default=24000)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--only-seed", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.threads, args.epochs, args.steps, args.max_nodes) < 1:
        parser.error("Positive run sizes are required")
    if args.only_seed is not None and (args.phase != "train" or args.only_seed not in args.seeds):
        parser.error("--only-seed selects one registered seed during training")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    args.run.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.cache/"manifest.json").read_text())
    assert {name: row["graphs"] for name, row in manifest["splits"].items()} == SIZES
    train = Dataset(args.cache, "train", manifest)
    settings = state_settings(args, args.cache)
    if args.phase == "test":
        test_models(args, settings, train, args.cache, manifest)
    else:
        val = Dataset(args.cache, "val", manifest)
        if args.phase == "smoke":
            smoke(args, train, val)
        else:
            train_models(args, train, val, settings)


if __name__ == "__main__":
    main()
