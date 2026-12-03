"""One resumable run. Training never opens the test tensors."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import scipy
import sklearn
import torch
import torch_geometric
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from lrgb_peptides.peptide_data import sha256
from .data import CACHE, Graphs, ROOT
from .models import Model, parameter_count


def json_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n")
    tmp.replace(path)


def tensor_save(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def sources():
    paths = [ROOT / "scale500" / f"{name}.py" for name in ("models", "data", "runner", "suite")]
    paths += [ROOT / "lrgb_peptides/peptide_data.py"]
    return {str(p.relative_to(ROOT)): sha256(p) for p in paths}


def environment():
    return {"torch": str(torch.__version__), "pyg": torch_geometric.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "python": platform.python_version(),
            "cuda": torch.version.cuda}


def initialize(seed, threads=2):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def move(batch, device):
    return tuple(x.to(device) for x in batch)


def metric(task, y, prediction):
    if not torch.isfinite(prediction).all():
        raise RuntimeError("Nonfinite predictions")
    if task == "struct":
        return float((prediction.double()-y.double()).abs().mean())
    return float(average_precision_score(y.numpy(), prediction.numpy(), average="macro"))


@torch.inference_mode()
def evaluate(model, data, task, device, microbatch, ids=None):
    model.eval()
    ids = list(range(len(data))) if ids is None else ids
    predictions, labels = [], []
    for start in range(0, len(ids), microbatch):
        batch = move(data.batch(ids[start:start+microbatch], task), device)
        predictions.append(model(batch).cpu())
        labels.append(batch[6].cpu())
    y, prediction = torch.cat(labels), torch.cat(predictions)
    return metric(task, y, prediction), y, prediction


def verify_job(job):
    if job["source_sha256"] != sources():
        raise RuntimeError("Source changed since experiment registration")
    if job["environment"] != environment():
        raise RuntimeError("Python/package environment changed")
    cache = Path(job["cache"])
    if sha256(cache / "manifest.json") != job["manifest_sha256"]:
        raise RuntimeError("Data manifest changed")
    for name, expected in job["encoding_metadata_sha256"].items():
        if sha256(cache / name) != expected:
            raise RuntimeError("Registered structural encoding changed")
    return json.loads((cache / "manifest.json").read_text())


def verify_complete(run, job):
    lock = json.loads((run / "complete.json").read_text())
    if lock["job_sha256"] != digest(job) or lock["best_sha256"] != sha256(run / "best.pt"):
        raise RuntimeError(f"Run lock changed: {run}")
    if len(lock["history"]) != job["epochs"]:
        raise RuntimeError("Incomplete training history")
    choose = max if job["task"] == "func" else min
    best_score = choose(row["validation"] for row in lock["history"])
    if lock["best"]["validation"] != best_score:
        raise RuntimeError("Checkpoint was not chosen by validation")
    if lock["parameters"] > 500000 or lock["parameters"] < 475000:
        raise RuntimeError("Parameter budget violation")
    return lock


def train(job, run, device):
    manifest = verify_job(job)
    if (run / "complete.json").exists():
        verify_complete(run, job)
        return
    initialize(job["seed"], job["threads"])
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(job.get("memory_fraction", 0.16), device)
    model = Model(**job["model"]).to(device)
    cache = Path(job["cache"])
    train_data = Graphs(cache, "train", manifest, model.use_rwse)
    val_data = Graphs(cache, "val", manifest, model.use_rwse)
    optimizer = torch.optim.AdamW(model.parameters(), lr=job["lr"], weight_decay=job["weight_decay"])
    state_path = run / "latest.pt"
    state = {"job_sha256": digest(job), "history": [], "best": None}
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state["job_sha256"] != digest(job):
            raise RuntimeError("Resume job changed")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
    n = len(train_data)
    batch_size, micro = job["batch_size"], job["microbatch"]
    count = parameter_count(model)
    print(f"START {run.name} {job['task']} {job['model']['mode']} seed={job['seed']} params={count}", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(len(state["history"]), job["epochs"]):
        start = time.perf_counter()
        warmup = min(job["warmup"], job["epochs"])
        if epoch < warmup:
            factor = (epoch+1)/warmup
        else:
            progress = (epoch-warmup)/max(1, job["epochs"]-warmup-1)
            factor = 0.01 + 0.99*(1+math.cos(math.pi*progress))/2
        lr = job["lr"]*factor
        for group in optimizer.param_groups:
            group["lr"] = lr
        order = torch.randperm(n, generator=torch.Generator().manual_seed(job["seed"]*100000+epoch)).tolist()
        model.train()
        total_loss, updates = 0., 0
        for start_id in range(0, n, batch_size):
            ids = order[start_id:start_id+batch_size]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(ids), micro):
                subset = ids[offset:offset+micro]
                batch = move(train_data.batch(subset, job["task"]), device)
                predicted = model(batch)
                loss = (F.binary_cross_entropy_with_logits(predicted, batch[6]) if job["task"] == "func"
                        else F.l1_loss(predicted, batch[6]))
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                (loss * len(subset)/len(ids)).backward()
                total_loss += float(loss.detach())*len(subset)
            torch.nn.utils.clip_grad_norm_(model.parameters(), job["clip_grad"], error_if_nonfinite=True)
            optimizer.step()
            updates += 1
        validation, _, _ = evaluate(model, val_data, job["task"], device, micro)
        key = validation if job["task"] == "func" else -validation
        if state["best"] is None or key > state["best"]["key"]:
            state["best"] = {"epoch": epoch+1, "validation": validation, "key": key}
            tensor_save(run / "best.pt", {"model": model.state_dict(), "job_sha256": digest(job),
                                            "selection": state["best"]})
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        row = {"epoch": epoch+1, "train_loss": total_loss/n, "validation": validation,
               "lr": lr, "updates": updates, "seconds": time.perf_counter()-start}
        state["history"].append(row)
        state.update(model=model.state_dict(), optimizer=optimizer.state_dict(),
                     torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                     numpy_rng=np.random.get_state(),
                     cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        tensor_save(state_path, state)
        json_save(run / "progress.json", {"epoch": epoch+1, "epochs": job["epochs"],
                                           "best": state["best"], "last": row})
        print(json.dumps(row), flush=True)
    record = {"job_sha256": digest(job), "parameters": count, "best": state["best"],
              "history": state["history"], "best_sha256": sha256(run / "best.pt"),
              "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
              "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
    json_save(run / "complete.json", record)


def test(job, run, device, seal):
    manifest = verify_job(job)
    # Verify the complete frozen matrix before any test file is opened.
    frozen = json.loads(seal.read_text())
    if str(run.resolve()) not in frozen["runs"]:
        raise RuntimeError("Run absent from final matrix")
    for path, expected in frozen["runs"].items():
        if sha256(Path(path) / "complete.json") != expected:
            raise RuntimeError(f"Matrix lock changed: {path}")
        other_job = json.loads((Path(path) / "job.json").read_text())
        verify_complete(Path(path), other_job)
    if job["phase"] != "final":
        raise RuntimeError("Pilot/tuning runs cannot evaluate test")
    record = verify_complete(run, job)
    result_path = run / "test.json"
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result["seal_sha256"] != sha256(seal) or result["best_sha256"] != record["best_sha256"]:
            raise RuntimeError("Test result provenance changed")
        return
    initialize(job["seed"], job["threads"])
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(job.get("memory_fraction", 0.16), device)
    model = Model(**job["model"]).to(device)
    checkpoint = torch.load(run / "best.pt", map_location=device, weights_only=True)
    if checkpoint["job_sha256"] != digest(job) or checkpoint["selection"] != record["best"]:
        raise RuntimeError("Best checkpoint metadata changed")
    model.load_state_dict(checkpoint["model"])
    data = Graphs(Path(job["cache"]), "test", manifest, model.use_rwse)
    score, y, prediction = evaluate(model, data, job["task"], device, job["microbatch"])
    seen = set(manifest["splits"]["train"]["fingerprints"]) | set(manifest["splits"]["val"]["fingerprints"])
    clean = [i for i, fp in enumerate(manifest["splits"]["test"]["fingerprints"]) if fp not in seen]
    tensor_save(run / "predictions.pt", {"y": y, "prediction": prediction,
                                          "test_ids": list(range(len(data)))})
    json_save(result_path, {"official_test": score, "test_without_exact_seen": metric(job["task"], y[clean], prediction[clean]),
                           "graphs": len(data), "disjoint_graphs": len(clean), "selection": record["best"],
                           "best_sha256": record["best_sha256"], "seal_sha256": sha256(seal),
                           "predictions_sha256": sha256(run / "predictions.pt")})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["train", "test"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seal", type=Path)
    args = parser.parse_args()
    job = json.loads((args.run / "job.json").read_text())
    with (args.run / "process.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.phase == "train":
            train(job, args.run, torch.device(args.device))
        else:
            if args.seal is None:
                parser.error("Test requires a sealed complete final matrix")
            test(job, args.run, torch.device(args.device), args.seal)


if __name__ == "__main__":
    main()
