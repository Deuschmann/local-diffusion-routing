"""Frozen validation-only tuning -> five independent seeds -> sealed test matrix."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, stdev

import torch

from lrgb_peptides.peptide_data import sha256
from .data import CACHE, ROOT, Graphs, prepare_rwse
from .models import MODES, budget_config
from .runner import digest, environment, json_save, sources, verify_complete


def immutable(path, record):
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise RuntimeError(f"Registered configuration changed: {path}")
    else:
        json_save(path, record)


def register(args):
    manifest = json.loads((args.cache / "manifest.json").read_text())
    if {k: v["graphs"] for k, v in manifest["splits"].items()} != {"train": 10873, "val": 2331, "test": 2331}:
        raise RuntimeError("Unexpected official split sizes")
    train = Graphs(args.cache, "train", manifest, use_rwse=False)
    models = {}
    for task in args.tasks:
        for mode in args.models:
            config, count = budget_config(mode, train.node_width, train.bond_width,
                                           10 if task == "func" else 11,
                                           steps=8, dropout=0.1,
                                           readout="size_scaled" if task == "struct" else "mean")
            models[f"{task}/{mode}"] = {"config": config, "parameters": count}
    protocol = {"version": 1, "tasks": args.tasks, "models": models,
                "seeds": [0, 1, 2, 3, 4], "tuning_seed": 42,
                "learning_rates": [0.0003, 0.001, 0.003], "epochs": args.epochs,
                "warmup": 5, "batch_size": 128, "microbatch": args.microbatch,
                "memory_fraction": args.memory_fraction,
                "weight_decay": 0.0001, "clip_grad": 5., "threads": 2,
                "cache": str(args.cache.resolve()), "manifest_sha256": sha256(args.cache / "manifest.json"),
                "encoding_metadata_sha256": {f"{split}_rwse20.json": sha256(args.cache / f"{split}_rwse20.json")
                                              for split in ("train", "val")},
                "source_sha256": sources(), "environment": environment(),
                "validation": "full official split; no test-based selection",
                "precision": "float32, TF32 disabled, deterministic algorithms required",
                "selection": "best validation epoch; learning rate by tuning seed 42 only",
                "test_policy": "all final runs complete and sealed before any test inference",
                "pilot_only": args.stage == "pilot"}
    immutable(args.output / "protocol.json", protocol)
    seen = set(manifest["splits"]["train"]["fingerprints"])
    audit = {"split_sizes": {s: v["graphs"] for s, v in manifest["splits"].items()},
             "validation_exact_train_matches": sum(fp in seen for fp in manifest["splits"]["val"]["fingerprints"]),
             "primary_validation_graphs": len(manifest["splits"]["val"]["fingerprints"]),
             "note": "Fingerprints detect tensor-identical graphs, not all graph isomorphisms."}
    immutable(args.output / "data_audit.json", audit)
    return protocol


def job_for(protocol, task, mode, seed, lr, phase):
    keys = ("epochs", "warmup", "batch_size", "microbatch", "weight_decay", "clip_grad", "threads",
            "cache", "manifest_sha256", "source_sha256", "environment", "memory_fraction", "encoding_metadata_sha256")
    job = {k: protocol[k] for k in keys}
    job.update(task=task, model=protocol["models"][f"{task}/{mode}"]["config"],
               seed=seed, lr=lr, phase=phase, protocol_sha256=digest(protocol))
    return job


def save_job(root, job):
    path = root / job["phase"] / job["task"] / job["model"]["mode"] / f"lr_{job['lr']:g}_seed_{job['seed']}"
    immutable(path / "job.json", job)
    return path


def execute(paths, gpus, phase="train", seal=None, min_free_mib=4096):
    pending = []
    for path in paths:
        complete = path / ("complete.json" if phase == "train" else "test.json")
        if complete.exists():
            verify_complete(path, json.loads((path / "job.json").read_text()))
            if phase == "train":
                continue
        pending.append(path)
    running = {}
    failure = None
    try:
        while pending or running:
            for gpu, (process, log, path) in list(running.items()):
                code = process.poll()
                if code is not None:
                    log.close()
                    del running[gpu]
                    if code:
                        failure = f"{phase} failed ({code}): {path}; inspect {phase}.log"
                    else:
                        print(f"DONE {phase} GPU {gpu} {path}", flush=True)
            if failure and not running:
                raise RuntimeError(failure)
            if not failure:
                for gpu in gpus:
                    if not pending or gpu in running:
                        continue
                    # Admit shared use only with measured memory headroom.
                    memory = subprocess.check_output([
                        "nvidia-smi", f"--id={gpu}", "--query-gpu=memory.free", "--format=csv,noheader,nounits"
                    ], text=True).strip()
                    if int(memory) < min_free_mib:
                        continue
                    path = pending.pop(0)
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1",
                               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
                    command = [sys.executable, "-m", "scale500.runner", phase,
                               "--run", str(path), "--device", "cuda:0"]
                    if seal:
                        command += ["--seal", str(seal)]
                    log = (path / f"{phase}.log").open("a")
                    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                    running[gpu] = process, log, path
                    print(f"START {phase} GPU {gpu} PID {process.pid} {path}", flush=True)
            if pending or running:
                time.sleep(5)
    finally:
        # Only terminate subprocesses owned by this invocation if interrupted.
        for process, log, _ in running.values():
            process.terminate()
            process.wait()
            log.close()


def summarize(root, paths, protocol):
    groups = {}
    for path in paths:
        job = json.loads((path / "job.json").read_text())
        result = json.loads((path / "test.json").read_text())
        lock = verify_complete(path, job)
        key = f"{job['task']}/{job['model']['mode']}"
        groups.setdefault(key, []).append({"seed": job["seed"], "test": result["official_test"],
                                           "test_without_exact_seen": result["test_without_exact_seen"],
                                           "parameters": lock["parameters"],
                                           "seconds": sum(r["seconds"] for r in lock["history"]),
                                           "peak_memory_bytes": lock["peak_memory_bytes"],
                                           "best_epoch": lock["best"]["epoch"], "lr": job["lr"]})
    for key, rows in groups.items():
        rows.sort(key=lambda r: r["seed"])
        if [r["seed"] for r in rows] != protocol["seeds"]:
            raise RuntimeError(f"Missing or duplicated seed: {key}")
    summary = {}
    for key, rows in groups.items():
        values = [r["test"] for r in rows]
        avg, sd = mean(values), stdev(values)
        half = 2.7764451052*sd/(len(values)**0.5)
        summary[key] = {"mean": avg, "sample_std": sd, "t95_mean_interval": [avg-half, avg+half], "runs": rows}
    paired = {}
    for task in protocol["tasks"]:
        reference = groups.get(f"{task}/sender_rwse")
        if reference is None:
            continue
        for name in ("gine", "gatedgcn", "gps"):
            baseline = groups.get(f"{task}/{name}")
            if baseline is None:
                continue
            direction = 1 if task == "func" else -1
            differences = [direction*(a["test"]-b["test"]) for a, b in zip(reference, baseline)]
            sd, avg = stdev(differences), mean(differences)
            half = 2.7764451052*sd/(len(differences)**0.5)
            paired[f"{task}/sender_rwse_minus_{name}"] = {
                "positive_favors_sender": True, "seed_differences": differences,
                "mean": avg, "sample_std": sd, "t95_interval": [avg-half, avg+half]}
    json_save(root / "summary.json", {"status": "complete", "results": summary, "paired": paired,
                                      "uncertainty": "Across initialization seeds on one fixed split; intervals are not multiplicity-adjusted.",
                                      "protocol_sha256": digest(protocol)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["pilot", "full"], default="full")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--gpus", nargs="+", type=int, default=[1, 3, 5, 7])
    parser.add_argument("--tasks", nargs="+", choices=["func", "struct"], default=["func", "struct"])
    parser.add_argument("--models", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--microbatch", type=int, default=16)
    parser.add_argument("--memory-fraction", type=float, default=0.16)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if (args.epochs < 1 or args.microbatch < 1 or len(set(args.gpus)) != len(args.gpus)
            or not 0 < args.memory_fraction <= 0.5):
        parser.error("Invalid epochs, microbatch or duplicate GPU")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "suite.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol = register(args)
        if args.stage == "pilot":
            jobs = [save_job(args.output, job_for(protocol, task, mode, 42, 0.001, "pilot"))
                    for task in args.tasks for mode in args.models]
            execute(jobs, args.gpus)
            json_save(args.output / "pilot_complete.json", {"runs": [str(p) for p in jobs],
                                                            "test_evaluated": False})
            return
        tune = [save_job(args.output, job_for(protocol, task, mode, 42, lr, "tune"))
                for task in args.tasks for mode in args.models for lr in protocol["learning_rates"]]
        execute(tune, args.gpus)
        chosen = {}
        for task in args.tasks:
            for mode in args.models:
                trials = []
                for path in tune:
                    job = json.loads((path / "job.json").read_text())
                    if job["task"] == task and job["model"]["mode"] == mode:
                        record = verify_complete(path, job)
                        trials.append({"lr": job["lr"], "validation": record["best"]["validation"],
                                       "complete_sha256": sha256(path / "complete.json")})
                best = sorted(trials, key=lambda r: ((-1 if task == "func" else 1)*r["validation"], r["lr"]))[0]
                chosen[f"{task}/{mode}"] = {"lr": best["lr"], "trials": trials}
        immutable(args.output / "selection.json", chosen)
        final = [save_job(args.output, job_for(protocol, task, mode, seed,
                                              chosen[f"{task}/{mode}"]["lr"], "final"))
                 for task in args.tasks for mode in args.models for seed in protocol["seeds"]]
        execute(final, args.gpus)
        for path in final:
            verify_complete(path, json.loads((path / "job.json").read_text()))
        seal = args.output / "test_seal.json"
        immutable(seal, {"protocol_sha256": digest(protocol), "selection_sha256": sha256(args.output / "selection.json"),
                         "runs": {str(p): sha256(p / "complete.json") for p in final}})
        prepare_rwse(args.cache, "test", workers=4)
        execute(final, args.gpus, phase="test", seal=seal)
        summarize(args.output, final, protocol)


if __name__ == "__main__":
    main()
