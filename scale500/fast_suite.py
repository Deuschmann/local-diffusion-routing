"""Amended protocol: equal 80-epoch LR search, larger batches, groupwise tests.

Keeps the original training implementation and five fresh 250-epoch seeds.
Original microbatch-16 trials remain historical and are not mixed into selection.
"""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .data import CACHE, ROOT, prepare_rwse
from .runner import digest, environment, json_save, sha256, sources, verify_complete
from .suite import execute, immutable, job_for, save_job, summarize


def protocol_for(old, output, microbatch, tuning_epochs):
    original = json.loads((old / "protocol.json").read_text())
    if original["environment"] != environment() or original["source_sha256"] != sources():
        raise RuntimeError("Original model/training implementation changed")
    protocol = dict(original)
    protocol.update(version=2, epochs=250, tuning_epochs=tuning_epochs,
                    microbatch=microbatch, memory_fraction=0.5,
                    amended_from=str(old), amended_protocol_sha256=sha256(old / "protocol.json"),
                    orchestrator_sha256=sha256(Path(__file__)),
                    selection=f"equal {tuning_epochs}-epoch LR search, seed 42; old microbatch-16 trials excluded",
                    test_policy="all LR choices frozen first; each task/model five-seed group locked before its test",
                    reason="User requested faster completion; larger microbatches and shorter equal tuning budget",
                    pilot_only=False)
    immutable(output / "protocol.json", protocol)
    return protocol


def group_paths(paths):
    groups = {}
    for path in paths:
        job = json.loads((path / "job.json").read_text())
        groups.setdefault(f"{job['task']}/{job['model']['mode']}", []).append(path)
    return groups


def seal_group(root, key, paths, protocol):
    jobs = [json.loads((p / "job.json").read_text()) for p in paths]
    if sorted(j["seed"] for j in jobs) != protocol["seeds"]:
        raise RuntimeError("Group lacks five distinct registered seeds")
    if any(j["phase"] != "final" or j["protocol_sha256"] != digest(protocol) for j in jobs):
        raise RuntimeError("Group job protocol mismatch")
    for path, job in zip(paths, jobs):
        verify_complete(path, job)
    seal = root / "groups" / key / "test_seal.json"
    immutable(seal, {"protocol_sha256": digest(protocol), "group": key,
                     "selection_sha256": sha256(root / "selection.json"),
                     "runs": {str(p): sha256(p / "complete.json") for p in paths}})
    return seal


def run_final(root, paths, protocol, gpus):
    groups = group_paths(paths)
    pending = [("train", p, None) for p in paths if not (p / "complete.json").exists()]
    sealed, reported, running = {}, set(), {}
    expected_selection = sha256(root / "selection.json")
    try:
        while True:
            if sha256(root / "selection.json") != expected_selection:
                raise RuntimeError("Selections changed after final experiment started")
            for gpu, (process, log, phase, path) in list(running.items()):
                result = process.poll()
                if result is not None:
                    log.close()
                    del running[gpu]
                    if result:
                        raise RuntimeError(f"{phase} failed ({result}): {path}; inspect {phase}.log")
                    print(f"DONE {phase} GPU {gpu} {path}", flush=True)
            for key, members in groups.items():
                busy = {v[3] for v in running.values() if v[2] == "train"}
                if (key not in sealed and not any(p in busy for p in members)
                        and all((p / "complete.json").exists() for p in members)):
                    seal = seal_group(root, key, members, protocol)
                    sealed[key] = seal
                    # Priority to delivering the group's five-seed test results.
                    pending[:0] = [("test", p, seal) for p in members if not (p / "test.json").exists()]
                if key in sealed and key not in reported and all((p / "test.json").exists() for p in members):
                    destination = root / "groups" / key
                    summarize(destination, members, protocol)
                    render_group(destination, key)
                    reported.add(key)
                    print(f"GROUP TEST COMPLETE {key}: {destination / 'REPORT.md'}", flush=True)
            json_save(root / "progress.json", {"status": "running", "stage": "five_seed_training_and_group_tests",
                                               "training_complete": sum((p / "complete.json").exists() for p in paths),
                                               "training_total": len(paths), "tested_groups": sorted(reported),
                                               "active": [{"gpu": g, "phase": v[2], "run": str(v[3])} for g, v in running.items()]})
            if not pending and not running:
                if len(reported) != len(groups):
                    raise RuntimeError("Queue empty but test groups incomplete")
                break
            for gpu in gpus:
                if gpu in running or not pending:
                    continue
                free = int(subprocess.check_output(["nvidia-smi", f"--id={gpu}",
                                                    "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip())
                if free < 10240:
                    continue
                phase, path, seal = pending.pop(0)
                command = [sys.executable, "-m", "scale500.runner", phase, "--run", str(path), "--device", "cuda:0"]
                if seal is not None:
                    command += ["--seal", str(seal)]
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2",
                           OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1", CUBLAS_WORKSPACE_CONFIG=":4096:8")
                log = (path / f"{phase}.log").open("a")
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                running[gpu] = process, log, phase, path
                print(f"START {phase} GPU {gpu} PID {process.pid} {path}", flush=True)
            time.sleep(3)
    finally:
        for process, log, _, _ in running.values():
            process.terminate()
            process.wait()
            log.close()
    combined = {"protocol_sha256": digest(protocol), "selection_sha256": expected_selection,
                "runs": {str(p): sha256(p / "complete.json") for p in paths},
                "per_run_seal": {str(p): str(sealed[key]) for key, members in groups.items() for p in members}}
    immutable(root / "test_seal.json", combined)
    summarize(root, paths, protocol)
    from .report import write_report
    write_report(root)


def render_group(destination, key):
    summary = json.loads((destination / "summary.json").read_text())["results"][key]
    lines = [f"# {key}：五种子测试结果", "", "以下为官方测试集成绩；各检查点只由验证集选定。", "",
             f"均值 ± 样本标准差：**{summary['mean']:.5f} ± {summary['sample_std']:.5f}**", "",
             "| seed | 官方测试 | 去精确重复测试 | 最佳 epoch | 参数量 |", "|---|---:|---:|---:|---:|"]
    for r in summary["runs"]:
        lines.append(f"| {r['seed']} | {r['test']:.5f} | {r['test_without_exact_seen']:.5f} | {r['best_epoch']} | {r['parameters']} |")
    lines += ["", "这是已完成的一组结果；其他模型未完成时不能据此宣称全面胜出。当前协议使用等预算短程学习率搜索，正式训练五种子各 250 轮。"]
    (destination / "REPORT.md").write_text("\n".join(lines)+"\n")


def run(args):
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = {"pid": os.getpid(), "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
                 "gpus": args.gpus, "stage": "short_validation_tuning"}
        json_save(root / "campaign_status.json", state)
        try:
            protocol = protocol_for(args.previous.resolve(), root, args.microbatch, args.tuning_epochs)
            tune = []
            for key in protocol["models"]:
                task, mode = key.split("/")
                for lr in protocol["learning_rates"]:
                    job = job_for(protocol, task, mode, 42, lr, "tune")
                    job["epochs"] = protocol["tuning_epochs"]
                    tune.append(save_job(root, job))
            execute(tune, args.gpus, min_free_mib=10240)
            chosen = {}
            for key in protocol["models"]:
                task, mode = key.split("/")
                trials = []
                for path in tune:
                    job = json.loads((path / "job.json").read_text())
                    if (job["task"], job["model"]["mode"]) != (task, mode):
                        continue
                    record = verify_complete(path, job)
                    trials.append({"lr": job["lr"], "validation": record["best"]["validation"],
                                   "complete_sha256": sha256(path / "complete.json")})
                best = min(trials, key=lambda r: ((-1 if task == "func" else 1)*r["validation"], r["lr"]))
                chosen[key] = {"lr": best["lr"], "trials": trials}
            immutable(root / "selection.json", chosen)
            final = []
            for key in protocol["models"]:
                task, mode = key.split("/")
                for seed in protocol["seeds"]:
                    final.append(save_job(root, job_for(protocol, task, mode, seed, chosen[key]["lr"], "final")))
            # Every model's LR is frozen before any group can see test labels.
            prepare_rwse(Path(protocol["cache"]), "test", workers=4)
            state["stage"] = "five_seed_training_and_group_tests"
            json_save(root / "campaign_status.json", state)
            run_final(root, final, protocol, args.gpus)
            state.update(status="complete", stage="complete")
        except BaseException as error:
            state.update(status="failed", error=repr(error))
            raise
        finally:
            state["updated_utc"] = datetime.now(timezone.utc).isoformat()
            json_save(root / "campaign_status.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--previous", type=Path, default=ROOT / "runs_local/scale500_main")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--microbatch", type=int, default=64)
    parser.add_argument("--tuning-epochs", type=int, default=80)
    parser.add_argument("--gpus", nargs="+", type=int, default=list(range(8)))
    args = parser.parse_args()
    if args.microbatch <= 0 or args.tuning_epochs < 1 or len(set(args.gpus)) != len(args.gpus):
        parser.error("Invalid microbatch, tuning epochs, or duplicate GPUs")
    run(args)
