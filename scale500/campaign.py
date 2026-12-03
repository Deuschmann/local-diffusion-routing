"""Persistent launcher: run the frozen matrix, then render its verified report."""
import argparse
import fcntl
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from .data import ROOT
from .runner import json_save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", nargs="+", type=int, default=[1, 3, 5, 7])
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = {"pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(),
                  "gpus": args.gpus, "status": "running", "stage": "validation_tuning_then_five_seeds"}
        json_save(args.output / "campaign_status.json", status)
        command = [sys.executable, "-m", "scale500.suite", "--stage", "full", "--output", str(args.output),
                   "--epochs", "250", "--gpus", *map(str, args.gpus)]
        code = subprocess.call(command, cwd=ROOT)
        if code == 0:
            status["stage"] = "render_report"
            json_save(args.output / "campaign_status.json", status)
            code = subprocess.call([sys.executable, "-m", "scale500.report", str(args.output)], cwd=ROOT)
        status.update(status="complete" if code == 0 else "failed", exit_code=code,
                      ended_utc=datetime.now(timezone.utc).isoformat())
        json_save(args.output / "campaign_status.json", status)
        sys.exit(code)


if __name__ == "__main__":
    main()
