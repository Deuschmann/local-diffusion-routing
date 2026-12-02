#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
trainer_python="${PEPTIDES_PYTHON:-/opt/miniconda3/envs/gnn_imu/bin/python}"
typeset -a pids
for task in func struct; do
  for mode in dynamic fixed gine; do
    run="seed0_80/${task}_${mode}"
    mkdir -p "$run"
    "$trainer_python" -u train_convergence.py train --task "$task" --mode "$mode" --run "$run" >> "$run/progress.log" 2>&1 &
    pids+=("$!")
  done
done
failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
(( failed == 0 )) || exit 1
for phase in lock test; do
  for task in func struct; do
    for mode in dynamic fixed gine; do
      run="seed0_80/${task}_${mode}"
      "$trainer_python" -u train_convergence.py "$phase" --task "$task" --mode "$mode" --run "$run" >> "$run/progress.log" 2>&1
    done
  done
done
