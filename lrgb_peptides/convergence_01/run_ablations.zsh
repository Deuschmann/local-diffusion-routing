#!/bin/zsh
set -euo pipefail
cd "${0:A:h}"
trainer_python="${PEPTIDES_PYTHON:-/opt/miniconda3/envs/gnn_imu/bin/python}"
run_one() {
  local task="$1" mode="$2" variant="$3"
  local run="ablation_seed0_12/${task}_${mode}_${variant}"
  mkdir -p "$run"
  for phase in train lock; do
    "$trainer_python" -u train_convergence.py "$phase" --task "$task" --mode "$mode" \
      --variant "$variant" --epochs 12 --threads 1 --run "$run" >> "$run/progress.log" 2>&1
  done
}
setopt NO_BG_NICE
(
  run_one func fixed original
  run_one func fixed uniform
  run_one func fixed uniform_sum
  run_one func fixed h0_skip
  run_one func fixed raw_pool
) &
p1=$!
(
  run_one func dynamic original
  run_one func dynamic uniform
  run_one func gine original
  run_one func fixed graph_gate
  run_one func fixed node_gate
) &
p2=$!
(
  run_one struct dynamic original
  run_one struct dynamic uniform
  run_one struct fixed original
  run_one struct fixed uniform
  run_one struct gine original
) &
p3=$!
failed=0
for pid in "$p1" "$p2" "$p3"; do
  wait "$pid" || failed=1
done
exit "$failed"
