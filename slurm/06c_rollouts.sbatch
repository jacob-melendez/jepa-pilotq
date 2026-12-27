#!/bin/bash
#SBATCH --job-name=jepa-06c
#SBATCH --partition=gpu --qos=gpu --gres=gpu:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --time=04:00:00
#SBATCH --requeue --signal=B:USR1@600 --open-mode=append
#SBATCH --output=logs/%x-%j.out
# Decoder at the chosen step, then all rollouts on the test sets, for one final run. Argument: <run>
# Slurm runs a copy of this file from its own folder, so the repository is found through the folder sbatch was called from.
cd "${SLURM_SUBMIT_DIR:-.}" && [ -f slurm/common.sh ] ||
  { echo "ERROR: ${SLURM_SUBMIT_DIR:-$PWD} is not the repository. cd into it, then: bash slurm/submit.sh <stage>"; exit 2; }
source slurm/common.sh 8 gpu
[ $# = 1 ] || die "usage: 06c_rollouts.sbatch <run>"
[ -f "$RESULTS/selection.json" ] || die "results/selection.json is missing: run stage 06b first"
STEP=$(python -c 'import json, sys; s = json.load(open(sys.argv[1]))
assert sys.argv[2] in s["runs"], (sys.argv[2], "not in", s["runs"])
print(int(s["step"]))' \
  "$RESULTS/selection.json" "$1") || die "can't read the step for $1 from results/selection.json"
run_resumable python -m jepa_pilot.decoder --run "$1" --step "$STEP"
run_resumable python -m jepa_pilot.rollout --run "$1" --step "$STEP" --set P20 R20
