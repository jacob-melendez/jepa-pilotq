#!/bin/bash
#SBATCH --job-name=sweep
#SBATCH --partition=gpu --qos=gpu --gres=gpu:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --time=04:00:00
#SBATCH --requeue --signal=B:USR1@600 --open-mode=append
#SBATCH --output=logs/%x-%j.out
# One sweep run: train, probes and validation rollouts for every kept checkpoint. submit.sh names the job after the run.
# Arguments: <run> <patch> <SIGReg weight> <steps>
# Slurm runs a copy of this file from its own folder, so the repository is found through the folder sbatch was called from.
cd "${SLURM_SUBMIT_DIR:-.}" && [ -f slurm/common.sh ] ||
  { echo "ERROR: ${SLURM_SUBMIT_DIR:-$PWD} is not the repository. cd into it, then: bash slurm/submit.sh <stage>"; exit 2; }
source slurm/common.sh 8 gpu
[ $# = 4 ] || die "usage: 04_sweep.sbatch <run> <patch> <weight> <steps>"
run_resumable python -m jepa_pilot.train --config configs/sweep.toml --run "$1" --set "model.patch=$2" "train.sigreg_weight=$3" "train.steps=$4"
[ -f "$WORK/runs/$1/DONE" ] || die "training of $1 ended without a DONE file"
run_resumable python -m jepa_pilot.probes --run "$1"
run_resumable python -m jepa_pilot.rollout --run "$1" --set VAL
