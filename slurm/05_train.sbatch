#!/bin/bash
#SBATCH --job-name=final
#SBATCH --partition=gpu --qos=gpu --gres=gpu:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --time=04:00:00
#SBATCH --requeue --signal=B:USR1@600 --open-mode=append
#SBATCH --output=logs/%x-%j.out
# Final training of one seed. submit.sh names the job after the run and reads patch and weight from results/selection_sweep.json,
# once, so that a restart can't pick up different settings.
# Arguments: <run> <seed> <patch> <SIGReg weight> <steps>
# Slurm runs a copy of this file from its own folder, so the repository is found through the folder sbatch was called from.
cd "${SLURM_SUBMIT_DIR:-.}" && [ -f slurm/common.sh ] ||
  { echo "ERROR: ${SLURM_SUBMIT_DIR:-$PWD} is not the repository. cd into it, then: bash slurm/submit.sh <stage>"; exit 2; }
source slurm/common.sh 8 gpu
[ $# = 5 ] || die "usage: 05_train.sbatch <run> <seed> <patch> <weight> <steps>"
run_resumable python -m jepa_pilot.train --config configs/final.toml --run "$1" \
  --set "train.seed=$2" "model.patch=$3" "train.sigreg_weight=$4" "train.steps=$5"
[ -f "$WORK/runs/$1/DONE" ] || die "training of $1 ended without a DONE file"
