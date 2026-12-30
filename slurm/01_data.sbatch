#!/bin/bash
#SBATCH --job-name=jepa-01-data
#SBATCH --partition=normal --qos=normal
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=04:00:00
#SBATCH --requeue --signal=B:USR1@600 --open-mode=append
#SBATCH --output=logs/%x-%j.out
# Recover Project 1's 20 rollouts (P20), collect the training data and the average-position baseline, play the R20 sequences.
# Slurm runs a copy of this file from its own folder, so the repository is found through the folder sbatch was called from.
cd "${SLURM_SUBMIT_DIR:-.}" && [ -f slurm/common.sh ] ||
  { echo "ERROR: ${SLURM_SUBMIT_DIR:-$PWD} is not the repository. cd into it, then: bash slurm/submit.sh <stage>"; exit 2; }
source slurm/common.sh 1     # 8 worker processes with 1 thread each
run_resumable python -m jepa_pilot.p1
run_resumable python -m jepa_pilot.data collect --workers 8
run_resumable python -m jepa_pilot.data starts --workers 8
run_resumable python -m jepa_pilot.data r20 --workers 8
