#!/bin/bash
#SBATCH --job-name=jepa-02-diamond
#SBATCH --partition=normal --qos=normal
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=04:00:00
#SBATCH --requeue --signal=B:USR1@600 --open-mode=append
#SBATCH --output=logs/%x-%j.out
# DIAMOND: 8 runs on every P20 and R20 sequence.
# Slurm runs a copy of this file from its own folder, so the repository is found through the folder sbatch was called from.
cd "${SLURM_SUBMIT_DIR:-.}" && [ -f slurm/common.sh ] ||
  { echo "ERROR: ${SLURM_SUBMIT_DIR:-$PWD} is not the repository. cd into it, then: bash slurm/submit.sh <stage>"; exit 2; }
source slurm/common.sh 1     # 8 worker processes with 1 thread each
run_resumable python -m jepa_pilot.diamond --set P20 R20 --workers 8
