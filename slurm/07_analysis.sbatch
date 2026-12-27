#!/bin/bash
#SBATCH --job-name=jepa-07-analysis
#SBATCH --partition=normal --qos=normal
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --time=04:00:00
#SBATCH --requeue --signal=B:USR1@600 --open-mode=append
#SBATCH --output=logs/%x-%j.out
# Statistics for H1, H2 and H3, then the figure and the GIF. --force: always from the rollouts that exist now.
# Slurm runs a copy of this file from its own folder, so the repository is found through the folder sbatch was called from.
cd "${SLURM_SUBMIT_DIR:-.}" && [ -f slurm/common.sh ] ||
  { echo "ERROR: ${SLURM_SUBMIT_DIR:-$PWD} is not the repository. cd into it, then: bash slurm/submit.sh <stage>"; exit 2; }
source slurm/common.sh 8
run_resumable python -m jepa_pilot.tracking_eval h1 --force
run_resumable python -m jepa_pilot.spectral_eval --force
run_resumable python -m jepa_pilot.figures --force
