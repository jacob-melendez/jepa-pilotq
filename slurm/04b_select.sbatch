#!/bin/bash
#SBATCH --job-name=jepa-04b-select
#SBATCH --partition=normal --qos=normal
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G --time=01:00:00
#SBATCH --requeue --signal=B:USR1@600 --open-mode=append
#SBATCH --output=logs/%x-%j.out
# Choose the patch size and SIGReg weight on validation rollouts -> results/selection_sweep.json
# --force: a submitted selection must see new sweep runs, not keep an old choice. Extra arguments go to the command.
# Slurm runs a copy of this file from its own folder, so the repository is found through the folder sbatch was called from.
cd "${SLURM_SUBMIT_DIR:-.}" && [ -f slurm/common.sh ] ||
  { echo "ERROR: ${SLURM_SUBMIT_DIR:-$PWD} is not the repository. cd into it, then: bash slurm/submit.sh <stage>"; exit 2; }
source slurm/common.sh 8
run_resumable python -m jepa_pilot.tracking_eval select --stage sweep --force "$@"
