#!/bin/bash
#SBATCH --job-name=jepa-06a
#SBATCH --partition=gpu --qos=gpu --gres=gpu:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --time=04:00:00
#SBATCH --requeue --signal=B:USR1@600 --open-mode=append
#SBATCH --output=logs/%x-%j.out
# Probes and validation rollouts for every kept checkpoint of one final run. Argument: <run>
# Slurm runs a copy of this file from its own folder, so the repository is found through the folder sbatch was called from.
cd "${SLURM_SUBMIT_DIR:-.}" && [ -f slurm/common.sh ] ||
  { echo "ERROR: ${SLURM_SUBMIT_DIR:-$PWD} is not the repository. cd into it, then: bash slurm/submit.sh <stage>"; exit 2; }
source slurm/common.sh 8 gpu
[ $# = 1 ] || die "usage: 06a_validate.sbatch <run>"
run_resumable python -m jepa_pilot.probes --run "$1"
run_resumable python -m jepa_pilot.rollout --run "$1" --set VAL
