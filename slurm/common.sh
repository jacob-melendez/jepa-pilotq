# Shared by all scripts in slurm/. Source it from the repository folder:
#   source slurm/common.sh paths            only WORK, RESULTS and die (submit.sh, status.sh)
#   source slurm/common.sh <threads> [gpu]  inside a job: environment, signal handling, run_resumable
# shellcheck shell=bash
die() { echo "ERROR: $*" >&2; exit 1; }
say() { printf '== %(%m-%d %H:%M:%S)T %s\n' -1 "$*"; }

[ -f jepa_pilot/paths.py ] && [ -f slurm/common.sh ] || die "$PWD isn't the repository folder"
# Same rule as jepa_pilot/paths.py
WORK=${JEPA_WORK:-$(cat .work_path 2>/dev/null || echo "$PWD/work")}
# shellcheck disable=SC2034  # used by the scripts that source this file
RESULTS=${JEPA_RESULTS:-$PWD/results}
[ "$1" = paths ] && return 0

# ---------------------------------------------------------------------------------------- environment
[ -x "$WORK/venv/bin/python" ] ||
  die "no Python environment in $WORK on $(hostname). Run setup_farmshare.sh on a login node; if you did, this node can't see that folder."
export JEPA_WORK=$WORK PATH="$WORK/venv/bin:$PATH"          # no `module load`, no activate script
unset PYTHONPATH PYTHONHOME                                 # sbatch copies the login shell's variables into the job
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=$1 MKL_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 NUMEXPR_NUM_THREADS=$1 SF_TORCH_THREADS=$1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline WANDB_SILENT=true
export HF_HOME=$WORK/cache/hf TORCH_HOME=$WORK/cache/torch MPLCONFIGDIR=$WORK/cache/matplotlib XDG_CACHE_HOME=$WORK/cache
export WANDB_DIR=$WORK WANDB_CACHE_DIR=$WORK/cache/wandb
export WANDB_CONFIG_DIR=$WORK/cache/wandb-config WANDB_DATA_DIR=$WORK/cache/wandb-data
export HDF5_USE_FILE_LOCKING=FALSE                          # file locks can fail on network storage; finished files are only read
mkdir -p "$WORK/cache"
COMMIT=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
say "${SLURM_JOB_NAME:-local} job=${SLURM_JOB_ID:-none} restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) commit=$COMMIT"
if [ "${2:-}" = gpu ]; then   # the code falls back to the CPU, which would waste the whole job without an error
  python -c 'import torch; assert torch.cuda.is_available(), "PyTorch sees no GPU"; print(torch.cuda.get_device_name(0), "cuda", torch.version.cuda)' ||
    die "no usable GPU on $(hostname)"
fi

# ---------------------------------------------------------------------------------------- stop, save, requeue
MAX_RESTARTS=${JEPA_MAX_RESTARTS:-10}
CHILD="" STOP=""
# Slurm warns only this shell (--signal=B:USR1@600), so the signal has to be passed on to Python. The short sleep is for a command
# that is just being started: a signal sent before the new process has loaded its program is lost.
on_signal() {
  [ "$STOP" != "$1" ] || return 0     # passing it on once is enough
  STOP=$1; echo "== got SIG$1"
  [ -z "$CHILD" ] || { sleep 0.2; kill -"$1" "$CHILD" 2>/dev/null || true; }
}
trap 'on_signal USR1' USR1
trap 'on_signal TERM' TERM

# run_resumable <command...>
#   0         the command finished: return, so the script goes on to the next one
#   85        it saved and needs another run: requeue this job and exit. Finished commands skip themselves after the restart
#   other     a real failure: exit with that code, no requeue
run_resumable() {
  local rc
  [ -z "$STOP" ] || requeue_and_exit     # the signal came between two commands
  say "RUN $*"
  "$@" &
  CHILD=$!
  [ -z "$STOP" ] || { sleep 0.2; kill -"$STOP" "$CHILD" 2>/dev/null; }   # it came during the last two lines
  # Not a plain `wait`: a signal interrupts it, and bash (5.2) then sometimes loses the exit code. So wait only once it has ended.
  while kill -0 "$CHILD" 2>/dev/null; do sleep 0.2; done
  # Even this short `wait` can be interrupted. It then returns 128 + the signal (USR1 138, TERM 143), so ask again: a command that was
  # really killed by the signal gives the same answer every time.
  for _ in {1..20}; do
    wait "$CHILD"; rc=$?
    [ $rc = 138 ] || [ $rc = 143 ] || break
  done
  CHILD=""
  # Killed by the signal we passed on, before it could handle it (still importing, say). Files are written atomically, so just rerun.
  if [ -n "$STOP" ] && { [ $rc = 138 ] || [ $rc = 143 ]; }; then rc=85; fi
  case $rc in
    0)  say "OK  $*" ;;
    85) requeue_and_exit ;;
    *)  say "FAILED with exit code $rc: $*"; exit $rc ;;
  esac
}

# Always exits 85, never 0: jobs that wait for this one (afterok) must not start on half a run.
requeue_and_exit() {
  local info same="submit the same stage again; it continues from what is saved"
  trap '' USR1 TERM     # nothing left to pass on, and bash (5.2) can fail with a syntax error when a trap runs while it parses $(...)
  say "saved, but not finished"
  if [ -z "${SLURM_JOB_ID:-}" ]; then
    echo "Not a Slurm job: run the same command again to continue."
  elif [ -n "${JEPA_CHAIN:-}" ]; then
    echo "Job $JEPA_CHAIN of a chain. The next one continues. If this was the last, $same."
  elif info=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null) && [[ $info =~ JobState=(CANCELLED|COMPLETING) && $info != *Reason=TimeLimit* ]]; then
    # Slurm would accept the requeue and bring a job back to life that you have just cancelled
    echo "The job is being cancelled, so it isn't requeued. To go on, $same."
  elif [ "${SLURM_RESTART_COUNT:-0}" -ge "$MAX_RESTARTS" ]; then
    echo "ERROR: already restarted $MAX_RESTARTS times. Check that the steps in this log really advance. If so, $same."
  elif scontrol requeue "$SLURM_JOB_ID"; then
    echo "Requeued: the same job starts again when a node is free."
  else
    echo "ERROR: Slurm refused to requeue this job. Jobs that wait for it are cancelled."
    echo "Submit the stage again with a chain of jobs, each of which continues the one before:  bash slurm/submit.sh <stage> --chain 3"
  fi
  exit 85
}
