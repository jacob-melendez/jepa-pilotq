#!/bin/bash
#SBATCH --job-name=jepa-worker
#SBATCH --partition=normal --qos=long --gres=gpu:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --time=2-00:00:00
#SBATCH --requeue --signal=B:USR1@600 --open-mode=append
#SBATCH --output=logs/%x-%j.out
# Everything after job 02 in one job, so that you wait for a GPU once: smoke test, sweep, selection, final runs, test sets, analysis.
# `submit.sh all` puts one worker in each queue that has GPUs. Whichever starts first takes the first open task; later ones share the rest.
# Tasks are the ordinary job scripts, each with its own log. $WORK/tasks holds one file per state: <task>.done, .failed, .owner
# Slurm runs a copy of this file from its own folder, so the repository is found through the folder sbatch was called from.
cd "${SLURM_SUBMIT_DIR:-.}" && [ -f slurm/common.sh ] ||
  { echo "ERROR: ${SLURM_SUBMIT_DIR:-$PWD} is not the repository. cd into it, then: bash slurm/submit.sh <stage>"; exit 2; }
source slurm/common.sh 8 gpu
T=$WORK/tasks ME=${SLURM_JOB_ID:?} POLL=${JEPA_POLL:-60}   # seconds between two looks for new work
MAX_IDLE=7200                                             # a GPU shouldn't be held for longer than this without work
mkdir -p "$T" logs

is_done() { [ -f "$T/$1.done" ]; }
failed() { [ "$(cat "$T/$1.failed" 2>/dev/null | wc -l)" -ge 2 ]; }   # each task gets a second try
settled() { is_done "$1" || failed "$1"; }

# claim <task>: true if this job may run it. The owner's job id counts only while that job runs, so a killed worker's task is taken over.
claim() {
  local owner running ok=1 mutex=$T/$1.mutex
  find "$mutex" -maxdepth 0 -mmin +5 -exec rmdir {} \; 2>/dev/null   # left by a job killed inside this function
  mkdir "$mutex" 2>/dev/null || return 1                           # atomic, also on network storage
  owner=$(cat "$T/$1.owner" 2>/dev/null)
  if settled "$1"; then ok=""
  elif [ -n "$owner" ] && [ "$owner" != "$ME" ]; then
    running=$(squeue --me -h --states=RUNNING,COMPLETING -o %A 2>/dev/null) && ! grep -qx "$owner" <<< "$running" || ok=""
  fi
  [ -z "$ok" ] || echo "$ME" > "$T/$1.owner"
  rmdir "$mutex"
  [ -n "$ok" ]
}

# try <task> <script> [arguments]: run it if it is still open and free. False if there was nothing to do.
try() {
  local task=$1 script=$2 rc log
  shift 2
  ! settled "$task" && claim "$task" || return 1
  log=logs/$task-$ME.out
  say "TASK $task starts, log: $log"
  JEPA_TASK=$task run_once bash "slurm/$script" "$@" >> "$log" 2>&1; rc=$?
  if [ $rc = 0 ]; then touch "$T/$task.done"
  elif [ $rc != 85 ]; then echo "$(date '+%m-%d %H:%M') job $ME exit code $rc, see $log" >> "$T/$task.failed"; fi
  rm -f "${T:?}/${task:?}.owner"
  say "TASK $task ended with exit code $rc"
  [ $rc != 85 ] || requeue_and_exit
}

# next_task: run the first task that can run now. False if there is none; WHY then says what is missing.
next_task() {
  local p w s run seeds=() open="" missing="" patch weight good
  WHY="the data (job 01)"
  [ -f "$WORK/data/boxing.h5" ] && [ -f "$WORK/data/baseline.npz" ] || return 1
  try jepa-03-smoke 03_smoke.sbatch "$SWEEP_STEPS" "$FINAL_STEPS" && return
  for p in $SWEEP_PATCHES; do for w in $SWEEP_WEIGHTS; do
    run=sweep_p${p}_l$w
    try "$run" 04_sweep.sbatch "$run" "$p" "$w" "$SWEEP_STEPS" && return
    settled "$run" || open=1
    ! failed "$run" || missing=--allow-missing        # the selection file records what is missing
  done; done
  WHY="the sweep runs of another worker"; [ -z "$open" ] || return 1
  try jepa-04b-select 04b_select.sbatch $missing && return
  WHY="the choice after the sweep"; is_done jepa-04b-select || return 1
  read -r patch weight good < <(sweep_choice) || return 1
  WHY="a sweep run that beats the average guess (PLAN section 9)"
  [ "$good" = True ] || [ "${FINAL_ANYWAY:-0}" = 1 ] || return 1

  for s in $FINAL_SEEDS; do try "final_s$s" 05_train.sbatch "final_s$s" "$s" "$patch" "$weight" "$FINAL_STEPS" && return; done
  for s in $FINAL_SEEDS; do
    if is_done "final_s$s"; then try "jepa-06a-final_s$s" 06a_validate.sbatch "final_s$s" && return; fi
    if is_done "jepa-06a-final_s$s"; then seeds+=("final_s$s")
    elif ! failed "final_s$s" && ! failed "jepa-06a-final_s$s"; then open=1; fi
  done
  WHY="the final runs of another worker"; [ -z "$open" ] || return 1
  WHY="at least one finished final run"; [ ${#seeds[@]} -gt 0 ] || return 1
  try jepa-06b-select 06b_select.sbatch --runs "${seeds[@]}" && return     # the seeds that worked; the file lists them
  WHY="the choice of a checkpoint"; is_done jepa-06b-select || return 1
  WHY="DIAMOND's rollouts (job 02)"; [ "$(count_diamond)" -ge 320 ] || return 1
  for run in "${seeds[@]}"; do try "jepa-06c-$run" 06c_rollouts.sbatch "$run" && return; done
  WHY="the test sets of every seed" LAST=1
  for run in "${seeds[@]}"; do is_done "jepa-06c-$run" || return 1; done
  try jepa-07-analysis 07_analysis.sbatch && return
  WHY="the analysis"
  return 1
}

waiting() {   # is anything still being made elsewhere that could open a new task?
  local f names
  for f in "$T"/*.owner; do [ ! -f "$f" ] || return 0; done
  names=$(squeue --me -h -o %j 2>/dev/null) || return 0
  grep -qE '^jepa-0[12]-' <<< "$names"
}

idle=0 looks=0 LAST=""   # LAST: only the analysis is left, so there is nothing to share any more
while ! is_done jepa-07-analysis; do
  [ -z "$STOP" ] || requeue_and_exit
  if next_task; then idle=0 looks=0; continue; fi
  if [ -n "$LAST" ] && waiting; then say "another worker finishes the rest, so this one gives its GPU back"; exit 0; fi
  if waiting; then looks=0; else looks=$((looks + 1)); fi       # look three times: another worker may be between two tasks
  [ $looks -lt 3 ] && [ $idle -lt $MAX_IDLE ] ||
    die "this worker can't go on: it needs $WHY. Failed tasks: $(cd "$T" && ls ./*.failed 2>/dev/null | paste -sd' '). See slurm/status.sh"
  [ $((idle % 1800)) != 0 ] || say "waiting for $WHY"
  sleep "$POLL" & wait $!                                       # `wait` lets a signal through at once
  idle=$((idle + POLL))
done
say "ALL DONE"
