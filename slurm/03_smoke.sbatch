#!/bin/bash
#SBATCH --job-name=jepa-03-smoke
#SBATCH --partition=gpu --qos=gpu --gres=gpu:1
#SBATCH --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=48G --time=01:00:00
#SBATCH --requeue --signal=B:USR1@600 --open-mode=append
#SBATCH --output=logs/%x-%j.out
# Does training work on this GPU with the real settings, does it survive a forced stop, and how long will 04 and 05 take?
# Then probes, validation rollouts and the decoder run once on a short training, so that a GPU problem in them shows up now.
# Arguments: <steps of a sweep run> <steps of a final run>
# Slurm runs a copy of this file from its own folder, so the repository is found through the folder sbatch was called from.
cd "${SLURM_SUBMIT_DIR:-.}" && [ -f slurm/common.sh ] ||
  { echo "ERROR: ${SLURM_SUBMIT_DIR:-$PWD} is not the repository. cd into it, then: bash slurm/submit.sh <stage>"; exit 2; }
source slurm/common.sh 8 gpu
[ $# = 2 ] || die "usage: 03_smoke.sbatch <sweep steps> <final steps>"
SECS=${SMOKE_SECONDS:-240}   # measured training time per patch size
PID=""; trap '[ -z "$PID" ] || kill "$PID" 2>/dev/null' EXIT

logged() {   # last value in the `step` column of log.csv
  [ -s "$LOG" ] || { echo 0; return; }
  awk -F, 'NR == 1 { for (i = 1; i <= NF; i++) if ($i == "step") c = i; next } c { s = $c } END { print s + 0 }' "$LOG"
}

# leg <run> <patch> <seconds>: train that long after the first new log row, then stop it the way Slurm would.
# Sets FIRST and LAST (logged steps), MS (time between them) and SAVED (the step in the checkpoint).
leg() {
  local before s t0 t1 end rc
  before=$(logged)
  python -m jepa_pilot.train --config configs/final.toml --run "$1" --set "model.patch=$2" & PID=$!
  end=$((SECONDS + 900))
  while FIRST=$(logged); [ "$FIRST" = "$before" ]; do
    kill -0 $PID 2>/dev/null || die "training ended before its first log row (error above)"
    [ $SECONDS -lt $end ] || die "no new row in log.csv after 15 minutes"
    sleep 1
  done
  LAST=$FIRST; t0=$(date +%s%3N); t1=$t0; end=$((SECONDS + $3))
  while [ $SECONDS -lt $end ]; do
    sleep 1
    kill -0 $PID 2>/dev/null || die "training ended by itself during the smoke test (error above)"
    s=$(logged); if [ "$s" != "$LAST" ]; then LAST=$s; t1=$(date +%s%3N); fi
  done
  MS=$((t1 - t0))
  kill -USR1 $PID; wait $PID; rc=$?; PID=""
  [ $rc = 85 ] || die "after SIGUSR1 training exited with $rc instead of 85"
  SAVED=$(python -c 'import sys, torch; print(int(torch.load(sys.argv[1], map_location="cpu", weights_only=False)["step"]))' \
    "$WORK/runs/$1/last.pt") || die "no readable checkpoint after the stop"
}

for patch in 8 4; do
  run=smoke_p$patch; LOG=$WORK/runs/$run/log.csv
  rm -rf "${WORK:?}/runs/$run"
  say "patch $patch: train ${SECS}s, stop"
  leg $run $patch "$SECS"
  [ "$LAST" -gt "$FIRST" ] || die "only one log row in ${SECS}s, so no speed can be measured"
  speed=$(awk "BEGIN { print ($LAST - $FIRST) * 1000 / $MS }"); stopped=$SAVED
  say "patch $patch: resume"
  leg $run $patch $((SECS / 4))
  [ "$FIRST" -ge "$stopped" ] && [ "$SAVED" -gt "$stopped" ] ||
    die "resume failed: stopped at step $stopped, but the first row after the restart is step $FIRST and the next checkpoint is step $SAVED"
  echo "SMOKE patch=$patch steps_per_s=$speed resume=ok (stopped at $stopped, continued at $FIRST, saved again at $SAVED)"
  awk -v v="$speed" -v s="$1" -v f="$2" -v p=$patch 'BEGIN {
    printf "SMOKE patch=%d projected training: 04 sweep %.2f h per run (%d steps), 05 final %.2f h per seed (%d steps), %.1f h for 3 seeds\n",
           p, s / v / 3600, s, f / v / 3600, f, 3 * f / v / 3600 }'
done

timed() { local t=$SECONDS; say "RUN $*"; "$@" || die "failed: $*"; echo "SMOKE $((SECONDS - t)) s: ${*:3:3}"; }
run=smoke_eval
rm -rf "${WORK:?}/runs/$run"
timed python -m jepa_pilot.train --config configs/final.toml --run $run --set model.patch=4 train.steps=200 "log.keep=[1.0]" log.probe_every=200
timed python -m jepa_pilot.probes --run $run
timed python -m jepa_pilot.rollout --run $run --set VAL
timed python -m jepa_pilot.decoder --run $run --step 200 --train-steps 200
echo "SMOKE_OK  Probes, decoder and rollouts come on top of the projected times."
