#!/usr/bin/env bash
# Submit stages to Slurm:   bash slurm/submit.sh <stage> [--chain N] [--dry-run]
#
#   probe    00: what a GPU node offers, and whether jobs can requeue themselves
#   data     01 (P20, dataset, baseline, R20), then 02 (DIAMOND) and 03 (smoke test on a GPU)
#   sweep    04: one GPU job per patch size and SIGReg weight, then 04b (selection)
#   final    05 (training), 06a (validation), 06b (selection), 06c (test sets), 07 (analysis)
#   00 01 02 03 04 04b 05 06a 06b 06c 07    one piece; it waits for the pieces before it if they are queued
#
#   --chain N    N jobs with the same name, each continuing the one before. Only needed if the probe says REQUEUE_REFUSED
#   --dry-run    print the sbatch commands and submit nothing
#
# Environment: SWEEP_PATCHES="8 4"  SWEEP_WEIGHTS="0.09 3 100"  SWEEP_STEPS=<configs/sweep.toml>  FINAL_SEEDS="0 1 2"  FINAL_STEPS=<configs/final.toml>
#              SELECT_ARGS="..." (extra arguments for the selection in 04b and 06b)
# shellcheck disable=SC2086  # the lists of patches, weights, seeds and job names are split into words on purpose
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
source slurm/common.sh paths

SWEEP_PATCHES=${SWEEP_PATCHES:-8 4}
SWEEP_WEIGHTS=${SWEEP_WEIGHTS:-0.09 3 100}
SWEEP_STEPS=${SWEEP_STEPS:-$(sed -n 's/^steps *= *\([0-9]*\).*/\1/p' configs/sweep.toml)}
FINAL_SEEDS=${FINAL_SEEDS:-0 1 2}
FINAL_STEPS=${FINAL_STEPS:-$(sed -n 's/^steps *= *\([0-9]*\).*/\1/p' configs/final.toml)}
MAX_GPU_QUEUED=32   # FarmShare's limit per user; 4 run at once

usage() { sed -n '2,/^# *SELECT_ARGS/{s/^# \{0,1\}//;p}' slurm/submit.sh; exit "${1:-0}"; }
STAGE="" CHAIN=1 DRY=""
while [ $# -gt 0 ]; do
  case $1 in
    --chain) CHAIN=${2:-}; shift; [[ $CHAIN =~ ^[1-9][0-9]*$ ]] || die "--chain needs a number, e.g. --chain 3" ;;
    --dry-run) DRY=1 ;;
    -h|--help) usage ;;
    -*) die "unknown option $1 (see --help)" ;;
    *) [ -z "$STAGE" ] || die "one stage at a time: got $STAGE and $1"; STAGE=$1 ;;
  esac
  shift
done
[ -n "$STAGE" ] || usage 2
for v in $SWEEP_PATCHES $SWEEP_WEIGHTS $SWEEP_STEPS $FINAL_SEEDS $FINAL_STEPS; do
  [[ $v =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "not a number in SWEEP_* or FINAL_*: $v"
done

# ---------------------------------------------------------------------------------------- jobs already in the queue
declare -A IDS   # job name -> job id, for queued jobs and for those submitted below
GPU_QUEUED=0
if queue=$(squeue --me -h -o '%A %P %j' 2>&1); then
  while read -r id part name; do
    [ -n "$name" ] || continue
    if [ -z "${IDS[$name]:-}" ] || [ "$id" -gt "${IDS[$name]}" ]; then IDS[$name]=$id; fi   # the last job of a chain counts
    if [ "$part" = gpu ]; then GPU_QUEUED=$((GPU_QUEUED + 1)); fi
  done <<< "$queue"
elif [ -z "$DRY" ]; then
  die "squeue failed, so I can't tell what is already queued. Are you on a FarmShare login node? ($queue)"
fi

# submit <job name> <script> "<job names it waits for>" [script arguments]
# With COUNTING set it only counts GPU jobs, so that every refusal comes before the first submission.
COUNTING="" NEW_GPU=0
submit() {
  local name=$1 script=$2 after=$3 links=1 dep="" i n d id cmd
  shift 3
  if [ -n "${IDS[$name]:-}" ]; then
    [ -n "$COUNTING" ] || echo "skipped    $name: already queued or running as job ${IDS[$name]}"
    return
  fi
  case $script in 01_*|02_*|04_*|05_*|06a_*|06c_*) links=$CHAIN ;; esac   # the others are too short to need a chain
  if [ -n "$COUNTING" ]; then
    if grep -q '^#SBATCH --partition=gpu' "slurm/$script"; then NEW_GPU=$((NEW_GPU + links)); fi
    return
  fi
  for n in $after; do if [ -n "${IDS[$n]:-}" ]; then dep+=":${IDS[$n]}"; fi; done
  dep=${dep:+afterok$dep}
  for ((i = 1; i <= links; i++)); do
    cmd=(sbatch --parsable --job-name="$name")
    d=$dep
    if [ "$links" -gt 1 ]; then d=${d:+$d,}singleton; cmd+=(--export="ALL,JEPA_CHAIN=$i/$links"); fi
    if [ -n "$d" ]; then cmd+=(--dependency="$d" --kill-on-invalid-dep=yes); fi
    cmd+=("slurm/$script" "$@")
    if [ -n "$DRY" ]; then
      echo "${cmd[*]}"
      id="<$name$([ "$links" = 1 ] || echo "#$i")>"
    else
      id=$("${cmd[@]}") || die "sbatch refused $name (message above). Jobs listed above are queued; the same command later adds the missing ones."
      id=${id%%;*}
      echo "submitted  $name  job $id${d:+  after $d}"
    fi
  done
  IDS[$name]=$id
}
queued() { [ -n "${IDS[$1]:-}" ]; }

# ---------------------------------------------------------------------------------------- pieces
need_dataset() {
  local f
  for f in data/boxing.h5 data/baseline.npz; do
    [ -f "$WORK/$f" ] || die "$STAGE needs $WORK/$f. Run first and wait for it:  bash slurm/submit.sh data"
  done
}
j00() { submit jepa-00-probe 00_probe.sbatch ""; }
j01() { submit jepa-01-data 01_data.sbatch ""; }
j02() { submit jepa-02-diamond 02_diamond.sbatch jepa-01-data; }
j03() {
  queued jepa-01-data || [ -n "$FROM_DATA" ] || need_dataset
  submit jepa-03-smoke 03_smoke.sbatch jepa-01-data "$SWEEP_STEPS" "$FINAL_STEPS"
}
j04() {
  local p w
  need_dataset
  for p in $SWEEP_PATCHES; do for w in $SWEEP_WEIGHTS; do
    submit "sweep_p${p}_l$w" 04_sweep.sbatch "" "sweep_p${p}_l$w" "$p" "$w" "$SWEEP_STEPS"
  done; done
}
j04b() {
  local n after=""
  for n in "${!IDS[@]}"; do if [[ $n == sweep_* ]]; then after+=" $n"; fi; done
  submit jepa-04b-select 04b_select.sbatch "$(printf '%s\n' $after | sort)" ${SELECT_ARGS:-}
}
j05() {
  local s sel=$RESULTS/selection_sweep.json patch weight
  [ -f "$sel" ] || die "$STAGE needs $sel. Run first and wait for it:  bash slurm/submit.sh sweep"
  read -r patch weight < <("$WORK/venv/bin/python" -c 'import json, sys; s = json.load(open(sys.argv[1])); print(s["patch"], s["sigreg_weight"])' "$sel") ||
    die "can't read patch and sigreg_weight from $sel"
  for s in $FINAL_SEEDS; do submit "final_s$s" 05_train.sbatch "" "final_s$s" "$s" "$patch" "$weight" "$FINAL_STEPS"; done
}
j06a() { local s; for s in $FINAL_SEEDS; do submit "jepa-06a-final_s$s" 06a_validate.sbatch "final_s$s" "final_s$s"; done; }
j06b() { submit jepa-06b-select 06b_select.sbatch "$(printf 'jepa-06a-final_s%s ' $FINAL_SEEDS)" ${SELECT_ARGS:-}; }
j06c() {
  local s n
  n=$({ find "$WORK"/rollouts/{P20,R20}/diamond/r[0-7] -name 's*.npz' 2>/dev/null || true; } | wc -l)
  [ "$n" -ge 320 ] || queued jepa-02-diamond ||
    die "$STAGE needs DIAMOND's rollouts (found $n of 320 files) and job 02 isn't queued. Run first:  bash slurm/submit.sh 02"
  for s in $FINAL_SEEDS; do
    submit "jepa-06c-final_s$s" 06c_rollouts.sbatch "jepa-06b-select jepa-02-diamond" "final_s$s"
  done
}
j07() { submit jepa-07-analysis 07_analysis.sbatch "jepa-02-diamond $(printf 'jepa-06c-final_s%s ' $FINAL_SEEDS)"; }

FROM_DATA=""
case $STAGE in
  probe|00) PIECES="j00" ;;
  data) PIECES="j01 j02 j03"; FROM_DATA=1 ;;
  sweep) PIECES="j04 j04b" ;;
  final) PIECES="j05 j06a j06b j06c j07" ;;
  01|02|03|04|04b|05|06a|06b|06c|07) PIECES="j$STAGE" ;;
  *) die "unknown stage $STAGE (see --help)" ;;
esac

if [ "$PIECES" != j00 ]; then
  [ -x "$WORK/venv/bin/python" ] || die "no Python environment in $WORK. Run first:  bash setup_farmshare.sh"
fi
COUNTING=1; for j in $PIECES; do $j; done; COUNTING=""
if [ $((GPU_QUEUED + NEW_GPU)) -gt $MAX_GPU_QUEUED ]; then
  die "this would make $((GPU_QUEUED + NEW_GPU)) GPU jobs, but only $MAX_GPU_QUEUED per user may be queued. Use a shorter --chain or fewer runs."
fi
mkdir -p logs   # Slurm fails without any message if the log folder is missing
for j in $PIECES; do $j; done
[ -n "$DRY" ] && { echo "Dry run: nothing was submitted."; exit 0; }
echo
echo "Only 4 of your GPU jobs run at once and $MAX_GPU_QUEUED may be queued. The rest wait, which is fine."
echo "Check with:  bash slurm/status.sh"
