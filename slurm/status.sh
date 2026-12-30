#!/usr/bin/env bash
# One compact report to paste back into the chat:   bash slurm/status.sh
# Reads only. Your user name, e-mail addresses and home paths are removed from the output.
# shellcheck disable=SC2012,SC2045  # `ls -t` sorts by time, and our file names have no spaces
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
source slurm/common.sh paths
OURS='^(jepa-|sweep_|final_)'
q() { timeout 30 "$@" 2>/dev/null; }

# Prints the last row of a CSV as name=value pairs
last_row() {
  tr -d '\r' < "$1" | awk -F, 'NR == 1 { n = split($0, h, ","); next } NF { r = $0 }
    END { split(r, v, ","); for (i = 1; i <= n; i++) printf "%s=%s ", h[i], v[i]; print "" }'
}

report() {
  local f d n name out newest=() seen=" "
  echo "=== jepa status $(date '+%Y-%m-%d %H:%M %Z') ==="
  echo "commit: $(git log -1 --format='%h %s' 2>/dev/null) $(git status --porcelain -uno 2>/dev/null | wc -l) changed files; WORK=$WORK"

  echo "--- limits"
  q sacctmgr -nP show qos gpu,normal format=name,maxwall,maxtrespu,maxjobspu,maxsubmitpu || echo "no sacctmgr"
  q scontrol show partition gpu | grep -Eo '(MaxTime|State|TotalNodes)=[^ ]+' | paste -sd' '
  echo "--- queue (job, state, run time, limit, expected start, reason)"
  if out=$(q squeue --me -h -o '%A %j %T %M %l %S %r'); then
    grep -E '^[0-9]+ (jepa-|sweep_|final_)' <<< "$out" || echo "none of our jobs"
  else echo "no squeue"; fi
  echo "--- finished or running in the last 4 days (job, name, state, time, exit code, node)"
  if out=$(q sacct -X -n -P -S now-4days -o JobID,JobName,State,Elapsed,ExitCode,NodeList); then
    awk -F'|' -v o="$OURS" '$2 ~ o { split($3, s, " "); print $1, $2, s[1], $4, $5, $6 }' <<< "$out" | tail -30
  else echo "no accounting"; fi

  if [ -d "$WORK/tasks" ]; then
    echo "--- tasks of the worker jobs"
    echo "done: $(cd "$WORK/tasks" && ls -tr | sed -n 's/\.done$//p' | paste -sd' ')"
    for f in "$WORK"/tasks/*.owner; do [ ! -f "$f" ] || echo "running: $(basename "$f" .owner) in job $(cat "$f"), since $(date -r "$f" '+%m-%d %H:%M')"; done
    for f in "$WORK"/tasks/*.failed; do [ ! -f "$f" ] || echo "failed: $(basename "$f" .failed): $(paste -sd';' "$f")"; done
  fi
  echo "--- probe and smoke test (latest logs)"
  for name in jepa-00-probe jepa-03-smoke; do
    f=$(ls -t logs/$name-*.out 2>/dev/null | head -1)
    [ -z "$f" ] || grep -hE '^(SPEED|SMOKE|REQUEUE_|requeue rc|internet=|WORK_|torch )' "$f"
  done

  echo "--- data"
  for f in "$WORK"/data/boxing.h5 "$WORK"/data/baseline.npz "$RESULTS"/p20_check.json "$RESULTS"/dataset.json; do
    if [ -f "$f" ]; then echo "ok      $(basename "$f") $(du -h "$f" | cut -f1)"; else echo "missing $(basename "$f")"; fi
  done
  echo "--- rollouts (set/arm: run files; a JEPA run is summed over its checkpoints)"
  find "$WORK/rollouts" -name 's*_t*.npz' 2>/dev/null | sort | awk -F/ '
    { run = $(NF-1); step = ""; if (match(run, /@[0-9]+/)) { step = substr(run, RSTART, RLENGTH); sub(/@[0-9]+/, "", run) }
      k = $(NF-3) "/" $(NF-2); r = k SUBSEP run; if (!(r in n)) runs[k] = runs[k] " " run; n[r]++
      if (step != "" && !((r, step) in s)) { s[r, step] = 1; steps[r]++ } }
    END { for (k in runs) { m = split(substr(runs[k], 2), a, " "); line = k ":"
            for (i = 1; i <= m; i++) { r = k SUBSEP a[i]; line = line " " a[i] " " n[r] (steps[r] ? "(" steps[r] " ckpt)" : "") (i < m ? "," : "") }
            print line } }' | sort
  echo "--- runs"
  for d in "$WORK"/runs/*/; do
    [ -d "$d" ] || continue
    n=$(find "$d" -maxdepth 1 -name 'step_*.pt' | wc -l)
    echo "$(basename "$d"): $([ -f "$d/DONE" ] && echo DONE || echo "not done"), $n kept checkpoints, last.pt $(
      [ -f "$d/last.pt" ] && date -r "$d/last.pt" '+%m-%d %H:%M' || echo missing), $(
      find "$d/eval" -name probe.npz 2>/dev/null | wc -l) probes, $(find "$d/eval" -name decoder.pt 2>/dev/null | wc -l) decoders"
    for f in log.csv probes.csv; do [ -s "$d/$f" ] && echo "    $f: $(last_row "$d/$f")"; done
  done

  echo "--- results"
  if [ -x "$WORK/venv/bin/python" ]; then
    q "$WORK/venv/bin/python" - "$RESULTS" <<'PY' || echo "can't read results/"
import json, sys
from pathlib import Path
def verdicts(o, at=""):   # any key that sounds like a conclusion, at any depth
    for k, v in (o.items() if isinstance(o, dict) else enumerate(o) if isinstance(o, list) else ()):
        if isinstance(k, str) and any(w in k.lower() for w in ("verdict", "conclusion", "supported", "testable")):
            yield f"{at}{k}={json.dumps(v)[:600]}"
        else:
            yield from verdicts(v, f"{at}{k}.")
for name in ("selection_sweep", "selection", "h1", "h2"):
    f = Path(sys.argv[1]) / f"{name}.json"
    if not f.exists():
        print("missing", f.name); continue
    try:
        d = json.loads(f.read_text())
    except ValueError as e:
        print("unreadable", f.name, e); continue
    if name.startswith("selection"):
        print(f.name, {k: v for k, v in d.items() if k != "table"})
        for r in d.get("table", []):
            num = lambda k: f"{r[k]:.3g}" if isinstance(r.get(k), (int, float)) else r.get(k)
            print(f"    {r.get('run')} step {r.get('step')}: skill {num('skill')}, beats the average guess at steps 4-13: "
                  f"{r.get('beats_average_4_13')} (p {num('p_4_13')}); {r.get('gates_note')}")
    else:
        print(f.name, *(list(verdicts(d)) or ["no verdict found, keys: " + ", ".join(map(str, d))]), sep="\n    ")
PY
  else echo "no Python environment yet: bash setup_farmshare.sh"; fi
  ls "$RESULTS" 2>/dev/null | paste -sd' '

  echo "--- disk"
  [ ! -d "$WORK" ] || df -h "$WORK" | awk 'NR == 2 { print "file system: " $4 " free of " $2 }'
  for d in data runs rollouts; do [ ! -d "$WORK/$d" ] || q du -sh "$WORK/$d" | awk -v d=$d '{ print d ": " $1 }'; done

  echo "--- errors (only the newest log of each job name)"
  for f in $(ls -t logs/*.out 2>/dev/null); do
    name=$(basename "$f" .out); name=${name%-*}
    case $seen in *" $name "*) ;; *) seen+="$name "; newest+=("$f") ;; esac
  done
  for f in ${newest[@]+"${newest[@]}"}; do
    grep -qE 'Traceback|Error\b|ERROR|FAILED|[Ee]rror:|CANCELLED|Killed|oom|out of memory' "$f" || continue
    echo "[$f, $(date -r "$f" '+%m-%d %H:%M')]"
    tail -n 12 "$f" | cut -c1-300
  done
  echo "=== end ==="
}

# Paths first, then whatever is left of the user name. `.` and `/` in the paths are matched literally.
esc() { printf '%s' "$1" | sed 's/[][\.*^$|+?(){}]/\\&/g'; }
me=$(id -un)
report 2>&1 | sed -E \
  -e "s|$(esc "$WORK")|WORK|g" -e "s|$(esc "$PWD")|REPO|g" -e "s|$(esc "${HOME:-/nonexistent}")|~|g" \
  -e 's#/(home|scratch)/(users/)?[^/ ,:"]+#~#g' -e 's/[A-Za-z0-9._+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+/<e-mail>/g' \
  -e "s/\b($(esc "$me")|$(esc "${USER:-$me}"))\b/USER/g"
