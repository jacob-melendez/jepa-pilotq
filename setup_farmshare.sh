#!/usr/bin/env bash
# One-time setup. Run on a FarmShare login node, from anywhere:   bash setup_farmshare.sh
# Safe to run again: it only does what is missing. Submits no jobs.
#   JEPA_WORK=/path   put large files somewhere else (default: scratch if it is writable, else ~/jepa)
#   JEPA_CPU=1        CPU-only PyTorch, for a laptop or CI
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
REPO=$PWD

P1_COMMIT=06cb7df293281f17b034253f265987dff34ba751
DIAMOND_COMMIT=5bcd1599755b4f2fae8e5e079e02f0728e174965
TORCH_CPU=https://download.pytorch.org/whl/cpu/torch-2.11.0%2Bcpu-cp311-cp311-manylinux_2_28_x86_64.whl

say() { printf '\n== %s\n' "$*"; }

# ---- 1. where large files go
if [ -z "${JEPA_WORK:-}" ]; then
  if [ -s .work_path ]; then
    JEPA_WORK=$(cat .work_path)
  elif mkdir -p "/scratch/users/$USER/jepa" 2>/dev/null && touch "/scratch/users/$USER/jepa/.ok" 2>/dev/null; then
    JEPA_WORK=/scratch/users/$USER/jepa
  else
    JEPA_WORK=$HOME/jepa
    echo "Scratch isn't writable, so large files go in $JEPA_WORK (about 15 GB of your 50 GB home quota)."
  fi
fi
mkdir -p "$JEPA_WORK"/{logs,data,runs,rollouts} logs
JEPA_WORK=$(cd "$JEPA_WORK" && pwd)
echo "$JEPA_WORK" > .work_path
say "Large files: $JEPA_WORK"

# ---- 2. uv and Python 3.11 (no `module load` needed)
export UV_CACHE_DIR="$JEPA_WORK/uv-cache" UV_PYTHON_INSTALL_DIR="$JEPA_WORK/python"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  say "Installing uv into ~/.local/bin"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
VENV=$JEPA_WORK/venv
PY=$VENV/bin/python
[ -x "$PY" ] || uv venv --python-preference only-managed --python 3.11 "$VENV"   # not the login node's own: GPU nodes may lack it

# ---- 3. packages
say "Installing packages (the first time takes several minutes)"
REQ=requirements.txt
if [ "${JEPA_CPU:-0}" = 1 ]; then
  REQ=$JEPA_WORK/requirements-cpu.txt
  { grep -Ev '^(torch @|nvidia-|cuda-|triton)' requirements.txt; echo "torch @ $TORCH_CPU"; } > "$REQ"
fi
uv pip install --python "$PY" -r "$REQ"

# ---- 4. Project 1 and DIAMOND at fixed commits
clone() {  # url commit folder
  [ -d "$3/.git" ] || git clone --quiet "$1" "$3"
  git -C "$3" cat-file -e "$2^{commit}" 2>/dev/null || git -C "$3" fetch --quiet origin "$2"
  git -C "$3" checkout --quiet --detach "$2"
}
say "Cloning Project 1 and DIAMOND"
P1=$JEPA_WORK/understanding-world-models
clone https://github.com/jacob-melendez/understanding-world-models.git "$P1_COMMIT" "$P1"
mkdir -p "$P1/third_party"
clone https://github.com/eloialonso/diamond.git "$DIAMOND_COMMIT" "$P1/third_party/diamond"
uv pip install --python "$PY" --no-deps -e "$P1" -e "$REPO"

# ---- 5. weights (needs internet, so do it here and not in a GPU job)
say "Downloading DIAMOND's Boxing weights"
"$PY" - <<'PYEOF'
from spectral_forensics.diamond_io import load_diamond
load_diamond("Boxing")
print("weights OK")
PYEOF

# ---- 6. scratch deletes files that look 90 days old, and unpacked packages keep their original dates
find "$VENV" "$P1" "$UV_PYTHON_INSTALL_DIR" -not -newermt '-1 day' -exec touch -h -c {} + 2>/dev/null || true

say "Checking"
TESTS="passed"
OMP_NUM_THREADS=2 "$PY" -m pytest -q -m "not slow" tests ||
  TESTS="FAILED. Everything is installed, but paste the lines above back before you submit jobs"
cat <<EOF

Setup finished.
  Large files   $JEPA_WORK
  Python        $PY
  Tests         $TESTS
Next: bash slurm/submit.sh probe
EOF
