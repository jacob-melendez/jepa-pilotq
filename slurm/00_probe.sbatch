#!/bin/bash
#SBATCH --job-name=jepa-00-probe
#SBATCH --partition=gpu --qos=gpu --gres=gpu:1
#SBATCH --cpus-per-task=8 --mem=48G --time=00:12:00
#SBATCH --requeue --signal=B:USR1@120 --open-mode=append
#SBATCH --output=logs/%x-%j.out
# What does a GPU node look like, does our environment work there, and can a job requeue itself?
# Submit from the repository folder. Paste the log back. It needs nothing but the repository; the last check needs setup_farmshare.sh.
cd "${SLURM_SUBMIT_DIR:-.}" && [ -f slurm/common.sh ] ||
  { echo "ERROR: ${SLURM_SUBMIT_DIR:-$PWD} is not the repository. cd into it, then: bash slurm/submit.sh probe"; exit 2; }
echo "restart=${SLURM_RESTART_COUNT:-0} host=$(hostname) $(date)"
if [ "${SLURM_RESTART_COUNT:-0}" -ge 1 ]; then echo "REQUEUE_WORKS"; exit 0; fi

ask_requeue() {
  echo "got USR1"; scontrol requeue "$SLURM_JOB_ID"; local rc=$?; echo "requeue rc=$rc"
  [ $rc = 0 ] || echo "REQUEUE_REFUSED: add --chain 3 to the data, sweep and final stages"
}
trap ask_requeue USR1   # before anything slow: bash runs it as soon as the command in front of it ends

nvidia-smi
echo "cpus=$(nproc)"; free -g | head -2; df -h /tmp /scratch "$HOME" 2>/dev/null
source slurm/common.sh paths
touch "$WORK/.gpu_node" && echo "WORK_OK $WORK" || echo "WORK_MISSING $WORK can't be written from this GPU node"
curl -sS -m 15 -o /dev/null -w 'internet=%{http_code}\n' https://pypi.org/simple/ || echo "internet=none"

if [ -x "$WORK/venv/bin/python" ]; then
  "$WORK/venv/bin/python" - <<'PY'
import time, torch
from jepa_pilot import io, model
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0), "bf16", torch.cuda.is_bf16_supported())
for patch in (8, 4):
    m = model.build_model(io.load_config("configs/base.toml", [f"model.patch={patch}"])).cuda()
    opt = torch.optim.AdamW(m.parameters(), 5e-5)
    x = torch.randint(0, 256, (128, 5, 64, 64, 3), dtype=torch.uint8, device="cuda")
    a = torch.randint(0, 18, (128, 5), device="cuda")
    for i in range(25):
        if i == 5:
            torch.cuda.synchronize(); t = time.time()
        with torch.autocast("cuda", torch.bfloat16):
            out = m.losses(x, a); loss = out["pred"] + 0.09 * out["sigreg"]
        loss.backward(); opt.step(); opt.zero_grad()
    torch.cuda.synchronize()
    print(f"SPEED patch={patch} steps_per_s={20 / (time.time() - t):.2f} peak_GB={torch.cuda.max_memory_allocated() / 1e9:.1f}", flush=True)
PY
elif [ -L "$WORK/venv/bin/python" ]; then
  echo "WORK_MISSING the environment's Python, $(readlink -m "$WORK/venv/bin/python"), doesn't exist on this node"
else
  echo "no environment yet: run setup_farmshare.sh, then this job again for the speed test"
fi

echo "waiting for Slurm's warning signal"
sleep 900 & wait
sleep 60   # a requeued job is killed here
