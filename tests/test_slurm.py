"""The job scripts run here for real, against a fake Slurm (sbatch, squeue, scontrol on PATH) and fake stage commands."""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from jepa_pilot import io, paths

REPO = Path(__file__).parents[1]
SCRIPTS = sorted((REPO / "slurm").glob("*.s*"))
JOBS = sorted((REPO / "slurm").glob("*.sbatch"))

# Stands in for `python -m jepa_pilot.X`. plan.json maps a part of the command line to what successive calls do; the default is success.
STAGE = r'''
import json, os, signal, sys, time
from pathlib import Path
fake, work, args = Path(os.environ["FAKE"]), Path(os.environ["JEPA_WORK"]), sys.argv[1:]
cmd = " ".join(args)
with open(fake / "calls", "a") as f: f.write(cmd + "\n")
plan = json.loads((fake / "plan.json").read_text())
act = 0
for key, todo in plan.items():
    if key in cmd and todo:
        act = todo.pop(0)
        (fake / "plan.json").write_text(json.dumps(plan))
        break
if act == "save":                 # a stage that works until it is told to stop, then saves
    for s in (signal.SIGUSR1, signal.SIGTERM): signal.signal(s, lambda n, _: ((fake / "got").write_text(str(n)), os._exit(85)))
if act in ("save", "deaf"):       # "deaf": the signal arrives before a handler is installed
    (fake / "ready").touch(); time.sleep(60); sys.exit(99)
if act == "late":                 # finishes normally although the job got its warning meanwhile
    signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    os.kill(os.getppid(), signal.SIGUSR1); time.sleep(0.3); act = 0
if act == 0 and "jepa_pilot.train" in cmd:
    run = work / "runs" / args[args.index("--run") + 1]
    run.mkdir(parents=True, exist_ok=True); (run / "DONE").touch()
sys.exit(act)
'''
PYTHON = '''#!/bin/bash
case "$1 $2" in
  "-m jepa_pilot."*) shift; exec {py} -S "$FAKE/stage.py" "$@" ;;
  *cuda*) echo "fake GPU"; exit "${{FAKE_NO_GPU:-0}}" ;;
esac
exec {py} "$@"
'''
SBATCH = '''#!/bin/bash
echo "$*" >> "$FAKE/sbatch"
n=$(wc -l < "$FAKE/sbatch")
[ -z "$FAKE_SBATCH_FAILS_AT" ] || [ "$n" != "$FAKE_SBATCH_FAILS_AT" ] || { echo "sbatch: error: QOSMaxSubmitJobPerUserLimit" >&2; exit 1; }
echo "$((100 + n));farmshare"
'''
SCONTROL = '''#!/bin/bash
[ "$1" = show ] && { echo "JobId=$3 JobState=${FAKE_STATE:-RUNNING Reason=None} Requeue=1"; exit 0; }
echo "$*" >> "$FAKE/scontrol"
exit "${FAKE_REFUSE:-0}"
'''
SQUEUE = '''#!/bin/bash
while [ $# -gt 0 ]; do case $1 in -o) fmt=$2; shift ;; -*) ;; *) echo "bad argument $1" >&2; exit 1 ;; esac; shift; done
[ -z "$FAKE_NO_SQUEUE" ] || { echo "connection refused" >&2; exit 1; }
[ ! -f "$FAKE/queue" ] || while read -r id part name; do
  state=PENDING; [ "$name" != "$FAKE_ENDING" ] || state=COMPLETING
  comment="(null)"; case $name in jepa-06b*|jepa-07*) comment=${FAKE_COMMENT:-$comment} ;; esac; fmt_=${fmt//%k/$comment}
  l=${fmt_//%A/$id}; l=${l//%P/$part}; l=${l//%j/$name}; l=${l//%T/$state}; echo "${l//%r/QOSMaxJobsPerUserLimit}"
done < "$FAKE/queue"
'''
SACCT = '#!/bin/bash\n[ -f "$FAKE/sacct" ] && cat "$FAKE/sacct"\n'      # never the real one, which a login node has


class Cluster:
    """A copy of the repository's scripts, a fake environment in WORK and a fake Slurm."""

    def __init__(self, tmp: Path):
        self.repo, self.work, self.fake = tmp / "repo", tmp / "work", tmp / "fake"
        for d in (self.repo / "jepa_pilot", self.repo / "results", self.work / "venv" / "bin", self.fake / "bin", self.fake / "spool"):
            d.mkdir(parents=True)
        shutil.copytree(REPO / "slurm", self.repo / "slurm")
        shutil.copytree(REPO / "configs", self.repo / "configs")
        self.steps(sweep=20000, final=60000)       # the real lengths may be edited (README step 4)
        shutil.copy(REPO / "jepa_pilot" / "paths.py", self.repo / "jepa_pilot")
        (self.repo / ".work_path").write_text(f"{self.work}\n")
        (self.fake / "stage.py").write_text(STAGE)
        self.plan()
        for f, text in {self.work / "venv/bin/python": PYTHON.format(py=sys.executable), self.fake / "bin/sbatch": SBATCH,
                        self.fake / "bin/scontrol": SCONTROL, self.fake / "bin/squeue": SQUEUE,
                        self.fake / "bin/sacct": SACCT, self.fake / "bin/sacctmgr": "#!/bin/bash\nexit 1\n"}.items():
            f.write_text(text)
            f.chmod(0o755)
        keep = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM", "JEPA", "SWEEP", "FINAL"))}
        self.env = keep | {"PATH": f"{self.fake / 'bin'}:{os.environ['PATH']}", "FAKE": str(self.fake)}

    def plan(self, **todo):
        (self.fake / "plan.json").write_text(json.dumps({k.replace("_", " "): v for k, v in todo.items()}))

    def steps(self, **lengths):
        for name, steps in lengths.items():
            f = self.repo / "configs" / f"{name}.toml"
            f.write_text(re.sub(r"(?m)^steps = [0-9_e]+", f"steps = {steps}", f.read_text()))

    def lines(self, name) -> list[str]:
        f = self.fake / name
        return f.read_text().splitlines() if f.exists() else []

    def start(self, script: str, *args, **env) -> subprocess.Popen:
        """Run a job script the way Slurm does: a copy in a spool folder, started in the folder sbatch was called from."""
        src = self.repo / "slurm" / script
        spool = self.fake / "spool" / "slurm_script"
        shutil.copy(src, spool)
        e = self.env | {"SLURM_JOB_ID": "7", "SLURM_JOB_NAME": script, "SLURM_SUBMIT_DIR": str(self.repo)} | env
        return subprocess.Popen(["bash", spool, *args], cwd=e["SLURM_SUBMIT_DIR"], env=e, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def job(self, script: str, *args, sig=None, **env) -> tuple[int, str]:
        """Run to the end; `sig` is sent to the batch shell alone, once the stage command reports that it is running."""
        p = self.start(script, *args, **env)
        if sig:
            self.wait_for("ready")
            p.send_signal(sig)
        out = p.communicate(timeout=60)[0]
        return p.returncode, out

    def wait_for(self, name):
        for _ in range(400):
            if (self.fake / name).exists():
                (self.fake / name).unlink()
                return
            time.sleep(0.05)
        raise TimeoutError(name)

    def custom(self, body: str) -> str:
        (self.repo / "slurm" / "custom.sbatch").write_text(f"source slurm/common.sh 1\n{body}\n")
        return "custom.sbatch"

    def submit(self, *args, **env) -> subprocess.CompletedProcess:
        return subprocess.run(["bash", self.repo / "slurm" / "submit.sh", *args], cwd="/", env=self.env | env,
                              text=True, capture_output=True, timeout=60)

    def make_dataset(self):
        (self.work / "data").mkdir(exist_ok=True)
        for f in ("boxing.h5", "baseline.npz"):
            (self.work / "data" / f).touch()

    def make_diamond(self):
        for s in ("P20", "R20"):
            for r in range(8):
                d = self.work / "rollouts" / s / "diamond" / f"r{r}"
                d.mkdir(parents=True)
                for i in range(20):
                    (d / f"s{i}_t0.npz").touch()

    def trained(self, name, patch=4, weight=3.0, steps=60000, val=0, probes=True):
        """A finished run with one kept checkpoint and `val` validation rollouts."""
        d = self.work / "runs" / name
        (d / "eval" / f"{steps:07d}").mkdir(parents=True)
        (d / "config.json").write_text(json.dumps({"model": {"patch": patch}, "train": {"sigreg_weight": weight, "steps": steps}}))
        for f in ("DONE", f"step_{steps:07d}.pt", *([f"eval/{steps:07d}/probes.json"] if probes else [])):
            (d / f).touch()
        self.rollouts("VAL", "jepa_latent", f"{name}@{steps:07d}", val)

    def rollouts(self, set_name, arm, run, n):
        d = self.work / "rollouts" / set_name / arm / run
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            (d / f"s{i}_t0.npz").touch()

    def select(self, name="selection_sweep", **kw):
        (self.repo / "results" / f"{name}.json").write_text(json.dumps(kw or {"patch": 4, "sigreg_weight": 3.0, "table": []}))


@pytest.fixture
def cl(tmp_path):
    return Cluster(tmp_path)


DATA = ["jepa_pilot.p1", "jepa_pilot.data collect --workers 8", "jepa_pilot.data starts --workers 8", "jepa_pilot.data r20 --workers 8"]


# ------------------------------------------------------------------------------------------------ static checks
def test_bash_syntax():
    assert len(JOBS) == 12
    for f in SCRIPTS:
        subprocess.run(["bash", "-n", f], check=True)


def test_sbatch_headers():
    assert "--partition=normal --qos=long --gres=gpu:1" in (REPO / "slurm/worker.sbatch").read_text()
    for f in JOBS:
        if f.name == "worker.sbatch":
            continue
        head = " ".join(re.findall(r"^#SBATCH (.*)", f.read_text(), re.M))
        for opt in ("--cpus-per-task=8", "--requeue", "--open-mode=append", "--output=logs/%x-%j.out", "--signal=B:USR1@"):
            assert opt in head, (f.name, opt)
        gpu = f.name[:3] in ("00_", "03_", "04_", "05_", "06a", "06c")
        assert ("--partition=gpu --qos=gpu --gres=gpu:1" in head and "--mem=48G" in head) if gpu else "--partition=normal --qos=normal" in head
        warn, limit = int(re.search(r"USR1@(\d+)", head)[1]), re.search(r"--time=(\d+):(\d+):00", head)
        assert warn < 60 * (60 * int(limit[1]) + int(limit[2]))
        assert ("source slurm/common.sh 8 gpu" in f.read_text()) == (gpu and f.name[:2] != "00")


def documented_commands() -> dict[str, dict]:
    """{module: {"sub": {...}, "flags": {...}}} from the command table of docs/interfaces.md."""
    out = {}
    for cell in re.findall(r"^\| `python -m (jepa_pilot[^`]*)`", (REPO / "docs/interfaces.md").read_text(), re.M):
        module, *rest = cell.replace("\\|", "|").split()
        d = out.setdefault(module, {"sub": set(), "flags": {}})
        d["sub"].add(rest[0] if rest and rest[0][0] not in "-[" else None)
        for flag, values in re.findall(r"(--[a-z-]+) ?([^\[\]-]*)", " ".join(rest)):
            d["flags"].setdefault(flag, set()).update(values.replace("|", " ").split())
    return out


def check_command(line: str, doc: dict):
    module, *rest = line.split()
    assert module in doc, line
    sub = rest.pop(0) if rest and not rest[0].startswith("-") else None
    assert sub in doc[module]["sub"], line
    flag, given = None, {}
    for tok in rest:
        if tok.startswith("--"):
            flag = tok
            assert flag == "--force" or flag in doc[module]["flags"], line
            given[flag] = []
        else:
            given[flag].append(tok)
    for flag in ("--set", "--stage"):
        if flag in given and module != "jepa_pilot.train":
            assert set(given[flag]) <= doc[module]["flags"][flag], line
    if module == "jepa_pilot.train":
        io.load_config(REPO / given["--config"][0], given["--set"])   # raises on an unknown key


def test_stage_commands_follow_the_interfaces(cl):
    """Every written command line, and every command the jobs really run, uses documented modules, flags and config keys."""
    doc = documented_commands()
    assert doc["jepa_pilot.data"]["sub"] == {"collect", "starts", "r20"} and "--step" in doc["jepa_pilot.rollout"]["flags"]
    with pytest.raises(AssertionError):
        check_command("jepa_pilot.probes --name x", doc)
    written = [m for f in SCRIPTS for m in re.findall(r"python -m (jepa_pilot[^&|;\n]*)", f.read_text().replace("\\\n", " "))]
    assert len(written) >= 15
    for line in written:
        module, *rest = line.split()
        assert module in doc and set(t for t in rest if t.startswith("--")) <= {"--force", *doc[module]["flags"]}, line

    cl.select("selection", step=45000, runs=["final_s1"])
    for script, *args in (("01_data",), ("02_diamond",), ("04_sweep", "sweep_p4_l0.09", "4", "0.09", "20000"), ("04b_select",),
                          ("05_train", "final_s1", "1", "4", "3.0", "60000"), ("06a_validate", "final_s1"), ("06b_select",),
                          ("06c_rollouts", "final_s1"), ("07_analysis",)):
        rc, out = cl.job(script + ".sbatch", *args)
        assert rc == 0, out
    calls = cl.lines("calls")
    for line in calls:
        check_command(line, doc)
    assert calls[:4] == DATA
    assert "jepa_pilot.train --config configs/sweep.toml --run sweep_p4_l0.09 --set model.patch=4 train.sigreg_weight=0.09 train.steps=20000" in calls
    assert calls[-5:-3] == ["jepa_pilot.decoder --run final_s1 --step 45000", "jepa_pilot.rollout --run final_s1 --step 45000 --set P20 R20"]
    used = {c.split()[0] for c in calls}
    assert used == set(doc)      # no documented stage is forgotten


def test_work_folder_rule_matches_paths_py(tmp_path, monkeypatch):
    c = Cluster(tmp_path)
    show = 'source slurm/common.sh paths; echo "$WORK|$RESULTS"'
    sh = lambda **e: subprocess.run(["bash", "-c", show], cwd=c.repo, env=c.env | e, text=True, capture_output=True, check=True).stdout.strip()
    py = lambda: f"{paths.work()}|{paths.results()}"
    monkeypatch.setattr(paths, "REPO", c.repo)
    monkeypatch.delenv("JEPA_WORK", raising=False), monkeypatch.delenv("JEPA_RESULTS", raising=False)
    assert sh() == py() == f"{c.work}|{c.repo}/results"
    for k in ("JEPA_WORK", "JEPA_RESULTS"):
        monkeypatch.setenv(k, "/else")
    assert sh(JEPA_WORK="/else", JEPA_RESULTS="/else") == py()
    monkeypatch.delenv("JEPA_WORK"), (c.repo / ".work_path").unlink()
    assert sh(JEPA_RESULTS="/else") == py()


# ------------------------------------------------------------------------------------------------ run_resumable
def test_all_commands_run_and_the_job_succeeds(cl):
    rc, out = cl.job("01_data.sbatch")
    assert rc == 0 and cl.lines("calls") == DATA and not cl.lines("scontrol"), out


def test_exit_85_requeues_and_stops_the_script(cl):
    cl.plan(data_collect=[85])
    rc, out = cl.job("01_data.sbatch")
    assert rc == 85 and cl.lines("scontrol") == ["requeue 7"] and cl.lines("calls") == DATA[:2], out
    rc, out = cl.job("01_data.sbatch", SLURM_RESTART_COUNT="1")     # after the restart everything runs through
    assert rc == 0 and cl.lines("calls")[2:] == DATA


def test_requeue_cap(cl):
    cl.plan(p1=[85, 85])
    rc, out = cl.job("01_data.sbatch", SLURM_RESTART_COUNT="10")
    assert rc == 85 and not cl.lines("scontrol") and "already restarted 10 times" in out
    rc, out = cl.job("01_data.sbatch", SLURM_RESTART_COUNT="9")
    assert rc == 85 and cl.lines("scontrol") == ["requeue 7"]


def test_refused_requeue_fails_and_explains_the_chain(cl):
    cl.plan(p1=[85])
    rc, out = cl.job("01_data.sbatch", FAKE_REFUSE="1")
    assert rc != 0 and "--chain" in out and cl.lines("calls") == DATA[:1]


@pytest.mark.parametrize("code", [1, 137, 138])    # 138 without a signal to the job is a crash like any other
def test_failure_is_not_requeued_and_stops_the_script(cl, code):
    cl.plan(p1=[code])
    rc, out = cl.job("01_data.sbatch")
    assert rc == code and not cl.lines("scontrol") and cl.lines("calls") == DATA[:1] and "FAILED" in out


@pytest.mark.parametrize("sig", [signal.SIGUSR1, signal.SIGTERM])
def test_signal_while_a_command_runs(cl, sig):
    cl.plan(data_collect=["save"])
    rc, out = cl.job("01_data.sbatch", sig=sig)
    assert rc == 85 and cl.lines("scontrol") == ["requeue 7"] and cl.lines("calls") == DATA[:2], out
    assert cl.lines("got") == [str(int(sig))]                       # the command itself got the same signal


def test_signal_before_the_command_can_handle_it(cl):
    cl.plan(data_collect=["deaf"])
    rc, out = cl.job("01_data.sbatch", sig=signal.SIGUSR1)
    assert rc == 85 and cl.lines("scontrol") == ["requeue 7"] and cl.lines("calls") == DATA[:2], out


def test_signal_while_a_command_is_finishing(cl):
    """The command still succeeds, so it counts as done, but the next one must not start in the last minutes."""
    cl.plan(data_collect=["late"])
    rc, out = cl.job("01_data.sbatch")
    assert rc == 85 and cl.lines("scontrol") == ["requeue 7"] and cl.lines("calls") == DATA[:2], out
    cl.plan(data_r20=["late"])                                      # nothing left to do: the job is complete
    rc, out = cl.job("01_data.sbatch")
    assert rc == 0 and len(cl.lines("scontrol")) == 1, out


def test_signal_between_two_commands(cl):
    s = cl.custom("run_resumable python -m jepa_pilot.p1\nkill -USR1 $$\nrun_resumable python -m jepa_pilot.data r20 --workers 8")
    rc, out = cl.job(s)
    assert rc == 85 and cl.lines("scontrol") == ["requeue 7"] and cl.lines("calls") == DATA[:1], out


def test_exit_code_survives_a_storm_of_signals(cl):
    """Signals interrupt bash's `wait`, which can then lose the exit code. The command's own code must win, whenever they come."""
    s = cl.custom("""run_resumable bash -c 'trap "" USR1; touch "$FAKE/ready"; sleep 0.3; exit '"$1" """)
    for code in (0, 3, 85):
        for _ in range(5):
            p = cl.start(s, str(code))
            cl.wait_for("ready")
            while p.poll() is None:
                p.send_signal(signal.SIGUSR1)
                time.sleep(0.0003)
            assert p.returncode == code, p.communicate()[0][-500:]
    assert cl.lines("scontrol") == ["requeue 7"] * 5


def test_cancelled_job_is_not_brought_back(cl):
    """scancel sends SIGTERM, and Slurm would accept a requeue of the cancelled job. At the time limit only the reason differs."""
    cl.plan(p1=["save", "save"])
    rc, out = cl.job("01_data.sbatch", sig=signal.SIGTERM, FAKE_STATE="COMPLETING Reason=None")
    assert rc == 85 and not cl.lines("scontrol") and "cancelled" in out
    rc, out = cl.job("01_data.sbatch", sig=signal.SIGTERM, FAKE_STATE="COMPLETING Reason=TimeLimit")
    assert rc == 85 and cl.lines("scontrol") == ["requeue 7"]


def test_chain_mode_leaves_the_rest_to_the_next_job(cl):
    cl.plan(p1=[85])
    rc, out = cl.job("01_data.sbatch", JEPA_CHAIN="1/3")
    assert rc == 85 and not cl.lines("scontrol") and "Job 1/3 of a chain" in out and cl.lines("calls") == DATA[:1]
    assert cl.job("01_data.sbatch", JEPA_CHAIN="2/3")[0] == 0


def test_job_guards(cl, tmp_path):
    rc, out = cl.job("02_diamond.sbatch", SLURM_SUBMIT_DIR=str(tmp_path))
    assert rc == 2 and "is not the repository" in out
    rc, out = cl.job("06a_validate.sbatch", "final_s0", FAKE_NO_GPU="1")
    assert rc == 1 and "no usable GPU" in out
    rc, out = cl.job("06c_rollouts.sbatch", "final_s0")
    assert rc == 1 and "selection.json is missing" in out
    cl.select("selection", step=45000, runs=["final_s1"])
    rc, out = cl.job("06c_rollouts.sbatch", "final_s0")
    assert rc == 1 and "not in" in out
    assert not cl.lines("calls")
    shutil.rmtree(cl.work / "venv")
    rc, out = cl.job("02_diamond.sbatch")
    assert rc == 1 and "setup_farmshare.sh" in out


def test_job_environment(cl):
    s = cl.custom('echo "T=$OMP_NUM_THREADS,$SF_TORCH_THREADS O=$HF_HUB_OFFLINE,$WANDB_MODE W=$WANDB_DIR H=$HF_HOME P=${PYTHONPATH-unset} J=$JEPA_WORK"')
    out = cl.job(s, OMP_NUM_THREADS="64", PYTHONPATH="/bad")[1]
    assert f"T=1,1 O=1,offline W={cl.work} H={cl.work}/cache/hf P=unset J={cl.work}" in out


# ------------------------------------------------------------------------------------------------ submit.sh
def graph(out: str) -> dict[str, tuple[list[str], str]]:
    """{job name: (names it waits for, script and arguments)} from --dry-run output."""
    g = {}
    for line in out.splitlines():
        if line.startswith("sbatch "):
            name, dep = re.search(r"--job-name=(\S+)", line)[1], re.search(r"--dependency=(\S+) --kill-on-invalid-dep=yes", line)
            assert ("--dependency" in line) == bool(dep)
            i = re.search(r"JEPA_CHAIN=(\d+)", line)
            waits = [a or b for a, b in re.findall(r"<([^>]+)>|(singleton)", dep[1])] if dep else []
            g[name + (f"#{i[1]}" if i else "")] = (waits, line.split("slurm/")[1])
            if dep:
                assert re.fullmatch(r"(afterok(:<[^>]+>)+)?,?(singleton)?", dep[1])
    return g


def test_dry_run_data_and_sweep(cl):
    r = cl.submit("data", "--dry-run")
    assert r.returncode == 0, r.stderr
    assert graph(r.stdout) == {"jepa-01-data": ([], "01_data.sbatch"), "jepa-02-diamond": (["jepa-01-data"], "02_diamond.sbatch"),
                               "jepa-03-smoke": (["jepa-01-data"], "03_smoke.sbatch 20000 60000")}
    cl.make_dataset()
    g = graph(cl.submit("sweep", "--dry-run").stdout)
    runs = {f"sweep_p{p}_l{w}" for p in (8, 4) for w in ("0.09", "3", "100")}
    assert set(g) == runs | {"jepa-04b-select"} and set(g["jepa-04b-select"][0]) == runs
    assert g["sweep_p4_l0.09"] == ([], "04_sweep.sbatch sweep_p4_l0.09 4 0.09 20000")
    g = graph(cl.submit("sweep", "--dry-run", SWEEP_PATCHES="8", SWEEP_WEIGHTS="10 30", SWEEP_STEPS="5000", SELECT_ARGS="--some-flag").stdout)
    assert g["jepa-04b-select"][1] == "04b_select.sbatch --some-flag"
    assert set(g) == {"sweep_p8_l10", "sweep_p8_l30", "jepa-04b-select"} and g["sweep_p8_l10"][1].endswith(" 8 10 5000")
    assert not cl.lines("sbatch")


def test_dry_run_final(cl):
    cl.select(), cl.make_diamond()
    g = graph(cl.submit("final", "--dry-run").stdout)
    S = range(3)
    assert len(g) == 3 + 3 + 1 + 3 + 1
    for s in S:
        assert g[f"final_s{s}"] == ([], f"05_train.sbatch final_s{s} {s} 4 3.0 60000")
        assert g[f"jepa-06a-final_s{s}"] == ([f"final_s{s}"], f"06a_validate.sbatch final_s{s}")
        assert g[f"jepa-06c-final_s{s}"] == (["jepa-06b-select"], f"06c_rollouts.sbatch final_s{s}")
    assert g["jepa-06b-select"] == ([f"jepa-06a-final_s{s}" for s in S], "06b_select.sbatch --runs final_s0 final_s1 final_s2")
    assert g["jepa-07-analysis"][0] == ["jepa-06b-select", *(f"jepa-06c-final_s{s}" for s in S)]


def test_chain_links_and_dependents_wait_for_the_last_one(cl):
    cl.select(), cl.make_diamond()
    g = graph(cl.submit("final", "--chain", "3", "--dry-run").stdout)
    for i in (1, 2, 3):
        assert g[f"final_s0#{i}"][0] == ["singleton"]
        assert g[f"jepa-06a-final_s0#{i}"][0] == ["final_s0#3", "singleton"]      # every link waits, not only the first
        assert g[f"jepa-06c-final_s1#{i}"][0] == ["jepa-06b-select", "singleton"]
    assert g["jepa-06b-select"][0] == [f"jepa-06a-final_s{s}#3" for s in range(3)]
    r = cl.submit("final", "--chain", "4")          # 3 stages x 3 seeds x 4 links = 36 GPU jobs
    assert r.returncode == 1 and "36 GPU jobs" in r.stderr and not cl.lines("sbatch")


def test_real_submission_uses_the_returned_ids(cl):
    r = cl.submit("data")
    assert r.returncode == 0 and (cl.repo / "logs").is_dir(), r.stderr
    a, b, c = cl.lines("sbatch")
    assert a == "--parsable --job-name=jepa-01-data slurm/01_data.sbatch"
    assert b == "--parsable --job-name=jepa-02-diamond --dependency=afterok:101 --kill-on-invalid-dep=yes slurm/02_diamond.sbatch"
    assert "--dependency=afterok:101 " in c and "4 of your GPU jobs" in r.stdout


def test_queued_jobs_are_not_submitted_twice_but_are_waited_for(cl):
    cl.make_dataset()
    (cl.fake / "queue").write_text("55 gpu sweep_p8_l3\n9 gpu sweep_p8_l3\n77 normal somebody's other job\n60 normal jepa-02-diamond\n")
    r = cl.submit("sweep", SWEEP_PATCHES="8")
    assert "skipped    sweep_p8_l3: already queued or running as job 55" in r.stdout
    names = [re.search(r"--job-name=(\S+)", x)[1] for x in cl.lines("sbatch")]
    assert names == ["sweep_p8_l0.09", "sweep_p8_l100", "jepa-04b-select"]
    assert set(re.search(r"afterok:(\S+)", cl.lines("sbatch")[-1])[1].split(":")) == {"55", "101", "102"}
    cl.select()
    g = cl.submit("final", "--dry-run").stdout                     # DIAMOND isn't finished, but queued: 06c and 07 wait for it
    assert g.count("afterok:<jepa-06b-select>:60 ") == 3 and "afterok:60:<jepa-06b-select>:<jepa-06c-final_s0>" in g


def test_refusals_come_before_any_submission(cl):
    def refused(text, *args, **env):
        r = cl.submit(*args, **env)
        assert r.returncode != 0 and text in r.stderr and not cl.lines("sbatch"), (r.stdout, r.stderr)
    refused("submit.sh data", "sweep")
    refused("submit.sh data", "03")
    refused("submit.sh sweep", "final")
    cl.select()
    refused("found 0 of 320", "final")                             # would otherwise fail after hours of training
    refused("unknown stage", "everything")
    refused("unknown option", "data", "--chian")
    refused("needs a number", "data", "--chain")
    refused("squeue failed", "data", FAKE_NO_SQUEUE="1")
    refused("not a number", "sweep", SWEEP_WEIGHTS="0.09,3")
    assert cl.submit("data", "--dry-run", FAKE_NO_SQUEUE="1").returncode == 0
    assert cl.submit().returncode == 2
    shutil.rmtree(cl.work / "venv")
    refused("setup_farmshare.sh", "data")


def test_fewer_seeds_reach_the_selection(cl):
    cl.select(), cl.make_diamond()
    g = graph(cl.submit("final", "--dry-run", FINAL_SEEDS="0 1", SELECT_ARGS="--allow-missing").stdout)
    assert g["jepa-06b-select"] == (["jepa-06a-final_s0", "jepa-06a-final_s1"], "06b_select.sbatch --runs final_s0 final_s1 --allow-missing")
    assert g["jepa-07-analysis"][0] == ["jepa-06b-select", "jepa-06c-final_s0", "jepa-06c-final_s1"]


def test_seeds_that_differ_from_the_queued_jobs_are_refused(cl):
    """Skipping what is queued would do nothing for a dropped seed, and leave an added one out of the selection."""
    def queue(seeds, *more):
        names = [n.format(s) for s in seeds for n in ("final_s{}", "jepa-06a-final_s{}", "jepa-06c-final_s{}")] + list(more)
        (cl.fake / "queue").write_text("".join(f"{50 + i} gpu {n}\n" for i, n in enumerate(names)))
    def refused(jobs, **env):
        r = cl.submit("final", **env)
        assert r.returncode == 1 and f"for j in {jobs}; do scancel" in r.stderr and not cl.lines("sbatch"), (r.stdout, r.stderr)
    cl.select(), cl.make_diamond()
    late = ("jepa-06b-select", "jepa-07-analysis")
    queue([0, 1, 2], *late)
    assert "sbatch" not in cl.submit("final", "--dry-run").stdout          # the same command again: nothing to add, no refusal
    refused("final_s2 jepa-06a-final_s2 jepa-06b-select jepa-06c-final_s0 jepa-06c-final_s1 jepa-06c-final_s2 jepa-07-analysis", FINAL_SEEDS="0 1")
    queue([0, 1], *late)
    refused("jepa-06b-select jepa-06c-final_s0 jepa-06c-final_s1 jepa-07-analysis")
    (cl.fake / "queue").write_text("50 gpu final_s0\n51 gpu final_s1\n52 gpu jepa-06a-final_s0\n53 gpu jepa-06a-final_s1\n")   # after cancelling
    r = cl.submit("final", FINAL_SEEDS="0 1")
    select, *_, analysis = cl.lines("sbatch")
    assert r.returncode == 0 and "--dependency=afterok:52:53 " in select and select.endswith("--runs final_s0 final_s1") and len(cl.lines("sbatch")) == 4
    assert "--dependency=afterok:101:102:103 " in analysis
    (cl.fake / "sbatch").unlink()
    (cl.fake / "queue").write_text("70 gpu jepa-06c-final_s2\n71 gpu jepa-06c-final_s1\n72 normal jepa-07-analysis\n")
    for s in range(3):
        cl.trained(f"final_s{s}")
    refused("jepa-06c-final_s2 jepa-07-analysis", FINAL_SEEDS="0 1")       # 06b is done, so seed 1's job may go on
    # Seed 2 is trained and validated, so only the comment tells that the queued jobs leave it out
    cl.rollouts("VAL", "real", "real", 1)
    for s in range(3):
        cl.rollouts("VAL", "jepa_latent", f"final_s{s}@0060000", 1)
    (cl.fake / "queue").write_text("70 gpu jepa-06c-final_s0\n71 gpu jepa-06c-final_s1\n72 normal jepa-07-analysis\n")
    refused("jepa-07-analysis", FAKE_COMMENT="seeds 0 1")
    r = cl.submit("final", "--dry-run", FAKE_COMMENT="seeds 0 1", FINAL_SEEDS="1 0")
    assert r.returncode == 0 and set(graph(r.stdout)) == {"jepa-06b-select"} and "--comment=seeds 0 1" in r.stdout


def test_nothing_is_decided_while_one_of_our_jobs_is_ending(cl):
    """A cancelled job stays in the queue for a moment. A new job that waits for it would be cancelled with it."""
    cl.make_dataset()
    (cl.fake / "queue").write_text("55 gpu sweep_p8_l3\n56 normal other\n")
    r = cl.submit("04b", FAKE_ENDING="sweep_p8_l3")
    assert r.returncode == 1 and "just ending" in r.stderr and not cl.lines("sbatch")
    assert cl.submit("04b", FAKE_ENDING="other").returncode == 0

def test_finished_gpu_jobs_are_not_queued_again(cl):
    cl.select(), cl.make_diamond(), cl.rollouts("VAL", "real", "real", 5)
    names = lambda: set(graph(cl.submit("final", "--dry-run").stdout))
    late = {"jepa-06b-select", *(f"jepa-06c-final_s{s}" for s in range(3)), "jepa-07-analysis"}
    for s in range(3):
        cl.trained(f"final_s{s}", val=5 if s else 4)               # seed 0 lacks one validation rollout
    assert names() == late | {"jepa-06a-final_s0"}
    cl.rollouts("VAL", "jepa_latent", "final_s0@0060000", 5)
    assert names() == late
    cl.select("selection", step=60000, runs=[f"final_s{s}" for s in range(3)])
    seven = ("jepa_real", "jepa_latent", "jepa_pixel", "jepa_oncetrip", "jepa_noise", "ruler_frozen", "ruler_average")
    for s in range(3):
        (cl.work / f"runs/final_s{s}/eval/0060000/decoder.json").touch()
        for name, dia in (("P20", ["orig"]), ("R20", [])):
            for arm in seven:
                cl.rollouts(name, arm, f"final_s{s}@0060000", 20)
            for r in dia + [f"r{k}" for k in range(8)]:
                cl.rollouts(name, "diamond_ruler", f"final_s{s}@0060000+{r}", 20)
    r = cl.submit("final", "--dry-run")
    g = graph(r.stdout)
    assert set(g) == {"jepa-06b-select", "jepa-07-analysis"} and "finished   jepa-06c-final_s2" in r.stdout
    assert g["jepa-07-analysis"][0] == ["jepa-06b-select"]          # never beside it: it would read the old choice
    (cl.work / "rollouts/R20/jepa_noise/final_s1@0060000/s3_t0.npz").unlink()
    assert names() == {"jepa-06b-select", "jepa-06c-final_s1", "jepa-07-analysis"}
    shutil.rmtree(cl.work / "runs/final_s1")                        # to train it anew, but the test sets were scored with it
    r = cl.submit("final")
    assert r.returncode == 1 and "already scored" in r.stderr and "rm -r " in r.stderr and not cl.lines("sbatch")


def test_other_settings_than_the_existing_runs_are_refused_at_submission(cl):
    def refused(text, *args, **env):
        r = cl.submit(*args, **env)
        assert r.returncode != 0 and text in r.stderr and not cl.lines("sbatch"), (r.stdout, r.stderr)
    cl.select(), cl.make_diamond(), cl.make_dataset()
    cl.trained("final_s0", steps=30000)
    refused("final_s0 exists with other settings", "final")
    assert cl.submit("final", "--dry-run", FINAL_STEPS="30000").returncode == 0
    cl.trained("sweep_p8_l3", 8, 3.0, 10000)
    refused("another length", "sweep", SWEEP_PATCHES="8", SWEEP_WEIGHTS="30")
    r = cl.submit("sweep", "--dry-run", SWEEP_STEPS="10000")
    assert r.returncode == 0 and len(graph(r.stdout)) == 7          # trained, but not validated yet, so its job still has work to do
    cl.select(patch=8, sigreg_weight=3.0, score=-0.01, table=[])
    refused("no sweep run beats the average guess", "final", FINAL_SEEDS="1")
    assert cl.submit("final", "--dry-run", FINAL_SEEDS="1", FINAL_ANYWAY="1").returncode == 0


def test_a_queued_selection_never_misses_an_extra_run(cl):
    cl.make_dataset()
    (cl.fake / "queue").write_text("55 gpu sweep_p8_l3\n60 normal jepa-04b-select\n")
    r = cl.submit("sweep", SWEEP_PATCHES="8", SWEEP_WEIGHTS="30")
    assert r.returncode == 1 and "scancel --name=jepa-04b-select" in r.stderr and not cl.lines("sbatch")
    (cl.fake / "queue").write_text("55 gpu sweep_p8_l3\n")
    r = cl.submit("sweep", SWEEP_PATCHES="8", SWEEP_WEIGHTS="30")
    assert "WARNING    sweep_p4_l100" in r.stdout and "WARNING    sweep_p8_l3 " not in r.stdout
    assert set(re.search(r"afterok:(\S+)", cl.lines("sbatch")[-1])[1].split(":")) == {"55", "101"}


def test_a_queued_sweep_selection_blocks_what_depends_on_it(cl):
    cl.make_dataset(), cl.make_diamond(), cl.select()
    (cl.fake / "queue").write_text("55 gpu sweep_p8_l30\n60 normal jepa-04b-select\n")
    r = cl.submit("final")                                          # would train with the old choice
    assert r.returncode == 1 and "the choice may change" in r.stderr and not cl.lines("sbatch")
    assert "skipped    jepa-04b-select" in cl.submit("04b").stdout
    r = cl.submit("04b", SELECT_ARGS="--allow-missing")             # skipping would drop the argument
    assert r.returncode == 1 and "scancel --name=jepa-04b-select" in r.stderr and not cl.lines("sbatch")


@pytest.mark.parametrize("steps, given", [("30_000", "30000"), ("30000", "30000"), ("3e4", None)])
def test_the_length_of_a_run_is_read_whole_or_refused(cl, steps, given):
    cl.make_dataset(), cl.steps(sweep=steps)
    r = cl.submit("sweep", "--dry-run")
    if given:
        assert graph(r.stdout)["sweep_p8_l3"][1].endswith(f" 8 3 {given}")
    else:
        assert r.returncode == 1 and "whole number" in r.stderr


def test_probe_answers_the_requeue_question_even_if_pytorch_is_slow(cl):
    (cl.work / "venv/bin/python").write_text('#!/bin/bash\ntouch "$FAKE/ready"; sleep 1; echo "SPEED slow"\n')
    for f in ("nvidia-smi", "curl"):
        (cl.fake / "bin" / f).write_text("#!/bin/bash\n"), (cl.fake / "bin" / f).chmod(0o755)
    (cl.fake / "bin/sleep").write_text('#!/bin/bash\n[ "$1" -lt 60 ] && exec /bin/sleep "$1"\nexit 0\n'), (cl.fake / "bin/sleep").chmod(0o755)
    rc, out = cl.job("00_probe.sbatch", sig=signal.SIGUSR1)
    assert "SPEED slow" in out and "requeue rc=0" in out and cl.lines("scontrol") == ["requeue 7"], out


def test_a_refusal_by_slurm_stops_the_submission(cl):
    r = cl.submit("data", FAKE_SBATCH_FAILS_AT="2")
    assert r.returncode == 1 and "refused jepa-02-diamond" in r.stderr and len(cl.lines("sbatch")) == 2


def test_every_piece_can_be_submitted_alone(cl):
    cl.make_dataset(), cl.make_diamond(), cl.select()
    n = {"00": 1, "01": 1, "02": 1, "03": 1, "04": 6, "04b": 1, "05": 3, "06a": 3, "06b": 1, "06c": 3, "07": 1}
    for stage, jobs in n.items():
        r = cl.submit(stage, "--dry-run")
        assert r.returncode == 0 and len(graph(r.stdout)) == jobs, (stage, r.stderr)
        assert "--dependency" not in r.stdout


# ------------------------------------------------------------------------------------------------ one job for everything
@pytest.fixture
def worker(cl):
    """run(...) -> (exit code, output) of a worker job. The smoke test, which needs a real training, counts as done."""
    cl.make_dataset(), cl.make_diamond(), cl.select()
    cl.select("selection", step=60000, runs=[f"final_s{s}" for s in range(3)])
    cl.tasks = cl.work / "tasks"
    cl.tasks.mkdir()
    (cl.tasks / "jepa-03-smoke.done").touch()
    (cl.fake / "queue").write_text("7 normal jepa-worker-long\n8 normal jepa-worker-normal\n")
    cl.run = lambda **kw: cl.job("worker.sbatch", JEPA_POLL="1", **kw)
    cl.training = lambda **todo: (cl.fake / "plan.json").write_text(json.dumps({f"--run {k} --set": v for k, v in todo.items()}))
    return cl


def stages(cl) -> list[str]:
    """The calls in short form: "train sweep_p8_l3", "rollout final_s0 P20", "tracking_eval sweep", ..."""
    out = []
    for c in cl.lines("calls"):
        w = c.replace("jepa_pilot.", "").split()
        keys = ("--run", "--stage", "--set") if w[0] == "rollout" else ("--run", "--stage")
        out.append(" ".join([w[0], *(w[w.index(k) + 1] for k in keys if k in w)]))
    return out


SWEEPS = [f"sweep_p{p}_l{w}" for p in (8, 4) for w in ("0.09", "3", "100")]


def test_one_worker_does_everything_in_order(worker):
    rc, out = worker.run()
    S = [f"final_s{s}" for s in range(3)]
    want = [x for r in SWEEPS for x in (f"train {r}", f"probes {r}", f"rollout {r} VAL")] + ["tracking_eval sweep"] + [f"train {r}" for r in S] + \
        [x for r in S for x in (f"probes {r}", f"rollout {r} VAL")] + ["tracking_eval final"] + \
        [x for r in S for x in (f"decoder {r}", f"rollout {r} P20")] + ["tracking_eval", "spectral_eval", "figures"]
    assert rc == 0 and "ALL DONE" in out and stages(worker) == want, out
    calls = worker.lines("calls")
    assert "jepa_pilot.train --config configs/final.toml --run final_s1 --set train.seed=1 model.patch=4 train.sigreg_weight=3.0 train.steps=60000" in calls
    assert "jepa_pilot.tracking_eval select --stage final --force --runs final_s0 final_s1 final_s2" in calls
    assert not list(worker.tasks.glob("*.owner")) and not list(worker.tasks.glob("*.mutex")) and not worker.lines("scontrol")
    assert "RUN python -m jepa_pilot.decoder" in (worker.repo / "logs/jepa-06c-final_s2-7.out").read_text()
    assert worker.run()[0] == 0 and worker.lines("calls") == calls             # a late worker finds nothing to do
    assert "done: " in (out := status(worker)) and "jepa-07-analysis" in out


def test_a_worker_saves_when_warned_and_continues(worker):
    worker.training(sweep_p8_l3=["save"])
    rc, out = worker.run(sig=signal.SIGUSR1)
    assert rc == 85 and worker.lines("scontrol") == ["requeue 7"] and stages(worker)[-1] == "train sweep_p8_l3", out
    assert not list(worker.tasks.glob("*.owner")) and not list(worker.tasks.glob("*.failed"))
    n = len(worker.lines("calls"))
    rc, out = worker.run()
    assert rc == 0 and stages(worker)[n:][:2] == ["train sweep_p8_l3", "probes sweep_p8_l3"], out


def test_a_failure_gets_a_second_try_and_then_the_rest_goes_on(worker):
    worker.training(sweep_p8_l100=[1], sweep_p4_l3=[1, 1], final_s1=[3, 3])
    rc, out = worker.run()
    got = stages(worker)
    assert rc == 0 and [got.count(f"train {r}") for r in ("sweep_p8_l100", "sweep_p4_l3", "final_s1", "final_s2")] == [2, 2, 2, 1], out
    calls = worker.lines("calls")
    assert "jepa_pilot.tracking_eval select --stage sweep --force --allow-missing" in calls
    assert "jepa_pilot.tracking_eval select --stage final --force --runs final_s0 final_s2" in calls and "decoder final_s1" not in got
    assert "failed: final_s1: " in status(worker) and "exit code 3" in status(worker)


def test_a_worker_stops_where_the_plan_says_so(worker):
    worker.select(patch=8, sigreg_weight=3.0, score=-0.01)
    rc, out = worker.run()
    assert rc == 1 and "beats the average guess" in out and "train final_s0" not in stages(worker), out
    assert worker.run(FINAL_ANYWAY="1")[0] == 0


def test_a_broken_smoke_test_does_not_waste_the_gpu(worker):
    (worker.tasks / "jepa-03-smoke.done").unlink()
    rc, out = worker.run()
    assert rc == 0 and (worker.tasks / "jepa-03-smoke.failed").read_text().count("\n") == 2, out


def test_two_workers_share_the_tasks(worker):
    stage = worker.fake / "stage.py"
    stage.write_text(stage.read_text().replace("act = 0\n", "act = 0\ntime.sleep(0.2)\n", 1))
    ps = [worker.start("worker.sbatch", JEPA_POLL="1", SLURM_JOB_ID=i) for i in "78"]
    outs = [p.communicate(timeout=100)[0] for p in ps]
    assert [p.returncode for p in ps] == [0, 0], outs
    got = stages(worker)
    assert len(got) == len(set(got)) and all(o.count("TASK") > 6 for o in outs), outs
    assert got.index("tracking_eval sweep") > max(got.index(f"rollout {r} VAL") for r in SWEEPS)
    assert got[-3:] == ["tracking_eval", "spectral_eval", "figures"] and sum("gives its GPU back" in o for o in outs) == 1


def test_a_task_is_taken_over_only_from_a_dead_worker(worker):
    (worker.tasks / "sweep_p8_l0.09.owner").write_text("8\n")              # job 8 is running
    p = worker.start("worker.sbatch", JEPA_POLL="1")
    for _ in range(200):
        if "train sweep_p4_l100" in stages(worker):
            break
        time.sleep(0.1)
    time.sleep(2)
    assert "train sweep_p8_l0.09" not in stages(worker) and "tracking_eval sweep" not in stages(worker) and p.poll() is None
    (worker.fake / "queue").write_text("7 normal jepa-worker-long\n")
    out = p.communicate(timeout=60)[0]
    assert p.returncode == 0 and "waiting for the sweep runs of another worker" in out and stages(worker).count("train sweep_p8_l0.09") == 1, out


def test_workers_go_to_every_queue_and_exclude_the_other_stages(cl):
    assert "submit.sh data" in cl.submit("all").stderr
    (cl.fake / "queue").write_text("5 normal jepa-01-data\n6 normal jepa-02-diamond\n")          # it waits for the data by itself
    r = cl.submit("all")
    a, b, c = cl.lines("sbatch")
    assert r.returncode == 0 and a == "--parsable --job-name=jepa-worker-long --partition=normal --qos=long --time=2-00:00:00 slurm/worker.sbatch"
    assert "--qos=normal" in c and "--partition=gpu --qos=gpu --time=1-00:00:00" in b
    (cl.fake / "queue").write_text("7 normal jepa-worker-long\n")
    cl.make_dataset(), cl.select(), cl.make_diamond()
    for stage in ("sweep", "final", "03", "07"):
        r = cl.submit(stage)
        assert r.returncode == 1 and "jepa-worker-long is queued" in r.stderr
    assert set(graph(cl.submit("data", "--dry-run").stdout)) == {"jepa-01-data", "jepa-02-diamond"}
    (cl.fake / "queue").write_text("9 gpu jepa-03-smoke\n")
    r = cl.submit("all")
    assert r.returncode == 1 and "scancel --name=jepa-03-smoke" in r.stderr and len(cl.lines("sbatch")) == 3


# ------------------------------------------------------------------------------------------------ status.sh
def status(cl, **env):
    r = subprocess.run(["bash", cl.repo / "slurm" / "status.sh"], cwd="/", env=cl.env | env, text=True, capture_output=True, timeout=60)
    assert r.returncode == 0 and not r.stderr, r.stderr
    return r.stdout


def test_status_reports_and_hides_personal_details(tmp_path):
    cl = Cluster(tmp_path / "home" / "users" / "jdoe")
    home = {"HOME": str(tmp_path / "home/users/jdoe"), "USER": "jdoe"}
    out = status(cl, **home)                                       # nothing exists yet
    assert "missing boxing.h5" in out and "no accounting" in out and "missing h1.json" in out

    cl.make_dataset(), cl.make_diamond()
    row = {"step": 20000, "skill": 0.31234, "skill_agent": 0.2, "skill_random": 0.4, "beats_average_4_13": False, "p_4_13": 0.21, "gates_note": "rank 5 LOW"}
    cl.select(patch=4, sigreg_weight=3.0, warning="nothing works", table=[{"run": f"sweep_{i}", **row} for i in range(14)])
    (cl.fake / "sacct").write_text("7|final_s0|COMPLETED|00:10:00|0:0|gpu01\n8|other|FAILED|00:10:00|1:0|gpu01\n")
    (cl.fake / "queue").write_text("55 gpu sweep_p8_l3\n77 normal other\n")
    run = cl.work / "runs" / "sweep_p8_l3"
    (run / "eval/0010000").mkdir(parents=True)
    for f in ("DONE", "last.pt", "step_0010000.pt", "step_0020000.pt", "eval/0010000/probe.npz"):
        (run / f).touch()
    (run / "log.csv").write_bytes(b"step,pred,sigreg\r\n50,1.0,2.0\r\n100,0.5,1.5\r\n")
    for step in (10000, 20000):
        d = cl.work / "rollouts/VAL/jepa_latent" / f"sweep_p8_l3@{step:07d}"
        d.mkdir(parents=True)
        for t in (0, 64, 128):
            (d / f"s20000_t{t}.npz").touch()
    (cl.repo / "results/h1.json").write_text(json.dumps({"P20": {"verdict": "H1 not supported", "p": 0.4}}))
    logs = cl.repo / "logs"
    logs.mkdir()
    (logs / "final_s0-3.out").write_text("ValueError: old problem\n")
    os.utime(logs / "final_s0-3.out", (1, 1))
    (logs / "final_s0-12.out").write_text("all fine\n")
    (logs / "final_s1-13.out").write_text(
        f"Traceback (most recent call last):\nFileNotFoundError: {cl.work}/x /home/users/jdoe/y jdoe@stanford.edu for jdoe\n")
    out = status(cl, **home)
    assert "55 sweep_p8_l3 PENDING" in out and "QOSMaxJobsPerUserLimit" in out and "77 other" not in out and "\r" not in out
    assert "7 final_s0 COMPLETED" in out and "8 other" not in out and "no accounting" not in out
    assert "sweep_13 step 20000: skill 0.312, beats the average guess at steps 4-13: False (p 0.21); rank 5 LOW" in out and "nothing works" in out
    assert "P20/diamond: r0 20, r1 20" in out and "VAL/jepa_latent: sweep_p8_l3 6(2 ckpt)" in out
    assert "sweep_p8_l3: DONE, 2 kept checkpoints" in out and "1 probes, 0 decoders" in out
    assert "log.csv: step=100 pred=0.5 sigreg=1.5" in out
    assert "'patch': 4" in out and "P20.verdict=" in out and "H1 not supported" in out
    assert "FileNotFoundError: WORK/x ~/y <e-mail> for USER" in out and "old problem" not in out
    assert "jdoe" not in out and str(tmp_path) not in out and "@stanford" not in out


# ------------------------------------------------------------------------------------------------ smoke test job
TRAINER = r'''
import csv, json, os, signal, sys, time
from pathlib import Path
import torch
a = sys.argv
if a[1] != "jepa_pilot.train" or "smoke_eval" in a: sys.exit(a[1] == os.environ.get("BREAKS"))
run = Path(os.environ["JEPA_WORK"]) / "runs" / a[a.index("--run") + 1]
run.mkdir(parents=True, exist_ok=True)
last, log, stop = run / "last.pt", run / "log.csv", []
step = torch.load(last)["step"] if last.exists() and not os.environ.get("FORGETS") else 0
signal.signal(signal.SIGUSR1, lambda *_: stop.append(1))
if not log.exists(): log.write_text("time,step,loss\n")
while not stop:
    time.sleep(0.002); step += 1
    if step % 50 == 0:
        with open(log, "a") as f: f.write(f"0,{step},1.0\n")
torch.save({"step": step}, last); sys.exit(85)
'''


@pytest.mark.slow
def test_smoke_job_measures_speed_and_proves_the_resume(cl):
    (cl.fake / "stage.py").write_text(TRAINER)
    py = cl.work / "venv/bin/python"
    py.write_text(py.read_text().replace(" -S ", " "))
    rc, out = cl.job("03_smoke.sbatch", "20000", "60000", SMOKE_SECONDS="6")
    assert rc == 0 and "SMOKE_OK" in out, out
    speeds = [float(x) for x in re.findall(r"SMOKE patch=[84] steps_per_s=(\S+) resume=ok", out)]
    assert len(speeds) == 2 and all(250 < s < 550 for s in speeds), out        # 2 ms per step plus overhead
    hours = float(re.search(r"04 sweep \S+ h per run .*? ([\d.]+) h for 3 seeds", out)[1])
    assert abs(hours - 3 * 60000 / speeds[0] / 3600) < 0.06
    assert [x for x in re.findall(r"SMOKE \d+ s: (\S+)", out)] == [f"jepa_pilot.{m}" for m in ("train", "probes", "rollout", "decoder")]
    rc, out = cl.job("03_smoke.sbatch", "20000", "60000", SMOKE_SECONDS="6", BREAKS="jepa_pilot.decoder")
    assert rc == 1 and "failed: python -m jepa_pilot.decoder" in out and "SMOKE_OK" not in out, out
    rc, out = cl.job("03_smoke.sbatch", "20000", "60000", SMOKE_SECONDS="6", FORGETS="1")   # restarts from step 0 without an error
    assert rc == 1 and "resume failed" in out, out
