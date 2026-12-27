# JEPA pilot: does a latent world model fail like DIAMOND?

DIAMOND predicts the next Atari frame in **pixels**. [Project 1](https://github.com/jacob-melendez/understanding-world-models) showed how
it fails on Boxing: the player drifts off its true path, and fine detail (the high spatial frequencies) goes first.

LeWorldModel (LeWM) is a JEPA. It predicts in a **latent space** and never sees its own pixels. This pilot trains it on the same game and
gives it the same actions for 500 steps:

| | Question |
|---|---|
| **H1** | Does it keep track of the player better than DIAMOND, and better than always guessing the average position? |
| **H2** | Decoded to pixels, do its rollouts keep more high-frequency power than DIAMOND's, while the player still moves? |
| **H3** | Does the same model get worse when its predictions are decoded and re-encoded at every step? |

**Status: nothing is trained yet, so there are no results.** The code and the job scripts exist. The full plan, with the statistics and the
limits, is in [docs/PLAN.md](docs/PLAN.md).

## Run it on FarmShare

FarmShare allows only coursework and **unsponsored** research. This project is unsponsored. If it becomes grant-funded, it has to move.

You need a SUNet ID and Duo. You type the commands; Slurm does the rest. After each step, paste the output of `status.sh` back into the chat.

### 1. Log in and get the code

```bash
ssh SUNETID@login.farmshare.stanford.edu
```

```bash
git clone https://github.com/jacob-melendez/jepa-pilotq.git && cd jepa-pilotq
```

### 2. Install

This runs on the login node and submits no jobs. It installs Python and the packages, clones Project 1 and DIAMOND, and downloads DIAMOND's
weights. Large files go to scratch if it works, else to `~/jepa`. It is safe to run again. Estimate: 10–20 minutes.

```bash
bash setup_farmshare.sh
```

### 3. Check a GPU node

```bash
bash slurm/submit.sh probe
```

The job runs for about 12 minutes, plus the wait. Then:

```bash
bash slurm/status.sh
```

- `REQUEUE_WORKS`: jobs can restart themselves. Use the commands below as they are.
- `REQUEUE_REFUSED`: add `--chain 3` to the `data`, `sweep` and `final` commands. See [If something stops](#if-something-stops).
- `WORK_MISSING`: GPU nodes can't see the large files. Paste the output back before going on.
- None of the `REQUEUE` lines: the job ended too early. Submit it again.

**Paste back:** the whole status block.

### 4. Data, DIAMOND and the smoke test

```bash
bash slurm/submit.sh data
```

The smoke test trains with the real settings, stops, resumes, and measures the speed. Then it runs the probes, rollouts and decoder once on the GPU.

**Paste back:** the status block, once `SMOKE_OK` appears in it. Its `SMOKE` lines give the real hours for the next two steps, at patch 8
and patch 4. The length of the runs is settled here. To change it, edit `steps` in `configs/sweep.toml` or
`configs/final.toml` before the first submission, so that every later command uses the same number.

### 5. Sweep

Six short runs: patch 8 and 4, each with SIGReg weight 0.09, 3 and 100. Then a job picks the best one on validation episodes.

```bash
bash slurm/submit.sh sweep
```

**Paste back:** the status block, once `selection_sweep.json` appears in it. Check the choice before going on, because the final runs use it.
If no run beats the average guess, `submit.sh final` refuses.

### 6. Final runs and analysis

Three seeds, then validation, the choice of one checkpoint step, the decoder, the test sets, and the analysis.

```bash
bash slurm/submit.sh final
```

**Paste back:** the status block, once `h1.json` and `h2.json` appear in it.

### 7. Get the results

Run this on your laptop, in your copy of the repository. It copies tables, the figure and the GIF, not the weights.

```bash
rsync -av SUNETID@dtn.farmshare.stanford.edu:jepa-pilotq/results/ results/
```

Then commit `results/` from the laptop.

## What each stage makes

Everything large is under `$WORK`, the folder that `setup_farmshare.sh` prints. **All times are estimates** until the smoke test has run, and none
of them include the wait in the queue: from 10 minutes at night to several hours at midday.

| Job | Node | Makes | Time (estimate) |
|---|---|---|---|
| `00` | GPU | A log: hardware, internet, requeue test, first speed test | 12 min |
| `01` | CPU | Project 1's 20 rollouts (P20), 100k training steps, the average-position baseline, 20 random-action sequences (R20) | about 1 h |
| `02` | CPU | 8 DIAMOND runs on each P20 and R20 sequence | 1–2 h |
| `03` | GPU | A log: training speed, resume test, projected hours, one pass through probes, rollouts and decoder | 25 min |
| `04` | GPU, 6 jobs | Sweep runs with probes and validation rollouts | 2–5 GPU-hours in total |
| `04b` | CPU | `results/selection_sweep.json`: patch size and SIGReg weight | minutes |
| `05` | GPU, 3 jobs | Final models `final_s0`, `final_s1`, `final_s2` | 1–4 GPU-hours in total at patch 8, 4–16 at patch 4 |
| `06a` | GPU, 3 jobs | Probes and validation rollouts for every kept checkpoint | 06a and 06c together: 2–4 GPU-hours |
| `06b` | CPU | `results/selection.json`: one checkpoint step for all seeds | minutes |
| `06c` | GPU, 3 jobs | Decoder and all rollouts on P20 and R20 | see 06a |
| `07` | CPU | `results/h1.json`, `h2.json`, tables, figure, GIF | under 1 h |

Only 4 of your GPU jobs run at once, and 32 may be queued. The rest wait with the reason `QOSMaxJobsPerUserLimit`, which is normal.

`submit.sh` also takes a single job number. This shows what a stage would submit, without submitting it:

```bash
bash slurm/submit.sh final --dry-run
```

An extra sweep run at another weight, followed by a new selection:

```bash
SWEEP_PATCHES=8 SWEEP_WEIGHTS=30 bash slurm/submit.sh sweep
```

`selection_sweep.json` already exists from the first choice, so wait until job `04b` has left the queue before the final stage.

## If something stops

**Jobs continue by themselves.** A GPU job asks for 4 hours. Ten minutes before the end Slurm warns it; it saves, goes back into the queue and
continues later. Training also saves every 10 minutes, in case a node fails.

**After an error or a cancelled job,** fix the cause and submit the same stage again. Finished GPU jobs aren't queued again, unfinished runs continue,
and jobs that are still queued aren't submitted twice. `status.sh` shows the last lines of every log with an error.

```bash
bash slurm/submit.sh final
```

If only the analysis failed, this is enough:

```bash
bash slurm/submit.sh 07
```

**If one run can't finish** (its log says `not finite`, or there is no time for it), submitting again won't help. Go on without it; the selection file
records what is missing. If the run itself is still queued, cancel it first (command below). If jobs that wait for it are queued, `submit.sh` refuses and
prints the `scancel` command to use. For the sweep:

```bash
SELECT_ARGS=--allow-missing bash slurm/submit.sh 04b
```

For the final runs, for example without seed 2:

```bash
FINAL_SEEDS="0 1" bash slurm/submit.sh final
```

**To train a run anew,** delete its folder in `$WORK/runs`. Its validation rollouts are then deleted too. If the test sets were already scored with the
old model, `submit.sh` refuses and prints what to delete by hand.

**If FarmShare refuses requeueing,** submit a chain. Each job continues the one before, and the next stage waits for the last. Links that aren't
needed finish at once.

```bash
bash slurm/submit.sh final --chain 3
```

**To cancel** one run (this includes all links of its chain):

```bash
scancel --name=final_s0
```

**Don't run `git pull` while jobs are queued or running.** They use the code in this folder at the moment they start.

**Scratch deletes files that haven't changed for 90 days.** Copy `results/` out when a stage is done.

## Training curves in W&B

Every run writes `log.csv` and `probes.csv`. W&B logs offline, because GPU jobs don't rely on internet. To upload the runs, on a login node:

```bash
"$(cat .work_path)/venv/bin/wandb" login
```

```bash
find "$(cat .work_path)/runs" -type d -name 'offline-run-*' -exec "$(cat .work_path)/venv/bin/wandb" sync {} +
```

## Tests on a laptop

Linux on x86-64, without a GPU. Large files go into `work/`.

```bash
JEPA_CPU=1 JEPA_WORK=$PWD/work bash setup_farmshare.sh
```

The fast tests:

```bash
work/venv/bin/python -m pytest -m "not slow"
```

All tests, including those that run the emulator and DIAMOND:

```bash
work/venv/bin/python -m pytest
```

## Layout

```
jepa_pilot/          the code; vendor/lewm/ is LeWM's model, unchanged
configs/             base.toml (shared settings), sweep.toml, final.toml, tiny.toml (tests)
slurm/               submit.sh, status.sh and one script per job
docs/PLAN.md         questions, statistics, schedule, limits
docs/interfaces.md   file formats and commands
results/             small tables and figures; p20_actions.npz holds Project 1's action sequences
tests/
```

## Credits and licences

- **LeWorldModel**: model code by Lucas Maes and co-authors, MIT. Copied from commit `8edfeb3`; see [its licence](jepa_pilot/vendor/lewm/LICENSE).
- **[DIAMOND](https://github.com/eloialonso/diamond)**: world model, agent and weights by Eloi Alonso and co-authors, MIT. Downloaded during setup, not included here.
- **[Project 1](https://github.com/jacob-melendez/understanding-world-models)**: the spectral and tracking code and the 20 paired rollouts, MIT. Also downloaded during setup.
- This repository: MIT, see [LICENSE](LICENSE).
