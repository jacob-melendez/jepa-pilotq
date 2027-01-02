# JEPA pilot: does a latent world model fail like DIAMOND?

[DIAMOND](https://github.com/eloialonso/diamond) is a world model that predicts the next Atari frame in **pixels**. An
[earlier project](https://github.com/jacob-melendez/understanding-world-models) showed how it fails on Boxing: the player drifts off its
true path, and fine detail (the high spatial frequencies) is lost first.

[LeWorldModel](https://github.com/lucas-maes/le-wm) (LeWM) is a JEPA. It predicts in a **latent space** and never sees its own pixels. This
pilot trains it on the same game, gives it the same actions for 500 steps, and asks:

| | Question |
|---|---|
| **H1** | Does it keep track of the player better than DIAMOND, and better than always guessing the average position? |
| **H2** | Decoded to pixels, do its rollouts keep more high-frequency power than DIAMOND's, while the player still moves? |
| **H3** | Does the same model get worse when its predictions are decoded and re-encoded at every step? |

The design, statistics and limits are in [docs/PLAN.md](docs/PLAN.md).

## Results

**On Boxing with random actions, the JEPA tracks the player better than the average guess, but not better than DIAMOND. Whether it keeps more
fine detail couldn't be tested.** The one-page note is [docs/NOTE.md](docs/NOTE.md) ([PDF](docs/NOTE.pdf)).

| | Random actions (R20) | The earlier project's sequences (P20) |
|---|---|---|
| **H1** | Not supported. Better than the average guess in 20 of 20 sequences. Worse than DIAMOND in 15 of 20, but not significantly (p = 0.20) | Not supported. Not shown to beat either |
| **H2** | Not testable. The decoder puts fine detail in the wrong places even on real frames, DIAMOND's known fade hardly shows through it, and one model's predicted player moves too little | Not testable, for the first two reasons |
| **H3** | Not supported. Pixel feedback does harm, but not shown to be more than equally large errors from another sequence | Not supported |

H1 and H3 use calibrated errors: each prediction is first shrunk towards the average position. Without that, the JEPA beats the average guess in
13 of 20 R20 sequences, which isn't significant. "Not supported" doesn't mean the models are equal. One of the three trained models can't encode
the player's vertical position, and none reached the planned probe accuracy.

![Tracking skill, the 4 px rule, and band order](results/figure.png)

*(a) Tracking skill over time, with 95% intervals. (b) P20: first step of 10 in a row with the player more than 4 px off. The average guess does
best here, so this rule can't rank models. (c) P20: error of each frequency band relative to chance, for the decoded JEPA and for a control made of
real frames with misplaced boxers. Dots are the median step where a rollout stays above half of chance, so they need not lie on the curves.*

![Real game, DIAMOND and decoded JEPA side by side](results/rollout.gif)

*P20 sequence 1016, the one with the median JEPA error, with the first of the three JEPA models. After four real frames, both models get only the
actions.*

## Installation

Requires Linux on x86-64. The setup script installs Python and the packages, clones the earlier project and DIAMOND, and downloads DIAMOND's
weights.

```bash
git clone https://github.com/jacob-melendez/jepa-pilotq.git
cd jepa-pilotq
bash setup_farmshare.sh
```

Large files go to `/scratch/users/$USER/jepa` if scratch is writable, else to `~/jepa`. Set `JEPA_WORK` to choose another folder. For a machine
without a GPU:

```bash
JEPA_CPU=1 JEPA_WORK=$PWD/work bash setup_farmshare.sh
```

## Usage

The experiments run as Slurm jobs on Stanford's FarmShare cluster. On another cluster, change the partition, QOS and GPU settings in
`slurm/*.sbatch`.

`results/` holds the results of the run above, and some stages read their settings from there. For a run of your own, use another folder in every
session, including for `status.sh`:

```bash
mkdir -p my-results && export JEPA_RESULTS=$PWD/my-results
```

Run the stages in this order, and wait for each one to finish before starting the next:

```bash
bash slurm/submit.sh probe   # check a GPU node and whether jobs can requeue themselves
bash slurm/submit.sh data    # collect data, run DIAMOND, smoke test on a GPU
bash slurm/submit.sh sweep   # 6 short runs: patch size 8 or 4, SIGReg weight 0.09, 3 or 100
bash slurm/submit.sh final   # 3 seeds, test-set rollouts, statistics and figures
```

If GPU waits are long, use one job for everything after `data`, so that you wait only once:

```bash
bash slurm/submit.sh all     # instead of sweep and final; includes the smoke test
```

It is submitted to every queue that has GPUs. The first job to start does the work, and later ones share what is left. A failed task gets a
second try, then the rest goes on without it. A job stops by itself if no sweep run beats the average guess.

Check progress, results and errors with:

```bash
bash slurm/status.sh
```

Add `--dry-run` to see what a stage would submit. If the probe reports `REQUEUE_REFUSED`, add `--chain 3` to the later stages.

### Jobs

`submit.sh` also accepts a single job number. Times are estimates and don't include the wait in the queue.

| Job | Node | Output | Time |
|---|---|---|---|
| `00` | GPU | Hardware, requeue and speed check | 12 min |
| `01` | CPU | 100k training steps, baselines and two evaluation sets: P20 (the earlier project's 20 rollouts) and R20 (20 random-action sequences) | about 1 h |
| `02` | CPU | 8 DIAMOND runs on each evaluation sequence | 1–2 h |
| `03` | GPU | Training speed, resume test, one pass through the pipeline | 25 min |
| `04` | GPU, 6 jobs | Sweep runs with validation rollouts | 2–5 GPU-hours |
| `04b` | CPU | `results/selection_sweep.json`: patch size and SIGReg weight | minutes |
| `05` | GPU, 3 jobs | Final models | 1–16 GPU-hours |
| `06a` | GPU, 3 jobs | Probes and validation rollouts | 2–4 GPU-hours with `06c` |
| `06b` | CPU | `results/selection.json`: one checkpoint step for all seeds | minutes |
| `06c` | GPU, 3 jobs | Decoder and test-set rollouts | see `06a` |
| `07` | CPU | `results/h1.json`, `results/h2.json`, tables, figure and GIF | under 1 h |

### Configuration

Settings are in `configs/`. To change the length of the runs, edit `steps` in `configs/sweep.toml` or `configs/final.toml` before the first
submission.

To try another SIGReg weight, and then select again:

```bash
SWEEP_PATCHES=8 SWEEP_WEIGHTS=30 bash slurm/submit.sh sweep
```

Wait until job `04b` has finished before starting the final stage.

## If something stops

- **Time limit:** jobs save, requeue and continue by themselves.
- **Error or cancelled job:** fix the cause and submit the same stage again. Finished GPU jobs are skipped and unfinished runs continue.
- **A sweep run can't finish:** cancel it if it is still queued, then select without it:
  `SELECT_ARGS=--allow-missing bash slurm/submit.sh 04b`
- **A final seed can't finish:** cancel it if it is still queued, then continue with the others:
  `FINAL_SEEDS="0 1" bash slurm/submit.sh final`
- **Training a run again:** delete its folder in `runs/`, inside the folder for large files, and submit the stage again. After `all`, also
  delete the files of that run and of every later step in `tasks/`.
- **A task of `all` failed twice:** fix the cause, delete its `.failed` file in `tasks/`, and submit `all` again.

Don't update the code while jobs are queued or running, because they use the files in the repository when they start.

## Tests

```bash
"$(cat .work_path)/venv/bin/python" -m pytest -m "not slow"   # fast tests
"$(cat .work_path)/venv/bin/python" -m pytest                 # all tests, including the emulator and DIAMOND
```

## Repository layout

```
jepa_pilot/          data, training, probes, decoder, rollouts, statistics and figures
  vendor/lewm/       LeWM's model code, unchanged
configs/             base, sweep, final and test settings
slurm/               job scripts, submit.sh and status.sh
docs/PLAN.md         design, statistics and limits
docs/interfaces.md   file formats and commands
results/             tables, figure and GIF of the run described above
tests/
```

## Credits

- **[LeWorldModel](https://github.com/lucas-maes/le-wm)** by Lucas Maes and co-authors (MIT). Model code copied from commit `8edfeb3`; see
  [its licence](jepa_pilot/vendor/lewm/LICENSE).
- **[DIAMOND](https://github.com/eloialonso/diamond)** by Eloi Alonso and co-authors (MIT). Downloaded during setup.
- **[Understanding World Models](https://github.com/jacob-melendez/understanding-world-models)** (MIT). Provides the spectral and tracking code
  and 20 paired rollouts. Downloaded during setup.

## License

MIT, see [LICENSE](LICENSE).
