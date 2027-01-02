# JEPA pilot: implementation plan

**Status:** finished January 2, 2027; the results are in [NOTE.md](NOTE.md). The plan was approved on December 26, 2026. Section 12 lists what was fixed or changed while building and reviewing, before any model was trained.
Compute: Stanford FarmShare (Slurm) only.

**Question.** Does a world model that predicts in latent space keep track of the Boxing player longer than DIAMOND? When its
predictions are decoded to pixels, do they still lose the high band first?

**Deliverables by Jan 4**
- One figure: (a) how long each model tracks the player, (b) Project 1's 4 px loss step with baselines marked, (c) band-order curves
  after the decoder control.
- One GIF of real, DIAMOND and JEPA-decoded frames.
- A one-page note, a README section and one result sentence. A null result counts.

## 1. What I checked before planning

I ran these on a CPU, using Project 1's pinned environment.

| Check | Result | Consequence |
|---|---|---|
| Do the 20 paired Boxing rollouts still exist? | `data/` was never committed, but `labeling/frames/*.webp` holds every real and generated frame losslessly. The extracted frames reproduce the committed metrics (relative error < 5e-6) and tracks (< 0.001 px) for 20/20 | The comparison can use the **original** rollouts. Newly generated ones would differ, because DIAMOND isn't bit-reproducible |
| Are the action sequences recoverable? | Yes. Replaying DIAMOND's agent from seeds 1000–1019 reproduces all 500 real frames exactly, 20/20 | The JEPA gets exactly the same actions. They are now stored, because newer PyTorch versions sample different actions from the same seeds |
| Does DIAMOND's agent run headless? | Yes, about 285 steps/s on 4 CPU cores | 100k training steps take minutes of CPU. No random-policy fallback is needed |
| Are the RAM labels usable? | RAM bytes 32–35 map linearly to 64×64 pixel positions (R² 0.96–0.99, median error ≤ 0.4 px) | Labels work, in the same units as Project 1's tracker |
| Does LeWM's code run on Atari-shaped data? | Yes, unmodified, on a fake `.h5` for a few CPU steps. Its resume, action scaling, validation split and seeding don't suit this project (section 5) | Copy the model code, write a small trainer |

### Three problems with the design as written

**1. A model that knows nothing would win the headline metric.** Project 1's rule calls the player lost after 10 steps more than 4 px off.
On the 20 rollouts:

| Predictor | Rollouts that lose the player | Median loss step, among those |
|---|---|---|
| DIAMOND | 20/20 | 45 |
| Always answer "the player's average position" (one fixed point) | 15/20 | 248 |
| Freeze the last context frame | 20/20 | 7 |

DIAMOND's agent keeps the player in a small area (standard deviation about 3 px), so the average is rarely more than 4 px off for 10 steps in a row. A JEPA that collapsed to
the average would look like a five-fold improvement. **Fix:** score every model against the average-position guess (section 3).

**2. DIAMOND samples a future; a JEPA predicts an average one.** For the same knowledge, a random sample has twice the squared error of
the mean. **Fix:** run DIAMOND 8 times per sequence and average, and calibrate every model before scoring (section 3).

**3. A frozen picture would win the spectral test.** "High-band power falls more slowly than DIAMOND's" is true of any model that stops moving. On P20, both a
frozen frame and a single average frame beat DIAMOND on that slope. **Fix:** score the *level* of high-band power, and require that the player still
moves (section 4).

**A detail about Project 1's numbers.** The report's Boxing power losses (log10 −1.33 low, −1.59 mid, −1.60 high at step 499) average the spectra over rollouts first. Measured
per rollout, the gap is larger: −1.0 low, −2.1 mid, −1.9 high over the last 50 steps. This plan uses the per-rollout version.

## 2. Hypotheses, made testable

| | Claim | Supported if |
|---|---|---|
| **H1** | The JEPA tracks the player better than DIAMOND | Its calibrated error is significantly lower than DIAMOND's **and** the average-position guess's |
| **H2** | Decoded JEPA rollouts keep more high-band power than DIAMOND's | The high-band level is significantly higher, **and** the predicted player still moves |
| **H3** (added) | Feeding pixels back is enough to cause decay in this JEPA | The *same* JEPA does worse with pixel feedback than with latent feedback, and worse than with equally large errors from another sequence |

**Why add H3.** JEPA and DIAMOND also differ in loss, architecture, randomness and training data, so H1 and H2 can't say *why* they differ. H3
changes only the feedback path and needs no extra training. It uses four rollouts of the same model:

| Rollout | Between steps |
|---|---|
| Latent | Nothing: the normal JEPA |
| Pixel feedback | Decode, then re-encode, every step |
| One round trip | Decode and re-encode the context once |
| Matched noise | Add, at every step, the round-trip error that another sequence received in its pixel rollout |

Worse than latent *and* noise means that this picture's own round-trip error does more harm than an equally large, equally persistent one that doesn't belong to it.
Worse than latent only means that this wasn't shown: any repeated error might do it. The control is strict, so this is no evidence that the pixels don't matter.
H3 says nothing direct about DIAMOND.

## 3. Measuring "the player is lost" (H1)

**Position truth** is Project 1's tracker on the real frame, for every model. RAM positions are a cross-check.

| Arm | How position is read |
|---|---|
| DIAMOND, original rollout | Tracker on generated frames (as in Project 1) |
| DIAMOND, mean of 8 runs | Mean of the 8 tracked positions |
| JEPA | Linear probe on the predicted latent |
| JEPA, decoded | Tracker on decoded frames: the same ruler as DIAMOND |
| Probe on real frames | Linear probe on `E(x_t)`: the best any JEPA rollout can score |
| Baselines | Average position at that step, from episodes of the *same policy*; frozen last frame; an unrelated real episode |

**Calibration.** Before scoring, pull each model's position towards the average guess by a factor between 0 and 1, fitted per 10-step window on the other 19
sequences. This stops a model from winning by hedging. In a test, a fake model that tracked for 4 steps and then answered the average beat DIAMOND
on raw error (p = 0.002) but not after calibration.

**Primary score.** Each rollout's root-mean-square calibrated error over steps 4–63, JEPA against the DIAMOND mean and against the average guess (two-sided Wilcoxon
signed-rank tests over 20 sequences). Average the *errors* of the 3 seeds, never their positions.

| JEPA significantly beats | Conclusion |
|---|---|
| DIAMOND and the average guess | H1 supported |
| DIAMOND only | Both have lost the player |
| The average guess only | The JEPA tracks, but isn't shown to track better than DIAMOND |
| Neither | H1 not supported. This isn't proof that they are equal |
| Significantly *worse* than either | Added to the sentence: this contradicts H1 |

**How long?** Plot the skill, `1 − (model error² / average-guess error²)`, in 10-step windows. The tracking horizon is the first step where it drops
below 0.2, with a bootstrap interval. The test above says whether a difference is reliable.

**If DIAMOND's player is missing,** use the average guess for that run and step. This favours DIAMOND, so it can't create a JEPA win. Report how often it
happens.

**Also report** raw errors, Project 1's 4 px rule next to all baselines, and predicted against true position variance.

**Two evaluation sets:**

| Set | Sequences | Why |
|---|---|---|
| **P20** | Project 1's 20 (seeds 1000–1019, 500 steps) | Direct comparison with the published result |
| **R20** (new) | 20 random-action sequences, actions held about 4 steps (seeds 3000–3019) | The player roams, so tracking is measurable |

In the scored window the player's spread is 5.6 px on R20 and under 3 px on P20. In a 64-step trial with one DIAMOND run, its calibrated error on R20 was 6.4 px against 7.7 for the average guess. On
P20 it was 3.2 against 3.3, so **P20 alone can hardly tell models apart**.

H1 is tested on both sets, with Holm correction (a stricter threshold because there are two tests). If they disagree, report both. The opponent isn't controlled by the
actions and DIAMOND loses it after about 10 steps, so it is reported but not part of H1.

## 4. Spectral test (H2)

Uses Project 1's code unchanged: Hann window, radial bands [1,6), [6,16), [16,33), band correlation, chance calibration.

| Arm | Score at step t, per band |
|---|---|
| JEPA | `log10 P(D(z_t)) − log10 P(D(E(x_t)))` |
| DIAMOND, same ruler | `log10 P(D(E(gen_t))) − log10 P(D(E(x_t)))` |
| DIAMOND, raw | `log10 P(gen_t) − log10 P(x_t)` |
| Baselines | Frozen frame and average frame, same ruler as the JEPA |

`x_t` is the real frame, `z_t` the predicted latent, `E` the encoder and `D` the decoder. "Subtracting" the decoder's blur means a difference of logs, frame by frame.
Subtracting raw power would not cancel a filter.

**Primary score:** the mean high-band score over steps 4–499 per rollout, JEPA against DIAMOND on the same ruler (Wilcoxon, P20).

**Conditions for any claim:**
1. Decoded real frames keep at least 25% of the high-band power, in the right places (section 12). The brief asked only for the low and mid bands, but the claim is about the high band.
2. DIAMOND's known fade still shows after passing through `E` and `D`. If not, this ruler can't see fading.
3. The JEPA's predicted player keeps moving: inside 50-step windows, its position varies at least half as much as the real one, in both halves of the rollout.
4. The JEPA's rollouts don't gain high-band power over the decoded real frames. Extra texture isn't detail.

If any fails, the result is "not testable", not "supported".

| Power result | Conclusion |
|---|---|
| High falls more than low | Fine detail is lost |
| All bands fall together | The sprite fades |
| Power holds, player moves | No loss of detail; the player may still be misplaced |
| Power holds, player static | No conclusion |

**Band order in correlation** is still reported, because the brief asks for it, using decoded real frames as the reference and an unrelated decoded episode as the chance level. It can't show lost detail
on its own: in a test with real frames only, a growing time lag also made the high band depart first, in 20/20 rollouts. The control is a decoded real frame from the same episode with the boxers nearest the
predicted positions.

An average prediction decodes to a blur, so the JEPA may well lose high-band power *without* pixel feedback. That would be a real finding
against the hypothesis.

## 5. Model and data

**Code: copy the model, write the trainer.** Copy LeWM's `jepa.py` and `module.py` (MIT, commit `8edfeb3`) and write a trainer of a few hundred lines. LeWM's own
`train.py` runs, but:
- a follow-up Slurm job silently restarts from scratch, and a stale checkpoint in the working directory can load into another run;
- it standardises one-hot actions, which gives infinities for any action that never occurs;
- it splits validation by window, so every validation clip overlaps a training clip;
- its seed doesn't cover the model weights.

This replaces the brief's Hydra configs. The data still goes in an `.h5` file that LeWM can read, so upstream stays usable as a check.

| Setting | Value | Reason |
|---|---|---|
| Input | 64×64, patch 8 and patch 4 both in the sweep | Patch 4 costs about 4.7× more (measured on CPU), but may see small features better |
| Step | 1 agent step (4 emulator frames), no extra frame skip | Same clock as DIAMOND |
| Context | **4 real frames** (brief: 1; LeWM: 3) | DIAMOND gets 4. One frame doesn't show velocity |
| Actions | One-hot, 18, unscaled | They are categories |
| Size | ViT-Tiny + 6-layer predictor, 192-d, about 18M parameters | LeWM default |
| Optimiser | AdamW 5e-5, weight decay 1e-3, batch 128, clip 1.0, bf16, 1% warmup then cosine | LeWM default |
| Length | About 60k updates, set after the smoke test | About 77 passes over 100k steps, so watch for overfitting |
| SIGReg weight (strength of the anti-collapse term) | Sweep 0.09, 3, 100 in short runs | 0.09 is LeWM's default. A 2026 study needed 100 on a synthetic Pong because the default encoded the score and ignored the ball |
| Seeds | 3 for the final model | One training run can't separate the method from luck |

**Training data: 100k agent steps** (about 60 episodes), with frames, actions and RAM.
- 75% from DIAMOND's agent (ε = 0.05) and 25% from random held actions, so R20 isn't unfamiliar. **This changes the brief**, which used
  random actions only as a fallback.
- 10 extra episodes of each policy for validation, split by episode. Also 200 short starts per policy, for the average-position baseline.
- Seeds: training 10000+, validation 20000+. A test asserts that no evaluation seed appears in either.
- DIAMOND also had 100k steps, but collected while its agent was learning. The note must say the data are matched in size, not in content.

**Selection rule.** Choose the SIGReg weight, patch size and checkpoint by one number: calibrated player skill over steps 4–63 of rollouts on validation
episodes. P20 and R20 are scored once, after the choice is committed.

**Collapse check.** Effective rank isn't enough: a model can keep a high rank while encoding only the clock and score. Also log probes for player,
opponent, clock and score every 2,000 steps.

## 6. Running on FarmShare

### What is known

| Item | Value | Source |
|---|---|---|
| GPU | 24 × L40S (6 nodes × 4) | FarmShare's docs in Dec 2025; since removed from the page |
| GPU time limit | 2 days | Two users' notes, Oct and Dec 2026. **Confirm** |
| Running jobs per user | 4 GPU jobs, 32 queued | One user's note (Oct 2026) and an older official table. **Confirm** |
| Queue wait | 10 min at night to an estimated 15 h at a busy midday | Two projects' notes, Oct 2026 |
| Storage | Home 50 GB. Scratch 5 TB, deletes files unmodified for 90 days | Current docs. One user found scratch missing in October |
| Use allowed | Coursework and **unsponsored** research | Policy page. If this becomes grant-funded lab work, it has to move |

FarmShare needs a password and Duo and doesn't accept SSH keys, so **a cloud Claude session can't submit jobs. You run the commands**, and paste the output of
`slurm/status.sh` back.

### How jobs survive

- Every GPU job asks for 1 GPU, 8 CPUs, 48 GB and 4 hours. Short jobs start sooner.
- Checkpoint every 10 minutes, written to a temporary file and renamed. Slurm warns the job 10 minutes before its limit; it saves and requeues itself.
- If FarmShare refuses requeueing, the same script runs as a chain (`--dependency=singleton`). That needs a unique job name per run, so runs are separate jobs, not an array.
- A job reports success only when its `DONE` file exists, so the next stage can't start on half a run.
- Each run has its own folder, keyed by name and seed. A resumed run must continue the same batch order.
- The whole dataset (1.2 GB) is loaded into GPU memory. No loader workers, and batch order depends only on seed and step.
- Everything large goes in `$WORK` (scratch, or home if scratch isn't mounted). Weights are downloaded on a login node; GPU jobs run offline.
- No `module load`: `uv` builds the environment. Logs go to CSV, plus W&B in offline mode (sync them later from a login node).

### Jobs

| # | Job | Where | GPU-hours (estimate) |
|---|---|---|---|
| 00 | GPU node check, requeue test | GPU | 0.1 |
| 01 | Verify P20, make R20, collect 100k steps, write `.h5` | CPU | 0 |
| 02 | DIAMOND: 8 runs on P20 and R20, right after 01 | CPU (about 9 core-hours) | 0 |
| 03 | Smoke test: 20 minutes of training, forced stop and resume | GPU | 0.5 |
| 04 | Sweep: 3 SIGReg weights × 2 patch sizes, short runs, with validation rollouts | GPU | 2–5 |
| 05 | Final training, 3 seeds | GPU | 1–4 (patch 8) or 4–16 (patch 4) |
| 06 | Per seed: probes, decoder, all rollouts | GPU | 2–4 |
| 07 | Metrics, statistics, figure, GIF | CPU | 0 |

Total: roughly 6–26 GPU-hours, at no charge. Estimates come from operation counts, not measurements; job 03 replaces them with real speeds. `submit.sh` chains the
jobs, so you wait in the queue once per decision: after 03, after 04, and at the end.

**Getting results out.** `rsync` the `results/` folder (tables, figure, GIF, no weights) through `dtn.farmshare.stanford.edu` to your laptop and push from there.

**Changed on December 30, before any training.** FarmShare's estimated wait for a new GPU job was 3–4 days, and each decision above would have cost one wait.
So `submit.sh all` runs jobs 03 to 07 in one job of up to 2 days, submitted to the `gpu` partition and, for idle GPU nodes, to `normal`. Nothing in the
statistics changes: the sweep and checkpoint choices follow the rules of section 5 without anyone looking at them first, and section 9's stop rule still
applies. Training on CPU nodes was measured and dropped: 3.3 s per step at best (patch 8, 16 threads), about 55 hours per final run.

### Your first session

Log in (password and Duo):

```bash
ssh SUNETID@login.farmshare.stanford.edu
```

Check the limits:

```bash
sinfo -a -o "%P %a %l %D %c %m %G %N"; scontrol show partition gpu; sacctmgr -nP show qos format=name,maxwall,maxtrespu,maxjobspu,maxsubmitpu
```

Check scratch:

```bash
df -h $HOME /scratch; touch /scratch/users/$USER/.t && echo "scratch OK"
```

Check that a longer (8-hour) GPU job would be accepted (submits nothing):

```bash
sbatch --test-only -p gpu --qos=gpu --gres=gpu:1 -c 8 --mem=48G -t 08:00:00 --wrap true
```

Check what a GPU node sees, and whether a job can requeue itself:

```bash
cat > ~/probe.sh <<'EOF'
#!/bin/bash
echo "restart=${SLURM_RESTART_COUNT:-0} $(hostname) $(date)"
[ "${SLURM_RESTART_COUNT:-0}" -ge 1 ] && { echo REQUEUE_WORKS; exit 0; }
nvidia-smi; nproc; free -g; df -h /tmp /scratch "$HOME"
touch /scratch/users/$USER/.g && echo "scratch OK on GPU node"
curl -sS -m 15 -o /dev/null -w 'internet %{http_code}\n' https://pypi.org/simple/
trap 'echo signal; scontrol requeue $SLURM_JOB_ID; echo "requeue rc=$?"' USR1
sleep 600 & wait; sleep 30
EOF
sbatch -p gpu --qos=gpu --gres=gpu:1 -c 8 --mem=48G -t 00:04:00 --requeue --signal=B:USR1@60 --open-mode=append -o ~/probe-%j.out ~/probe.sh
```

When it has finished:

```bash
cat ~/probe-*.out
```

Paste all the output back. It replaces every "Confirm" above. Once the code exists, clone this repository on the login node, run `bash setup_farmshare.sh`, then
`bash slurm/submit.sh <stage>`.

## 7. Repository layout

```
jepa_pilot/
  vendor/lewm/       jepa.py, module.py, LICENSE (unchanged)
  data.py            collect episodes, RAM labels, .h5 writer and reader, episode split
  p1.py              recover P20 from the webp sheets, replay the stored actions, verify
  train.py           trainer: checkpoint, resume, signal handling, collapse log
  probes.py          linear and MLP probes
  decoder.py         latent-to-frame decoder
  rollout.py         the four rollouts of section 2
  tracking_eval.py   baselines, skill, H1 statistics
  spectral_eval.py   decoder-controlled spectra, H2 statistics
  figures.py         main figure, GIF
configs/  slurm/  tests/  results/  docs/
setup_farmshare.sh   environment and pinned clones
```

Project 1 is cloned at `06cb7df` and installed in editable mode, so its spectral and tracking code is imported, not copied. DIAMOND goes in its `third_party/` folder at `5bcd159`, and its weights are
downloaded during setup, because Project 1's code looks for both there.

`ale-py==0.9.0`, `gymnasium==0.29.1` and `numpy==1.26` stay fixed; a newer CUDA PyTorch resolves alongside them on Python 3.11 (checked with `uv`, not yet run on a GPU). Never regenerate
P20's actions by running the agent again: replay `results/p20_actions.npz`.

## 8. Building it in parallel

The interfaces come first, on the main branch, so the parallel work can't drift apart.

**Interfaces** (`docs/interfaces.md`)
- `actions[t]` is taken after frame `t` and produces frame `t+1`. Frames 0–3 are context. Same as Project 1.
- The `.h5` holds `pixels [N,64,64,3]` uint8, `action [N,18]` float32, `ram [N,128]`, `labels [N,k]`, `ep_len`, `ep_offset`, `ep_split`, `ep_policy`.
- A checkpoint holds `model, opt, step, rng, config` and is opened only with `load_model(path)`, which returns an eval-mode model that normalises pixels itself.
- A rollout file holds `latents [T,192]`, `positions [T,object,xy]` (object 0 is the player), `frames uint8 [T,64,64,3]`, `actions [T]`, `seed`, `arm`, `run`.
- An encoder takes `uint8 [B,64,64,3]` and returns `[B,192]`. Models are always in eval mode for rollouts, because BatchNorm otherwise changes the result.

| Branch | Builds | Depends on | Test before merging |
|---|---|---|---|
| `claude/w0-base` | Interfaces, setup script, LeWM code, linear probe, tests on CPU | – | LeWM forward pass; Project 1's tests pass |
| `claude/w1-data` | `data.py`, `p1.py` | w0 | P20 reproduces Project 1's metrics; no seed overlap; LeWM reads the `.h5` |
| `claude/w2-train` | `train.py` | w0 | Interrupted run equals uninterrupted run (CPU); first losses match upstream |
| `claude/w3-probes` | `probes.py`, `decoder.py`, `rollout.py` | w0 | Changing `actions[t]` first changes frame `t+1`; the known-answer decoder control is 0 |
| `claude/w4-eval` | `tracking_eval.py`, `spectral_eval.py`, `figures.py` | w0 | DIAMOND's medians reproduce (loss 45; departure high 10.5, mid 12.5, low 19.5); the average guess has skill 0; frozen and average frames fail H1 and H2 |
| `claude/w5-slurm` | `slurm/`, submit and status scripts | w0 | Requeue logic passes with a fake `scontrol`; `bash -n` on every script |

w1–w5 run at the same time and use synthetic inputs until the real files exist. Then one integration pass runs the whole pipeline on CPU with a tiny model, and one
independent review looks for errors in alignment, leakage and statistics. The GPU queue, not the code, decides the schedule.

## 9. Schedule and gates

| Day | Work | Gate before moving on | If it fails |
|---|---|---|---|
| Dec 26 | Approve plan, first FarmShare session (job 00), w0 | Limits known, environment builds on FarmShare | Adjust Slurm defaults |
| Dec 27 | w1–w5, integration, jobs 01–03 | P20 verified 20/20; 100k steps collected; resume works | Fix before any training |
| Dec 28 | Job 04, then submit 05 overnight | Effective rank well above 1. Player probe on real agent episodes: error ≤ 1.5 px and R² ≥ 0.8. Validation rollouts beat the average guess at steps 4–13 | Collapse: raise the SIGReg weight. Probe: report a small MLP probe beside the linear one, as in the brief. Rollout: 2-step loss, below |
| Dec 29–30 | Job 05 finishes, job 06 | 3 seeds done and the choice committed. Section 4's decoder conditions hold | Continue with fewer seeds and say so (README, "If something stops"). Decoder: report latent results only |
| Dec 31 | Job 07 | All arms scored on P20 and R20 | Cut to 10 rollouts each |
| Jan 1 | Figure, GIF | Numbers traced to `results/` files | Drop the GIF |
| Jan 2 | Note, README, go or no-go | – | – |
| Jan 3–4 | Buffer: rerun, or Breakout | – | – |

The brief's probe target was R² ≥ 0.8 alone. That can pass with an error nearly as large as the average guess's on P20, hence the pixel limit.

**If the JEPA tracks well for one step but drifts quickly,** the first remedy is a 2-step rollout loss. It departs from plain LeWM and would be reported as such.

**Cut order if time runs short:** Breakout, GIF, H3, seeds 3 → 1, then 10 sequences per set. P20, R20 and the baselines stay.

## 10. Limits to state in the note

- Different training data, loss, architecture and randomness. Only H3 isolates the feedback path, and only inside the JEPA.
- One game and 20 sequences per set. Three seeds describe training variation; they don't make 60 independent samples. Average over seeds per sequence before testing.
- LeWM has been shown planning 5 steps ahead, on 9–40× more frames. 500 steps on 100k frames is far outside that.
- **Related work to cite:** [Cloning Atari Worlds](https://huggingface.co/papers/2612.13841) (Dec 2026) already measures how long DIAMOND keeps game state, Boxing included, with no JEPA
  and, from what I read, no spectra. [MotionJEPA](https://huggingface.co/papers/2609.23881) shows LeWM ignoring the ball in a synthetic Pong. [FreqForcing](https://huggingface.co/papers/2607.27110) reports *low*-frequency drift in video
  diffusion, so "high band first" isn't a general law. JEDI ([2505.19698](https://arxiv.org/abs/2505.19698)) compares a JEPA-inspired latent model with pixel diffusion on Atari by game score; I saw only extracts, so
  read it before citing. A short search found no paper that combines a JEPA, DIAMOND, real Atari and spectra; that isn't proof of novelty.

## 11. Decisions for you

| | Question | My recommendation |
|---|---|---|
| 1 | Replace the headline metric with calibrated error against the average guess? | Yes. A model that learned nothing can win the original. It still gets reported |
| 2 | Add R20, 8 DIAMOND runs and H3, with 25% random-action training data? | Yes. Little extra compute, and P20 alone can hardly separate the models |
| 3 | Is this work unsponsored? | FarmShare requires it. Confirm if Saberi's lab becomes involved |
| 4 | Final branch name | The brief says `jepa-pilot`. Since this is now its own repository, I suggest merging to `main` |

## 12. Fixed while building, before any training

These settle points the plan left open, or close a hole found in testing or in the independent review. All were set before a JEPA had been trained, so no result could influence them.

| Topic | Rule | Why |
|---|---|---|
| H2, condition 1 | Decoded real frames must keep 25% of the high-band power **and** correlate at least 0.3 with the real frames in that band, after subtracting the median frame from both | A picture of noise passes the power rule. Without the subtraction, the static ring alone correlates 0.84. With it, on real frames: noise 0.00, an unrelated game 0.03, a mild blur 0.63. A sprite shifted by 0.5 px gives 0.68, by 1 px about 0 |
| H2, condition 2, "still shows" | DIAMOND's high-band score over the last 50 steps, through `E` and `D`, is significantly below 0 and at least 25% of the raw log10 fade | The plan gave no number |
| H2, condition 3, "still moves" | Variance of the position inside 50-step windows, predicted over real: median window per half of the rollout, then the median over sequences, and the lower half must reach 0.5 | One variance over the whole rollout counts a single jump as motion: a model that stood still from step 40 passed on P20. This rule gives 0.00 for that, about 1 for an unrelated game. Standing still only from about step 400 on still passes |
| H2, condition 4 (new) | No seed may have significantly more high-band power than the decoded real frames (over 0.1 log10; whole rollout or last 50 steps) | A model whose pictures dissolve into texture would have "supported" H2 |
| H2, all conditions | They must hold for each seed's own decoder and rollouts | One bad seed makes H2 "not testable" |
| H1 and H3, one p-value per set | The larger of the two; 1 if either difference points the wrong way | Otherwise a significant *loss* on one set would loosen Holm's threshold on the other |
| DIAMOND's mean of 8 runs | It still carries 1/8 of their variance, which favours the JEPA. So the JEPA must beat it with and without that noise, and the weaker result counts. Without it, DIAMOND's calibration factor is fitted again, because noise makes that factor too small | In simulations where DIAMOND knew exactly as much as the JEPA, H1 came out "supported" in 10–97% of cases without this rule. With it: at most about 9%, also when DIAMOND's runs spread 1.8 times too widely (up to 37% if the factor isn't fitted again). It isn't a guarantee: extreme cases, such as runs that spread 3 times too widely, reached 12–27%. The price is that a small real advantage is often missed |
| H3, matched noise | The added errors are exactly those the next sequence received in its pixel rollout, so over the set both arms get errors of the same size and persistence | Real round-trip errors repeat from step to step (correlation 0.5–0.8). Independent noise averages out, so against it *any* repeated error looked harmful, even without pixels. Measuring the noise arm's *own* round-trip error feeds back: in trained test models that noise grew to 1.3–4.8 times the pixel arm's. In toy runs where the picture doesn't matter, the control now errs in at most 1 of 40. It is strict: a real, picture-specific effect was found in only 2 of 40 |
| H3, spectral part | Not testable if the latent or noise rollouts gain high-band power | "Pixel is worse" could then come from their texture |
| Rollouts of a retrained model | Training a run anew deletes its validation rollouts, and stops if the test sets were already scored | The old model's files would have been scored as the new one's |
| Probe gate | Median distance ≤ 1.5 px and R² ≥ 0.8 on the worse axis | "Error" was not defined |
| Effective rank gate | At least 10 of 192 | "Well above 1" was not a number |
| Sweep choice | Validation skill at each run's last checkpoint; ties go to patch 8, then the smaller weight | |
| Kept checkpoints | BatchNorm statistics are re-estimated on training windows. The weights are untouched | The running statistics lag during training: half-way through a small run they made the validation loss 2.79 instead of 0.19 |
| Clock and scores | Decoded from the game's decimal digits before probing | The raw bytes jump, so a linear probe would look worse than it is |

**Two more limits for the note.**
- Boxing has only 30 start states and is otherwise deterministic, so a new seed doesn't mean unseen frames. Of the P20 frames, 60% at steps 0–3 and 6.7% at steps 4–63 also occur in the
  training data; none do from step 64. For R20: 26%, 1.1% and none.
- On P20, DIAMOND's *pooled* skill is near 0 from the start, also for the mean of 8 runs. That isn't because it is lost everywhere: 4–5 of the 20 sequences go wrong early and dominate
  the squared error, while in 17 of 20 it is far closer than the average guess over steps 4–13 (median error 0.1–0.2 px, against about 2 px). `h1.json` lists both numbers (`steps_4_13`); quote
  them with the figure. R20 is the more informative set for H1.
- DIAMOND's curve in the figure includes the sampling noise left in a mean of 8.

## 13. After the results

All three final models were trained and scored on December 30–31, 2026. The results are in [NOTE.md](NOTE.md). What didn't go as planned:

| Planned | What happened |
|---|---|
| Probe gate: at most 1.5 px and R² ≥ 0.8 on the worse axis | Missed by every model. The final runs went ahead, and the MLP probe is reported beside the linear one, as section 9 says. The MLP misses 0.8 on the worse axis too (0.65, 0.65 and below 0 for the three seeds) |
| Decoder conditions of section 4 | Missed on both sets, so H2 is "not testable" and the spectral claim is dropped. On R20 the third model's predicted player also moves too little (0.31 of the real variance, 0.5 required) |
| The choice is committed before the test sets are scored | The worker job wrote `selection.json` before the test rollouts, by the fixed rule, but nobody committed it to git in between |

P20 and R20 have now been seen. A follow-up that changes the model or the decoder needs new test sequences.
