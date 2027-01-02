# Interfaces

The contract between the parts of the pilot. Code: `jepa_pilot/{constants,paths,io,linear,model,synthetic}.py`. Change this file and those modules
together, on the base branch, never inside a workstream.

## Time and coordinates

- `actions[t]` is taken after frame `t` and produces frame `t+1` (same as Project 1). `actions[T-1]` is recorded but unused.
- Frames 0–3 are real context. Predictions start at `t = 4`, made from latents and actions `t-4..t-1`.
- One step is 4 emulator frames. Frames are uint8 RGB, 64×64, channels last.
- Positions are pixels in that frame, order `(x, y)`, objects `(player, opponent)`. NaN means "not found".
- **Truth is Project 1's tracker on the real frame** (`io.track_positions`). RAM positions are a cross-check.
- `policy`: 0 = DIAMOND's agent with ε = 0.05, 1 = random actions, redrawn with probability 0.25 per step.

## Paths

`WORK` is `$JEPA_WORK`, else the contents of `.work_path` (written by `setup_farmshare.sh`), else `./work`. Use `jepa_pilot.paths`, never literal paths.

```
$WORK/data/boxing.h5                                   training and validation episodes
$WORK/data/baseline.npz                                average-position baseline
$WORK/runs/<name>/{config.json,log.csv,probes.csv,last.pt,step_XXXXXXX.pt,DONE,wandb_id,wandb/}
$WORK/runs/<name>/eval/<step>/{probe.npz,probe_mlp.pt,probes.json,decoder.pt,decoder.json}
$WORK/rollouts/<set>/<arm>/<run>/s<seed>_t<t0>.npz     one file per sequence
results/                                               small tables and figures, committed ($JEPA_RESULTS overrides it in tests)
```

All writes go through `io.atomic`, so a file that exists is complete. Every stage skips outputs that already exist, unless given `--force`.
Existence is all that is checked, so a new model, probe or decoder first removes what the old one left behind (`io.drop_rollouts`): VAL rollouts are
deleted, and if the test sets were already scored, the command stops until those folders are deleted by hand. The selection and analysis jobs always pass
`--force`, so they use what exists now.

## Dataset (`io.write_dataset`, `io.read_dataset`)

`pixels [N,64,64,3]` uint8 · `action [N,18]` one-hot float32 (integers after `read_dataset`) · `ram [N,128]` · `labels [N,11]` (names in `constants.LABELS`: RAM
positions in pixels, seconds left on the clock, scores, then tracker positions) · `ep_len` · `ep_offset` · `ep_split` (0 train, 1 validation) · `ep_policy` · `ep_seed`.

## Baseline (`$WORK/data/baseline.npz`)

From 200 training-side episode starts per policy (seeds 30000+), 500 steps each:
`starts_pos [policy,200,500,object,xy]` (tracker), `mean_pos [policy,500,object,xy]` (its nan-mean), `mean_frame [policy,64,64,3]` uint8,
`seeds [policy,200]`.

## Checkpoints (`model.save_checkpoint`, `model.load_model`)

`{model, opt, step, rng, config}`; `last.pt` also has the trainer's own `log, probes, seconds, data`. **The kept `step_*.pt` files hold the trained
weights with BatchNorm statistics re-estimated on training windows**, because the running ones lag behind while the model still learns
(`train.settled_batchnorm`). Score only `step_*.pt`, never `last.pt`. Evaluation code opens one only with `load_model(path, device)`, which returns an eval-mode `WorldModel` with `.step` and `.config`.
- `encode(uint8 [B,64,64,3]) -> [B,192]`, or `encode_frames(model, numpy)` for many frames. The model normalises pixels itself.
- `rollout(z_ctx [B,4,192], actions [B,T], feedback=None) -> [B,T,192]`. `feedback(prediction, t)` changes what the model sees next, not what is returned.

## Rollouts (`io.Rollout`, `save_rollout`, `load_rollouts`)

`seed`, `arm`, `run`, `actions [T]`, `positions [T,object,xy]`, optional `latents [T,192]` and `frames [T,64,64,3]`, `t0`, `policy`.

Sets: `P20` and `R20` (20 sequences, 500 steps), and `VAL` (64-step pieces of validation episodes starting at `t0 = 0, 64, …, 384`; `seed` is the episode's seed).

| Arm | `run` | Frames | Positions |
|---|---|---|---|
| `real` | `real` | real | tracker |
| `diamond` | `orig` (Project 1's, P20 only), `r0`…`r7` | generated | tracker |
| `jepa_real` | `<name>@<step>` | `D(E(x_t))` | linear probe on `E(x_t)` |
| `jepa_latent` | `<name>@<step>` | `D(z_t)` | linear probe on `z_t` |
| `jepa_pixel` | same | same | same; the context and every prediction are decoded and re-encoded before the model sees them |
| `jepa_oncetrip` | same | same | same; only the context is decoded and re-encoded |
| `jepa_noise` | same | same | same as `jepa_pixel`, but the model sees `z + e`, where `e` is the round-trip error that the next sequence received at that step of its `jepa_pixel` rollout |
| `diamond_ruler` | `<name>@<step>+<diamond run>` | `D(E(gen_t))` | tracker |
| `ruler_frozen` | `<name>@<step>` | `D(E(x_3))` at every step | tracker |
| `ruler_average` | `<name>@<step>` | `D(E(mean_frame))` at every step | tracker |

For the four JEPA rollouts, indices 0–3 hold the context latents actually given to the model. `VAL` rollouts hold only `real` and `jepa_latent`, without frames or a decoder.
JEPA tracker positions are not stored: run `io.track_positions(r.frames)`.

`probes.json`: `effective_rank {participation, entropy}`; per policy `agent` and `random`: `linear`, `mlp` and the RAM cross-checks, each
`{player, opponent}: {r2 [x,y], rmse [x,y], median_px_err}`, and `game_state_r2`; `gate` (PLAN section 9).

`decoder.json`: per policy `power_ratio`, `correlation` (after subtracting the median training frame; null if nothing is left), tracker errors, and the
round-trip error's size and constant part.

## Commands

Each one exits 0 only when its outputs are complete. **Exit code 85 means "saved, run me again"** (after SIGUSR1 or SIGTERM). Any other code is a failure.

| Command | Reads | Writes |
|---|---|---|
| `python -m jepa_pilot.p1` | Project 1's sheets, `results/p20_actions.npz` | `P20/real`, `P20/diamond/orig`, `results/p20_check.json` |
| `python -m jepa_pilot.data collect --workers N` | – | `boxing.h5`, `results/dataset.json` |
| `python -m jepa_pilot.data starts --workers N` | – | `baseline.npz` |
| `python -m jepa_pilot.data r20 --workers N` | – | `R20/real` |
| `python -m jepa_pilot.diamond --set P20 R20 --workers N` | `*/real` | `*/diamond/r0…r7` |
| `python -m jepa_pilot.train --config F --run NAME [--set sec.key=val …]` | `boxing.h5` | the run folder; `DONE` at the end |
| `python -m jepa_pilot.probes --run NAME [--step S]` | run, `boxing.h5` | `eval/<step>/probe*.{npz,pt,json}` |
| `python -m jepa_pilot.decoder --run NAME --step S [--train-steps N]` | run, `boxing.h5` | `eval/<step>/decoder.*` |
| `python -m jepa_pilot.rollout --run NAME [--step S] --set VAL` | run, probe | `VAL/real`, `VAL/jepa_latent` |
| `python -m jepa_pilot.rollout --run NAME --step S --set P20 R20` | run, probe, decoder, `baseline.npz`, `*/diamond/*`, `results/selection.json` | the JEPA and ruler arms |
| `python -m jepa_pilot.tracking_eval select --stage sweep\|final [--allow-missing] [--runs NAME …]` | `VAL` rollouts | `results/selection_sweep.json`, `results/selection.json` |
| `python -m jepa_pilot.tracking_eval h1` | rollouts, baseline | `results/h1.json`, `results/tracking_*.csv` (also H3's tracking part) |
| `python -m jepa_pilot.spectral_eval` | rollouts | `results/h2.json`, `results/spectral_*.csv` (also H3's spectral part) |
| `python -m jepa_pilot.figures` | `results/`, rollouts | `results/figure.{png,pdf}`, `results/rollout.gif` |

Every command takes `--force`. The committed files in `results/` count as finished, so for a run of your own set `$JEPA_RESULTS` to another folder. Tests and partial runs can use smaller sizes: see each command's `--help`.

Without `--step`, probes and rollouts cover every kept checkpoint `step_*.pt`.

**Run names.** Sweep: `sweep_p<patch>_l<weight>` with weights written `0.09`, `3`, `100`. Final: `final_s0`, `final_s1`, `final_s2`.

**Selection files.** `selection_sweep.json`: `{"patch": 8, "sigreg_weight": 3.0, "table": [...]}`. Both also have `score`, `missing`, `problems` and, if
nothing beats the average guess, `warning`. `selection.json`: `{"step": 60000, "runs": ["final_s0", …], "table": [...]}`; one step
for all seeds. P20 and R20 JEPA rollouts refuse to run without `selection.json`, so the test sets are scored only after the choice.

## Tests

`jepa_pilot.synthetic` makes a small dataset, baseline and evaluation sets that the tracker can read, so each part can be tested before the real files exist.
`tests/conftest.py` has the fixture `workdir`, which points `$JEPA_WORK` and `$JEPA_RESULTS` at a temporary folder.
Mark tests that need the emulator, DIAMOND's weights or more than a few seconds with `@pytest.mark.slow`.
