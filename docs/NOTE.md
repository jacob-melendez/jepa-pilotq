# Does a latent world model fail like DIAMOND? A pilot on Atari Boxing

Jacob Melendez · January 2027 · Draft

**Result.** On Atari Boxing with random actions, a small JEPA that never sees its own pixels tracked the player better than an average-position guess (calibrated error lower in 20 of 20 sequences), but not better than DIAMOND: its error was higher in 15 of 20, though not significantly (p = 0.20). Whether it keeps more fine detail could not be tested.

**Question.** [DIAMOND](https://arxiv.org/abs/2405.12399) predicts Atari frames from its own generated frames. In [my earlier project](https://github.com/jacob-melendez/understanding-world-models) it lost the player, and fine detail went first. If pixel feedback is the cause, a model that predicts only latents should do better.

**Setup.** I trained [LeWorldModel](https://arxiv.org/abs/2603.19312), a JEPA with about 18M parameters, on 100k steps of Boxing (3 seeds). From 4 real frames and the actions alone it predicted the rest of 500-step sequences, 20 per set: **P20**, from the earlier project, where the agent barely moves the player, and **R20**, random actions, where the player roams. The score is the error in player position over steps 4–63, calibrated: each model's prediction is first shrunk towards the average position, so that hedging can't win. DIAMOND's position is the mean of 8 runs. Hypotheses, scores and thresholds were fixed before training.

| Median calibrated error in px (lower is better) | R20 | P20 |
|---|---|---|
| JEPA / DIAMOND / average guess | 5.30 / 4.87 / 7.02 | 2.84 / 3.04 / 3.31 |
| **H1:** JEPA against DIAMOND | better in 5 of 20, p = 0.20 | better in 12 of 20, p = 0.23 |
| **H1:** JEPA against the average guess | **better in 20 of 20, p = 0.000002** | better in 15 of 20, p = 0.09 |
| **H3:** JEPA with pixel feedback / with another sequence's errors | 7.18 / 7.15 | 3.30 / 3.25 |

![Tracking skill, the 4 px rule, and band order](../results/figure.png)

**H1, better tracking: not supported.** DIAMOND is far more precise at first: over steps 4–13 its median uncalibrated error is 0.4 px on R20 and 0.1 on P20, against 3.5 and 2.0 for the JEPA, no better than the average guess (3.4 and 1.7). (Panel (a) hides this on P20, where a few early failures dominate DIAMOND's score.) Most of the JEPA's error on R20 is there before it predicts anything: on real frames, encoder and linear probe are already 3.1 px off, partly because of the weak seed described below. The crossings in panel (a) don't differ reliably.

**H2, more fine detail: not testable.** Decoded *real* frames keep 50–67% of the high-band power, but in the wrong places (correlation at most 0.22; 0.3 was required), probably because the boxers are drawn 1–5 px off. DIAMOND's known fade also hardly shows through this decoder. Taken at face value, the JEPA kept *less* high-band power than DIAMOND in all 20 sequences of both sets. Its high band departs first, but so does that of real frames with misplaced boxers (panel c).

**H3, pixel feedback does harm: not supported.** Decoding and re-encoding every step made the same JEPA worse on all 20 R20 sequences (P20: p = 0.05). But it wasn't shown to be worse than equally large errors from another sequence (p = 0.14; uncalibrated, it was better). Both end up no better than the average guess, so this test can't say whether pixels matter.

**Main weakness: the representation.** In one of the three seeds, the player's vertical position can't be read from the latent (R² 0.02 on random play, against 0.90 and 0.87), although the game clock can (0.96) and the effective rank is normal. On the agent's frames no seed reached the planned R² of 0.8 on both axes: the best was 0.49 with a linear probe and 0.65 with a small MLP. Without the weak seed, H1 is still not supported (against DIAMOND: p = 0.81 on R20, 0.07 on P20; not planned in advance).

**Other limits.** One game, 20 sequences per set. The models differ in loss, architecture, randomness and training data; a quarter of the JEPA's data was random play, which may help it on R20. Uncalibrated, the JEPA doesn't significantly beat the average guess on R20 (p = 0.11); DIAMOND does (p = 0.02). DIAMOND's player was missing in 10% of the scored R20 steps and replaced by the average guess. Up to 7% of the scored frames also occur in the training data.

**Next step: not the full study yet.** First fix the representation, so that every seed passes the probe and decoder checks. One lead, seen only afterwards: in all 4 short runs with a stronger anti-collapse term (SIGReg weight 3 or 100, not 0.09), an MLP read the player with R² of at least 0.87 on the agent's frames. But those runs tracked worse in validation, so this needs its own test. Then repeat H1 and H2 on new sequences.
