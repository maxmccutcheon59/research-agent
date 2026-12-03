# Pre-registered predictions

Written on 2026-12-02, **before any of these experiments has run**. The commit history of this file is the
timestamp. Results get filled into the last column as they come in, including the ones that fail; predictions
and hypotheses are never edited afterwards.

**Target.** Beat record #46 on the modded-nanogpt optimization track: 3.28 validation loss in 2690 steps (n=8,
mean 3.278329). About 0.0045 loss is worth 100 steps near the target.

**Procedure.** Each candidate is screened against the unmodified record script on the same 2 seeds (paired), and
"steps saved" is the paired difference converted at 0.0045 loss per 100 steps. A gain counts only if it is at
least about 2 standard errors. Anything that passes is confirmed on 8 fresh seeds with the track's formal test,
`(3.28 - mean) * sqrt(n) >= 0.004`, and the pairwise test against #46. No seed is dropped.

**The shared hypothesis.** Record #46 is scored at step ~2690, but its learning-rate cooldown ends at 2900, its
Muon momentum cooldown runs from 2700 to 2900 (entirely after scoring), and its tail-EMA readout averages over
2400-2900. Retiming all three to end earlier should move the annealing benefit before the scoring step.

| Candidate | Predicted steps saved | Hypothesis | Measured (paired, 2 seeds) |
|---|---|---|---|
| `retime2800` | +20 | Record #46 is scored at ~2690 but its LR cooldown ends at 2900, its momentum cooldown runs 2700-2900 (after scoring) and its tail-EMA covers 2400-2900. Ending the LR and momentum cooldowns and the tail-EMA window at 2800 moves the annealing benefit before the scoring step. Moving t_end 2960->2900 was worth ~25 steps before. | _pending_ |
| `retime2850` | +12 | Record #46 is scored at ~2690 but its LR cooldown ends at 2900, its momentum cooldown runs 2700-2900 (after scoring) and its tail-EMA covers 2400-2900. Ending the LR and momentum cooldowns and the tail-EMA window at 2850 moves the annealing benefit before the scoring step. Moving t_end 2960->2900 was worth ~25 steps before. | _pending_ |
| `retime2750` | +10 | Record #46 is scored at ~2690 but its LR cooldown ends at 2900, its momentum cooldown runs 2700-2900 (after scoring) and its tail-EMA covers 2400-2900. Ending the LR and momentum cooldowns and the tail-EMA window at 2750 moves the annealing benefit before the scoring step. Moving t_end 2960->2900 was worth ~25 steps before. | _pending_ |
| `retime2800_lam07` | +25 | retime2800 plus a stronger tail-EMA blend (0.6->0.7): with a shorter cooldown the weights are noisier at the scoring step, so leaning more on the EMA should help. The tail-EMA readout was #46's biggest lever (~42 steps). | _pending_ |
| `retime2800_tau100` | +18 | retime2800 with a faster tail-EMA (tau 150->100): the shorter cooldown leaves less time to average, so a shorter memory may track the improving weights better at the scoring step. | _pending_ |
| `retime2800_tau200` | +18 | retime2800 with a slower tail-EMA (tau 150->200): more averaging of late-training noise. Brackets tau100 to find the direction. | _pending_ |
| `retime2800_lam05` | +15 | retime2800 with a weaker EMA blend (0.6->0.5): brackets retime2800_lam07 so the screen shows which direction the blend should move after retiming. | _pending_ |

**Reproduction baseline.** Record #46 seed 0 reads 3.27795 at step 2690 in the published log. Our
reproduction on 1x H100: _pending_.


## Update, 2026-12-02 (same day, before any experiment ran): target changed to PR #377

A check of open pull requests found PR #377 (open, not yet merged): 3.28 in **2580 steps** (n=16, mean
3.27896875), built on PR #341 (2600 steps, n=12). A result between 2580 and 2690 would beat the accepted record
but not the best public work, so the campaign now starts from PR #377's script and targets fewer than 2580 steps.
The #46 predictions above stay as written; they apply only if those candidates are run on #46.

**The shared hypothesis, on #377.** #377 is scored at 2580, but its LR cooldown ends at 2840, its Muon momentum
cooldown runs 2640-2840, and FINAL_TRAIN_STEPS is 2900. Steps saved below are converted at 0.0055 loss per 100
steps, the measured slope of #377's late curves.

| Candidate | Predicted steps saved | Hypothesis | Measured (paired, 2 seeds) |
|---|---|---|---|
| `r377_adv120` | +10 | PR #377 is scored at 2580, but its LR cooldown ends at 2840 and its Muon momentum cooldown runs 2640-2840, all after scoring. PHASE_ADVANCE 60->120 (applied from step 1400) ends both 60 steps earlier (2780; momentum cooldown 2580-2780), moving more of the annealing gain before the scoring step. PR #341 took the first 60 steps of this retiming. Side effect: at step 1400 the Muon LR steps down about 9% at once (about 5% in #377). | _pending_ |
| `r377_adv180` | +15 | Same mechanism as r377_adv120, further: LR end 2720, momentum cooldown 2520-2720. Brackets 120 and 240. Side effect: the step-1400 LR drop grows to about 14%. | _pending_ |
| `r377_adv240` | +8 | Same mechanism, aggressive: LR end 2660, momentum cooldown 2460-2660, ending near the scoring step. Risk: annealing too early leaves too little low-LR time; predicted smaller than 180. Side effect: the step-1400 LR drop grows to about 19%, which may itself hurt. | _pending_ |
| `r377_gamma060` | +5 | PR #377's anchor-extrapolated gradient (lookahead along w - e) was introduced at 0.45 with no reported sweep. If the lookahead helps by anticipating the readout average's drift, a somewhat larger step should help a little more before it destabilizes. Brackets the author's value from above. | _pending_ |

**Reproduction baseline.** PR #377 seed 0 reads 3.27828 at step 2580 in its published log (GH200). Our
reproduction on 1x H100 (seed 0, run Dec 2, 2026): 3.27769 at step 2580, 0.00059 below the published value.
Same code and seed on different hardware do not reproduce exactly, and 0.0006 is about 15% of the 0.004
record margin, so the published logs are not used as a baseline: every comparison is against a baseline
measured on our own hardware.
