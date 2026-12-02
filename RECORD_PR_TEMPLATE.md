# Record PR template (modded-nanogpt Track 3)

Fill every bracket from real logs. Nothing here may be estimated or rounded in our favor.

---

## New record: 3.28 in [N] steps ([change in five words])

**Result.** Mean validation loss [mean] at step [N] over [n] seeds (seeds [list], none dropped),
`(3.28 - mean) * sqrt(n) = [margin]` (threshold 0.004). Pairwise test vs #46: [statistic] (threshold 0.004).

**Change vs #46.** [One paragraph: what changed, the mechanism, and why it helps.]

```diff
[the full diff vs record #46: it should be short]
```

**Ablations.** [Each part of the change removed on its own, paired on the same seeds, with steps saved ± se.
Anything that didn't help was removed before the final runs.]

**Hardware.** [k x GPU type]. Step count is the metric, so hardware only affects wall time.

**How it was found.** This change was found by an AI research agent (Eidran Research Agent,
[repo link]) that proposed, ran and evaluated the experiments under a fixed budget. A human reviewed the diff
and reran the final seeds. The agent's full research log, including the ideas that failed, is at [link].
[Total GPU-hours and dollars spent.]

**Logged config.** The script prints every hyperparameter and gating flag it reads at startup, so the log alone
shows exactly what ran (see modded-nanogpt issue #355).

**Logs.** `records/track_3_optimization/results/[date]_[name]/` with the script and all [n] run logs.
