# Eidran Research Agent

**An AI agent that does optimization research end to end: it reads a training script, forms hypotheses,
edits the code, runs controlled experiments, and judges its own results with the benchmark's statistics.**

> **Status: live campaign.** The agent is going after the best public result on the
> [modded-nanogpt optimization track](https://github.com/KellerJordan/modded-nanogpt/tree/master/records/track_3_optimization):
> PR #377, 3.28 validation loss in **2580 steps** (pending), ahead of the accepted record #46 (2690 steps). Its
> experiments and predicted effects are [pre-registered](PREREGISTRATION.md) before they run; results, including
> failures, are added as they come in.

## Why this matters
Getting a model to the same quality in fewer steps is the core problem of AI research: every lab spends most
of its compute on it. Recent evaluations found agents still trail human researchers on open-ended training
tasks with limited budgets, mostly on judgment: which experiment to run, and whether a result is real or noise.
This agent is built around that judgment.

## How it works
- **Registered predictions.** Every change is written down with a mechanism and a predicted gain before it runs.
  A calibration table (predicted vs measured) is fed back to the agent after each experiment.
- **Paired experiments.** Each candidate runs on the same seeds as the baseline, so seed noise cancels and
  small effects become visible with 2 seeds instead of 20.
- **The benchmark's own statistics.** A result only counts if it passes the track's formal test
  `(3.28 - mean) * sqrt(n) >= 0.004` on fresh seeds and its pairwise test against the prior record.
- **Rule enforcement.** Edits to the data loader, batch size, validation set or model shape are refused before
  any GPU time is spent.
- **A hard budget in dollars**, with caching so no run is ever paid for twice, and crash recovery.
- **A full research log**: every hypothesis, experiment, failure and result, in `runs/*/notebook-*.jsonl`.
  The log for the record run is published in `logs/`.

## Run it
```bash
pip install anthropic modal
python test_agent.py                 # plumbing tests, no GPU or API key needed
python agent.py --mock               # a full scripted session against a fake trainer

# Real runs on Modal cloud H100s:
modal setup && modal deploy modal_app.py
export ANTHROPIC_API_KEY=...
python agent.py --backend modal --parallel 2 --price 3.95 --hours-per-run 2 --budget 30

# Or on your own GPUs, inside a modded-nanogpt checkout:
python agent.py --repo ~/modded-nanogpt --gpus-per-run 1 --price 2.0 --hours-per-run 2 --budget 100
```

## Point it at your own training script
The agent works on any script that prints `step:<n>/<total> val_loss:<x>` lines and accepts `--seed`.
Set `--baseline your_script.py`, change `TARGET` in `bench.py` to your target loss, and list the lines that must
not change in `PROTECTED`.

## Results log
See [PREREGISTRATION.md](PREREGISTRATION.md) for the live table.

No new record yet. So far: one reproduction run of PR #377 (seed 0, 1x H100) reached 3.27769 validation loss at step
2580, against 3.27828 in its published log.

## Citation
```
@software{eidran_research_agent,
  title  = {Eidran Research Agent},
  author = {McCutcheon, Max},
  year   = {2026},
  url    = {https://github.com/maxmccutcheon59/research-agent}
}
```

License: MIT. `record46.py` (record #46) and `record377.py` (PR #377, by jn2clark) are training scripts from [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt) (MIT), included unchanged as baselines, with their published per-seed logs in `baseline_logs/`.
