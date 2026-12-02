# Eidran speedrun agent (modded-nanogpt Track 3)

Goal: an Eidran research agent sets a world record on the
[modded-nanogpt optimization track](https://github.com/KellerJordan/modded-nanogpt/tree/master/records/track_3_optimization):
reach 3.28 FineWeb validation loss in fewer than **2690 steps** (record #46, n=8), changing only the optimizer,
its schedules and the initialization. The metric is step count, so any 1/2/4/8 x A100/H100 machine counts
(record #46 itself was run on 2 x A40). AI-written submissions are explicitly welcome under the track's rules.

## Files
- `agent.py` the research loop (Claude plans; the harness runs, judges and budgets)
- `bench.py` runs trials in parallel, caches them, and scores them by the track's own statistics
- `record46.py` the current record script, the baseline every candidate starts from
- `presets.json` pre-built, pre-validated candidates from the prior-art review (cooldown retiming); the agent starts with them
- `ideas.md` the prior-art review of records #1-#46, given to the agent as priors
- `modal_app.py` runs each training job on a Modal cloud H100 (uses Modal's free monthly credits)
- `mock_train.py`, `test_agent.py` fake trainer and plumbing tests: `python test_agent.py`, `python agent.py --mock`

## What one run costs (estimates, check the console when you rent)
- Record #46 logged 3.68 s/step on 2 x A40, so a run to step 2800 is about 3 h on 2 A40s at about $0.44/GPU-hour: about $2.50.
- A 2-seed screen is 4 runs the first time (baseline seeds are cached after that), then 2 runs per candidate.
- An 8-seed confirmation is 8 runs, about $20 on A40s.
- $150 buys roughly 50-60 runs: about 15 screened ideas plus 2 confirmations. API usage is billed separately.

## Free path: Modal (no GPU machine, runs from your Mac)
Modal's Starter plan includes about $30/month of free compute. One H100 runs a record job in about 1.5-2 h
(about $6-8), so the free credits cover a reproduction plus a few screens each month.
```bash
cd ~/code/eidran/speedrun
pip install modal anthropic matplotlib
modal setup                                   # sign in once in the browser (you do this)
modal deploy modal_app.py                     # one-time image build: torch + 20 FineWeb shards
modal run modal_app.py --script record46.py --seed 0 --stop 2800   # reproduce #46, prints the step 2600+ losses
read -s ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY
python agent.py --backend modal --parallel 2 --price 3.95 --hours-per-run 2 --budget 30
```
`--budget` is a hard dollar cap; set it to whatever free credit you have left. Results are cached, so a
session that stops (budget, crash, Ctrl-C) resumes where it left off when you run the same command again.

## Setup on a rented GPU machine (RunPod or similar)
1. Rent a pod with 8 x A40 (4 parallel runs at 2 GPUs each) or 4 x H100 (4 parallel runs at 1 GPU each).
   Pick a PyTorch template. You create the account and pay; never paste keys into chat.
2. On the pod:
   ```bash
   git clone https://github.com/KellerJordan/modded-nanogpt.git ~/modded-nanogpt
   cd ~/modded-nanogpt && pip install torch==2.11 huggingface_hub anthropic
   python data/cached_fineweb10B.py 20     # 2B training tokens, enough for 4000 steps
   ```
3. Copy this folder to the pod (from your Mac): `scp -r ~/code/eidran/speedrun root@<pod-ip>:~/speedrun`
4. Smoke test one baseline run (about 3 h on 2 A40s; confirms the record reproduces on this hardware):
   ```bash
   cd ~/modded-nanogpt && STOP_STEP=2800 torchrun --standalone --nproc_per_node=2 ~/speedrun/record46.py --seed 0
   ```
   The val_ema_loss near step 2690 should sit around 3.278-3.28.
5. Run the agent (inside `tmux` so it survives a disconnect):
   ```bash
   cd ~/speedrun && read -s ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY
   python agent.py --repo ~/modded-nanogpt --gpus-per-run 2 --price 0.44 --hours-per-run 3 --budget 150
   ```
   (On H100s: `--gpus-per-run 1 --price 2.0 --hours-per-run 1`.)
6. Stop the pod when the session ends. Billing runs while it is on.

## Publishing results as they land
By default (`--publish local`) the agent adds a `PREREGISTRATION.md` row for every new idea before it runs,
fills in each measured result, saves a chart to `results/`, and makes a local git commit for each step.
Add `--publish push` to also push every commit to GitHub, so the public repo shows each prediction before its
result. `--publish off` disables all of it.

## How the agent is kept honest
- Crashed runs (OOM, NCCL, preemption) are retried once and never cached as results; a confirmation with a
  failed seed is flagged as invalid, because dropping seeds would be cherry-picking.
- A candidate must be screened before it can be confirmed, and only runs not already cached count against the budget.
- Every tool call and result is written to `runs/<mode>/notebook-*.jsonl`: the full, publishable research log.
- Every candidate is registered with a hypothesis and a predicted gain before it runs; a calibration table
  (predicted vs measured) is fed back after every screen.
- Screens are paired: candidate and baseline on the same seeds, so seed noise cancels.
- The formal record test is the track's own: `(3.28 - mean) * sqrt(n) >= 0.004` at one stopping step for all
  seeds, plus the README's pairwise test against record #46.
- Static rule checks refuse edits to the data loader, batch size, validation set and model shape, and
  third-party optimizer imports. A human still reads the final diff before any PR.

## Before submitting a record
Read the diff, strip anything that doesn't help ("barnacles"), rerun the 8+ seeds with the clean script, and
open a PR with the logs, following the track README.
