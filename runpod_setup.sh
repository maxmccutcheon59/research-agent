#!/usr/bin/env bash
# One-command setup on a fresh RunPod (or any Linux GPU machine with a PyTorch image).
#   bash <(curl -fsSL https://raw.githubusercontent.com/maxmccutcheon59/research-agent/main/runpod_setup.sh)
# or, after cloning: bash runpod_setup.sh
# Then start the agent inside tmux (it prints the exact command at the end).
set -euo pipefail

AGENT_DIR="${AGENT_DIR:-$HOME/research-agent}"
NANOGPT_DIR="${NANOGPT_DIR:-$HOME/modded-nanogpt}"

echo "== GPUs =="
nvidia-smi -L || { echo "No GPU visible. Is this a GPU pod?"; exit 1; }
NGPU=$(nvidia-smi -L | wc -l)

echo "== Code =="
[ -d "$AGENT_DIR/.git" ] || git clone https://github.com/maxmccutcheon59/research-agent.git "$AGENT_DIR"
[ -d "$NANOGPT_DIR/.git" ] || git clone https://github.com/KellerJordan/modded-nanogpt.git "$NANOGPT_DIR"

echo "== Python packages =="
pip install -q torch==2.11 numpy huggingface_hub tqdm anthropic matplotlib

echo "== Training data (20 shards, about 4 GB; skipped if already there) =="
cd "$NANOGPT_DIR"
ls data/fineweb10B/fineweb_train_000020.bin >/dev/null 2>&1 || python data/cached_fineweb10B.py 20

command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux >/dev/null)

GPR=1
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$GPU_NAME" in *A40*|*A6000*|*L40*) GPR=2 ;; esac   # 48 GB cards: 2 per run, as record #46 was run

cat <<EOF

Ready: $NGPU x $GPU_NAME, $((NGPU / GPR)) parallel run(s) at $GPR GPU(s) each.

1) Optional smoke test (reproduces record #46, seed 0; read val_ema_loss at step 2690, expect ~3.278):
   cd $NANOGPT_DIR && STOP_STEP=2800 torchrun --standalone --nproc_per_node=$GPR $AGENT_DIR/record46.py --seed 0

2) Start the agent (set PRICE to the pod's \$/GPU-hour and BUDGET to your cap):
   tmux new -s agent
   cd $AGENT_DIR && read -s ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY
   git config user.name "Your Name" && git config user.email "you@example.com"
   python agent.py --repo $NANOGPT_DIR --gpus-per-run $GPR --price PRICE --hours-per-run 3 --budget BUDGET --publish local

   Detach with Ctrl-b then d; reattach with: tmux attach -t agent
   Results stay in $AGENT_DIR (PREREGISTRATION.md, results/, runs/). Before stopping the pod, push or copy them off.

3) Stop the pod when done. Billing runs while it is on.
EOF
