"""Fake trainer with the record script's interface, for testing the harness without a GPU.
It writes a log of val losses near the target; MOCK_EFFECT shifts the whole curve (negative = better)."""

import argparse
import os
import random
import uuid
from pathlib import Path

MOCK_EFFECT = 0.0

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0)
seed = ap.parse_args().seed
stop = int(os.environ.get("STOP_STEP", 2900))
fail_marker = os.environ.get("MOCK_FAIL_ONCE")  # test hook: the first run with this env fails, like a transient crash
if fail_marker and not Path(fail_marker).exists():
    Path(fail_marker).write_text("x")
    raise SystemExit("mock transient failure (CUDA OOM)")
rng = random.Random(seed)
seed_offset = rng.gauss(0, 0.0013)  # per-seed noise, shared by every script run with this seed
Path("logs").mkdir(exist_ok=True)
log = Path("logs") / f"{uuid.uuid4()}.txt"
steps = [s for s in list(range(125, 2500, 125)) + list(range(2500, 2905, 5)) if s <= stop]
with open(log, "w") as f:
    for s in steps:
        base = 3.28 + 0.0045 * (2700 - s) / 100 if s >= 2400 else 3.30 + (2400 - s) * 0.0005
        noise = random.Random(seed * 100003 + s).gauss(0, 0.0002)
        v = base + seed_offset + MOCK_EFFECT + noise
        f.write(f"step:{s}/2900 val_loss:{v + 0.007:.5f} val_avg_loss:{v + 0.007:.5f} val_ema_loss:{v:.5f}\n")
print(log)
