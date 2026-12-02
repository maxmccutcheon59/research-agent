"""Runs record-track training jobs on Modal's cloud H100s, so Modal's free monthly credits pay for runs.

One-time setup (on your Mac):
    pip install modal
    modal setup                      # sign in in the browser
    modal deploy modal_app.py        # builds the image once (downloads the FineWeb shards) and deploys `train`

Smoke test one reproduction run of record #46 (about 1.5-2 GPU-hours on one H100):
    modal run modal_app.py --script record46.py --seed 0 --stop 2800

Then run the agent from your Mac with the Modal backend (no GPU machine needed):
    python agent.py --backend modal --parallel 2 --price 3.95 --hours-per-run 2 --budget 30

The record script supports 1, 2, 4 or 8 GPUs (it accumulates gradients when fewer than 8), so one H100
per run gives the same trajectory as the record's 2xA40 setup, up to normal numerical noise.
"""

import subprocess
import uuid
from pathlib import Path

import modal

app = modal.App("eidran-speedrun")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.11", "numpy", "huggingface_hub", "tqdm")
    .run_commands(
        "git clone https://github.com/KellerJordan/modded-nanogpt /repo",
        "cd /repo && python data/cached_fineweb10B.py 20",  # same 20 shards (2B tokens) as the record setup
    )
)


@app.function(image=image, gpu="H100", timeout=6 * 3600)
def train(code: str, seed: int, stop: int, nproc: int = 1) -> dict:
    """Run one candidate script for one seed up to `stop` steps and return its log text."""
    script = Path("/repo") / f"cand_{uuid.uuid4().hex[:8]}.py"
    script.write_text(code)
    env = {"STOP_STEP": str(stop), "PATH": "/usr/local/bin:/usr/bin:/bin"}
    p = subprocess.Popen(
        ["torchrun", "--standalone", f"--nproc_per_node={nproc}", str(script), "--seed", str(seed)],
        cwd="/repo", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    out_lines = []
    for line in p.stdout:  # stream progress to the Modal logs / your terminal as it trains
        out_lines.append(line)
        if "val_loss" in line or "Error" in line or "Traceback" in line:
            print(f"[seed {seed}] {line.rstrip()}", flush=True)
    rc = p.wait()
    out = "".join(out_lines)
    logs = [l.strip() for l in out_lines if l.strip().endswith(".txt")]
    log = Path("/repo") / logs[0] if logs else None
    return {
        "returncode": rc,
        "stdout": out[-20000:],
        "stderr": "" if rc == 0 else out[-20000:],
        "log": log.read_text(errors="replace") if log and log.exists() else None,
    }


@app.local_entrypoint()
def main(script: str = "record46.py", seed: int = 0, stop: int = 2800):
    out = train.remote(Path(script).read_text(), seed, stop)
    print(f"exit code {out['returncode']}")
    lines = [l for l in (out["log"] or "").splitlines() if "val_loss" in l]
    for l in lines:
        step = int(l.split("step:")[1].split("/")[0])
        if step >= 2600:
            print(l)
    if out["returncode"] != 0:
        print(out["stderr"][-3000:])
