"""Runs record-track training jobs on Modal's cloud H100s, so Modal's free monthly credits pay for runs.

One-time setup (on your Mac):
    pip install modal
    modal setup                      # sign in in the browser
    modal deploy modal_app.py        # builds the image once (downloads the FineWeb shards) and deploys `train`

Start a run that keeps going after you close Terminal or the laptop (returns in a few seconds):
    modal run modal_app.py::launch --script record377.py --seed 0 --stop 2620
Check on it / read the result any time, from any Terminal (or watch the app's Logs on modal.com):
    modal run modal_app.py::show
PR #377 seed 0 reads 3.27828 at step 2580 in its published log; a run takes about 1.7 GPU-hours on one H100.

After any change to this file, run `modal deploy modal_app.py` again before `launch`.

The agent itself calls `train` directly and waits for each result:
    python agent.py --backend modal --parallel 2 --price 3.95 --hours-per-run 1.8 --budget 30

The record scripts support 1, 2, 4 or 8 GPUs (they accumulate gradients when fewer than 8), so one H100 per run
gives the same trajectory as multi-GPU setups, up to normal numerical noise.
"""

import subprocess
import time
import uuid
from pathlib import Path

import modal

app = modal.App("eidran-speedrun")
runs = modal.Volume.from_name("eidran-runs", create_if_missing=True)  # logs survive the run and your Terminal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.11", "numpy", "huggingface_hub", "tqdm")
    .run_commands(
        "git clone https://github.com/KellerJordan/modded-nanogpt /repo",
        "cd /repo && python data/cached_fineweb10B.py 20",  # same 20 shards (2B tokens) as the record setups
    )
)


@app.function(image=image, gpu="H100", timeout=6 * 3600, volumes={"/runs": runs})
def train(code: str, seed: int, stop: int, nproc: int = 1, tag: str = "") -> dict:
    """Run one candidate script for one seed up to `stop` steps and return its log text."""
    tag = tag or f"run-{time.strftime('%Y%m%d-%H%M%S')}"
    out_path = Path("/runs") / f"{tag}-seed{seed}.txt"
    script = Path("/repo") / f"cand_{uuid.uuid4().hex[:8]}.py"
    script.write_text(code)
    env = {"STOP_STEP": str(stop), "PATH": "/usr/local/bin:/usr/bin:/bin"}
    p = subprocess.Popen(
        ["torchrun", "--standalone", f"--nproc_per_node={nproc}", str(script), "--seed", str(seed)],
        cwd="/repo", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    out_lines, last_commit = [], time.time()
    with open(out_path, "w") as live:
        for line in p.stdout:  # stream progress to the Modal logs, and keep a copy on the volume
            out_lines.append(line)
            if "val_loss" in line or "Error" in line or "Traceback" in line:
                print(f"[seed {seed}] {line.rstrip()}", flush=True)
                live.write(line)
                live.flush()
                if time.time() - last_commit > 300:  # make progress visible to `show` every few minutes
                    runs.commit()
                    last_commit = time.time()
        rc = p.wait()
        live.write(f"exit code {rc}\n")
        if rc != 0:
            live.write("".join(out_lines[-60:]))
    runs.commit()
    logs = [l.strip() for l in out_lines if l.strip().endswith(".txt")]
    log = Path("/repo") / logs[0] if logs else None
    out = "".join(out_lines)
    return {
        "returncode": rc,
        "stdout": out[-20000:],
        "stderr": "" if rc == 0 else out[-20000:],
        "log": log.read_text(errors="replace") if log and log.exists() else None,
    }


@app.function(volumes={"/runs": runs})
def read_runs() -> dict:
    runs.reload()
    return {p.name: p.read_text(errors="replace") for p in sorted(Path("/runs").glob("*.txt"))}


@app.local_entrypoint()
def launch(script: str = "record377.py", seed: int = 0, stop: int = 2620):
    """Start a run on the deployed app and return immediately. It keeps running with Terminal closed."""
    lookup = getattr(modal.Function, "from_name", None) or modal.Function.lookup
    fn = lookup("eidran-speedrun", "train")  # the deployed copy: independent of this Terminal session
    tag = f"{Path(script).stem}-{time.strftime('%Y%m%d-%H%M%S')}"
    call = fn.spawn(Path(script).read_text(), seed, stop, 1, tag)
    print(f"Started {tag} (seed {seed}, stop {stop}). Call id: {call.object_id}")
    print("You can close Terminal now. Check progress with:  modal run modal_app.py::show")


@app.local_entrypoint()
def show(last: int = 12):
    """Print the newest run's latest loss lines (and its error, if it failed)."""
    lookup = getattr(modal.Function, "from_name", None) or modal.Function.lookup
    files = lookup("eidran-speedrun", "read_runs").remote()
    if not files:
        print("No runs saved yet (a run writes its first line after a few minutes of training).")
        return
    name = sorted(files)[-1]
    lines = files[name].splitlines()
    print(f"{name}: {len(lines)} lines saved")
    for l in lines[-last:]:
        print(l)
