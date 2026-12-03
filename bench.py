"""Runs training trials for the modded-nanogpt optimization track (Track 3) and scores them by its rules.

Track 3 rules (records/track_3_optimization/README.md):
- Dataset, batch size and architecture stay fixed; one forward-backward pass per step.
- A result is valid at step S if (3.28 - mean val loss at S) * sqrt(n) >= 0.004 over n non-cherry-picked runs.
- The stopping step must be the same for every run (no per-run early stopping on val loss).
- Pairwise significance vs a prior result: (loss_diff + step_diff/100 * 0.0045) / sqrt(1/n1 + 1/n2) >= 0.004.

Every run is cached by (script hash, seed, stop step), so the baseline is run once per seed and reused.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TARGET = 3.28
SIG = 0.004  # required (3.28 - mean) * sqrt(n)
LOSS_PER_100_STEPS = 0.0045  # README's conversion, used by the track's pairwise test (a rule, kept as is)
SCREEN_LOSS_PER_100 = 0.0055  # measured slope of the late curves (#46 and PR #377 logs), used to estimate steps saved
LINE = re.compile(r"step:(\d+)/\d+ val_loss:([\d.]+)(?:.*?val_ema_loss:([\d.]+))?")

# Lines a candidate may not change: data, batch size, validation set and model shape.
PROTECTED = [
    r"^val_tokens = 20 \* 524288$",
    r"^batch_size = 8 \* 64 \* 1024$",
    r"^model = GPT\(vocab_size=50304, num_layers=12, model_dim=768\)\.cuda\(\)$",
    r'^train_loader = distributed_data_generator\("data/fineweb10B/fineweb_train_\*\.bin", batch_size\)$',
    r'^val_inputs, val_targets = next\(distributed_data_generator\("data/fineweb10B/fineweb_val_\*\.bin", val_tokens\)\)$',
]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def check_rules(code: str, baseline: str, mock: bool = False) -> list[str]:
    """Static checks that catch the obvious rule breaks. A human still reviews before any submission."""
    if mock:
        return []
    problems = []
    for pat in PROTECTED:
        if re.search(pat, baseline, re.M) and not re.search(pat, code, re.M):
            problems.append(f"protected line changed or removed: {pat}")
    base_defs = set(re.findall(r"^def distributed_data_generator.*?(?=^\S)", baseline, re.M | re.S))
    if base_defs and not base_defs <= set(re.findall(r"^def distributed_data_generator.*?(?=^\S)", code, re.M | re.S)):
        problems.append("the data loader (distributed_data_generator) was changed")
    if re.search(r"^\s*(import|from)\s+(torch_optimizer|optax|timm\.optim|bitsandbytes)", code, re.M):
        problems.append("third-party optimizer imports are not allowed; copy the code into the script")
    return problems


def parse_log(path: Path) -> dict[int, float]:
    """step -> the loss the track scores (the EMA readout when the script prints one, else raw val loss)."""
    out = {}
    for m in LINE.finditer(path.read_text(errors="replace")):
        out[int(m.group(1))] = float(m.group(3) or m.group(2))
    return out


class Bench:
    def __init__(self, repo: Path, work: Path, gpus: list[str], gpus_per_run: int = 1, price_per_gpu_hour: float = 2.0,
                 budget_usd: float = 100.0, mock: bool = False, backend: str = "local", parallel: int = 1):
        self.repo, self.work, self.mock, self.backend = repo, work, mock, backend
        self.gpus_per_run = gpus_per_run
        if backend == "modal":  # each run gets its own cloud machine; `parallel` caps concurrent runs
            self.slots = [[str(i)] for i in range(max(parallel, 1))]
        else:
            self.slots = [gpus[i:i + gpus_per_run] for i in range(0, len(gpus) - gpus_per_run + 1, gpus_per_run)] or [["0"]]
        self.free = list(range(len(self.slots)))
        self.lock = threading.Lock()
        self.price, self.budget = price_per_gpu_hour, budget_usd
        self.cache_path = work / "results.jsonl"
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                r = json.loads(line)
                if r.get("ok"):  # failed runs are never reused: they may have been transient (OOM, NCCL, preemption)
                    self.cache[(r["hash"], r["seed"], r["stop"])] = r
        self.gpu_seconds = 0.0
        if self.cache_path.exists():
            self.gpu_seconds = sum(json.loads(l).get("gpu_seconds", 0) for l in self.cache_path.read_text().splitlines())

    # --- money ---------------------------------------------------------------------------------
    def spent(self) -> float:
        return self.gpu_seconds / 3600 * self.price

    def can_afford(self, runs: int, est_hours_per_run: float) -> bool:
        return self.spent() + runs * est_hours_per_run * self.gpus_per_run * self.price <= self.budget

    def uncached(self, script: Path, seeds: list[int], stop: int) -> int:
        """How many of these runs would actually cost money (the rest come from the cache)."""
        h = sha(script.read_text())
        return sum((h, s, stop) not in self.cache for s in seeds)

    # --- running ---------------------------------------------------------------------------------
    def _slot(self):
        while True:
            with self.lock:
                if self.free:
                    return self.free.pop(0)
            time.sleep(2)

    def _launch(self, script: Path, code: str, seed: int, stop: int, slot: int):
        """Run one training job. Returns (returncode, stdout, stderr, log_text or None)."""
        if self.backend == "modal":
            import modal
            lookup = getattr(modal.Function, "from_name", None) or modal.Function.lookup
            fn = lookup("eidran-speedrun", "train")
            if self.gpus_per_run > 1:
                fn = fn.with_options(gpu=f"H100:{self.gpus_per_run}")
            out = fn.remote(code, seed, stop, self.gpus_per_run)
            return out["returncode"], out["stdout"], out["stderr"], out.get("log")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(self.slots[slot]), STOP_STEP=str(stop))
        if self.mock:
            cmd = [sys.executable, str(script), "--seed", str(seed)]
        else:
            port = str(random.randint(20000, 60000))
            cmd = ["torchrun", "--standalone", f"--nproc_per_node={self.gpus_per_run}", f"--master_port={port}",
                   str(script), "--seed", str(seed)]
        p = subprocess.run(cmd, cwd=self.repo, env=env, capture_output=True, text=True)
        logs = [l.strip() for l in p.stdout.splitlines() if l.strip().endswith(".txt")]
        log = (self.repo / logs[0]) if logs else None
        text = log.read_text(errors="replace") if log is not None and log.exists() else None
        return p.returncode, p.stdout, p.stderr, text

    def _run_one(self, script: Path, seed: int, stop: int, retries: int = 1) -> dict:
        code = script.read_text()
        key = (sha(code), seed, stop)
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        for attempt in range(retries + 1):
            slot = self._slot()
            t0 = time.time()
            try:
                rc, out, err, log_text = self._launch(script, code, seed, stop, slot)
            except Exception as e:  # backend failure (network, preemption): counts as a failed attempt
                rc, out, err, log_text = -1, "", f"{type(e).__name__}: {e}", None
            finally:
                with self.lock:
                    self.free.append(slot)
            secs = (time.time() - t0) * self.gpus_per_run
            log_path = None
            if log_text:
                log_dir = self.work / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                log_path = log_dir / f"{key[0]}-s{seed}-t{stop}-a{attempt}.txt"
                log_path.write_text(log_text)
            curve = {}
            if log_text:
                for m in LINE.finditer(log_text):
                    curve[int(m.group(1))] = float(m.group(3) or m.group(2))
            ok = rc == 0 and bool(curve) and max(curve) >= stop
            r = {"hash": key[0], "seed": seed, "stop": stop, "script": script.name, "ok": ok, "attempt": attempt,
                 "log": str(log_path) if log_path else None, "curve": {str(k): v for k, v in curve.items()},
                 "error": None if ok else ((err or "") + (out or ""))[-2000:] or "no log produced", "gpu_seconds": secs}
            with self.lock:
                self.gpu_seconds += secs
                with open(self.cache_path, "a") as f:
                    f.write(json.dumps(r) + "\n")
                if ok:
                    self.cache[key] = r
            if ok or self.spent() >= self.budget:
                return r
        return r

    def import_logs(self, script: Path, log_dir: Path, stop: int, min_step: int | None = None) -> list[int]:
        """Use published logs of this exact script as free, already-finished runs (keyed by seed).

        Only valid if this setup reproduces those logs (check one seed first); runs are marked source=published."""
        h = sha(script.read_text())
        min_step = min(stop, 2700) if min_step is None else min_step
        seeds = []
        for f in sorted(log_dir.glob("*seed*.txt")):
            m = re.search(r"seed(\d+)[_.]", f.name)
            if not m:
                continue
            curve = {k: v for k, v in parse_log(f).items() if k <= stop}
            if not curve or max(curve) < min_step:
                continue
            seed = int(m.group(1))
            r = {"hash": h, "seed": seed, "stop": stop, "script": script.name, "ok": True, "attempt": 0,
                 "log": str(f), "curve": {str(k): v for k, v in curve.items()}, "error": None, "gpu_seconds": 0.0,
                 "source": "published"}
            with self.lock:
                self.cache[(h, seed, stop)] = r
            seeds.append(seed)
        return seeds

    def run(self, script: Path, seeds: list[int], stop: int) -> list[dict]:
        with ThreadPoolExecutor(max_workers=len(self.slots)) as tp:
            return list(tp.map(lambda s: self._run_one(script, s, stop), seeds))


# --- statistics (the track's own rules) ----------------------------------------------------------


def curves(runs: list[dict]) -> list[dict[int, float]]:
    return [{int(k): v for k, v in r["curve"].items()} for r in runs if r["ok"]]


def formal_step(runs: list[dict]) -> dict:
    """Earliest step S, evaluated in every run, where (3.28 - mean) * sqrt(n) >= 0.004."""
    cs = curves(runs)
    if not cs:
        return {"step": None, "n": 0}
    common = sorted(set.intersection(*[set(c) for c in cs]))
    n = len(cs)
    for s in common:
        mean = sum(c[s] for c in cs) / n
        if (TARGET - mean) * math.sqrt(n) >= SIG:
            return {"step": s, "n": n, "mean": round(mean, 6), "margin": round((TARGET - mean) * math.sqrt(n), 5)}
    last = common[-1] if common else None
    mean = sum(c[last] for c in cs) / n if last else None
    return {"step": None, "n": n, "last_step": last, "mean_at_last": round(mean, 6) if mean else None}


def avg_crossing(runs: list[dict]) -> float | None:
    """Average per-seed first step below 3.28 (the offset-free comparison metric record authors use)."""
    xs = []
    for c in curves(runs):
        hit = [s for s in sorted(c) if c[s] < TARGET]
        if hit:
            xs.append(hit[0])
    return sum(xs) / len(xs) if xs else None


def paired(cand: list[dict], base: list[dict], steps: list[int]) -> dict:
    """Same-seed differences (candidate - baseline) at each step: cancels most seed noise."""
    b = {r["seed"]: {int(k): v for k, v in r["curve"].items()} for r in base if r["ok"]}
    c = {r["seed"]: {int(k): v for k, v in r["curve"].items()} for r in cand if r["ok"]}
    seeds = sorted(set(b) & set(c))
    out = {}
    for s in steps:
        d = [c[k][s] - b[k][s] for k in seeds if s in c[k] and s in b[k]]
        if not d:
            continue
        m = sum(d) / len(d)
        sd = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1)) if len(d) > 1 else float("nan")
        se = sd / math.sqrt(len(d)) if len(d) > 1 else float("nan")
        out[s] = {"n": len(d), "mean_diff": round(m, 6), "se": round(se, 6) if se == se else None,
                  "steps_saved": round(-m / SCREEN_LOSS_PER_100 * 100, 1),
                  "steps_saved_se": round(se / SCREEN_LOSS_PER_100 * 100, 1) if se == se else None}
    return out


def pairwise_vs(record: dict, new_mean: float, new_step: int, new_n: int) -> float:
    """README's pairwise test: >= 0.004 means the new result is significantly better than `record`."""
    loss_diff = record["mean"] - new_mean
    step_diff = (record["step"] - new_step) / 100 * LOSS_PER_100_STEPS
    return (loss_diff + step_diff) / math.sqrt(1 / record["n"] + 1 / new_n)
