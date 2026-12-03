"""Eidran research agent on the modded-nanogpt optimization track (Track 3).

Goal: beat the current record (#46: 3.28 val loss in 2690 steps, n=8) by changing only the optimizer,
its hyperparameters/schedules and the initialization of the record script, under the track's rules.

The agent works like a careful researcher, and the harness enforces the judgment it lacks by default:
- every change is registered with a hypothesis and a predicted effect before it runs;
- candidates are screened against the baseline on the SAME seeds (paired), so seed noise cancels;
- a gain only counts when it clears its standard error; confirmation reruns on 8+ fresh seeds;
- a running calibration table (predicted vs measured) is shown back to the agent;
- a GPU budget is enforced in dollars.

Run on a GPU machine inside a modded-nanogpt checkout (see README.md):
    python agent.py --repo ~/modded-nanogpt --budget 150 --price 2.0
Plumbing test anywhere:  python agent.py --mock
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import py_compile
import shutil
import subprocess
import sys
import time
from pathlib import Path

from bench import Bench, avg_crossing, check_rules, formal_step, paired, pairwise_vs, sha
from publish import Publisher

HERE = Path(__file__).resolve().parent
# Targets. "accepted" = on the leaderboard; "pending" = an open PR with public logs, not yet merged.
TARGETS = {
    "46": {"step": 2690, "n": 8, "mean": 3.278329, "script": "record46.py", "logs": "baseline_logs/record46",
           "stop": 2800, "label": "record #46 (accepted, 2690 steps, n=8)",
           "about": "SOAP-Muon on all hidden matrices with a radius pin (per-step Frobenius rescale), radial brake, per-row u/w floor (RowFloor), post-pin cautious weight decay, EMA-Nesterov wrapper, PowerCool LR schedule (t_end 2900), Muon momentum schedule, aux Adam with tuned beta2s, init tweaks, and a tail-EMA eval readout (blend 0.6 toward an EMA over steps 2400-2900). Per its authors, because of the radius pin only directional/shape/readout changes persist; several active parts may be doing nothing."},
    "377": {"step": 2580, "n": 16, "mean": 3.27896875, "script": "record377.py", "logs": "baseline_logs/record377",
            "stop": 2620, "label": "PR #377 (pending, 2580 steps, n=16; the best public Track 3 result as of Dec 2026)",
            "about": "PR #341's trainer (record #46's SOAP-Muon stack plus Bi-Maxwell fast/slow hidden-matrix momentum from step 1000, the LR schedule end moved 2900->2840 from step 1400 via PHASE_ADVANCE=60, and dual-timescale KFAC-style output-projection preconditioning from step 1500 to 2640) plus two late-phase changes: an anchor-extrapolated gradient (from step 2100 the forward-backward runs at w + g*(w - e), e = tail-EMA of the weights from step 2040, g ramping to 0.45 by step 2200) and an fp32 master copy of the token embedding. Readout: tail-EMA tau 100 with per-group blends 0.80 first block / 0.55 other blocks / 1.00 aux / 0.50 output projection. It is scored at 2580, but its LR cooldown ends at 2840, its Muon momentum cooldown runs 2640-2840, and FINAL_TRAIN_STEPS is 2900. Its 16 seeds pass with a very thin margin (0.004125 vs 0.004 required); seed-to-seed spread is about 0.0013."},
}
RECORD = dict(TARGETS["377"])

SYSTEM = """You are a world-class optimization researcher running experiments on the modded-nanogpt optimization track (Track 3).

The task: train GPT-2 small (124M) on FineWeb to validation loss 3.28 in as FEW optimizer steps as possible. The dataset, batch size (8*64*1024 tokens), validation set and architecture are fixed, and each step may do only one forward-backward pass. You may change the optimization algorithm, its hyperparameters and schedules, and the model initialization. Third-party optimizer libraries must be copied into the script, never imported.

The baseline script is {label}: {about} It reaches 3.28 at {step} steps (n={n}). The README says: about 0.0045 val loss is worth 100 steps near the target (in these late-training curves it is closer to 0.0055).

Scoring (the track's rules): a result is valid at step S when (3.28 - mean val loss at S) * sqrt(n) >= 0.004 over n non-cherry-picked seeds, with the same stopping step for every seed.

Your tools
- read_code(target, start, end, grep): read the baseline ('baseline') or one of your candidates.
- make_candidate(name, base, edits, hypothesis, predicted_steps_saved): create a candidate script from `base` by exact text replacements (each `old` must occur exactly once). Register the hypothesis and your predicted steps saved BEFORE testing.
- screen(name, seeds): run the candidate on the given seeds (default [0,1]); the baseline runs on the same seeds and is cached. Returns same-seed differences near the target with standard errors, converted to steps saved.
- confirm(name, n): run n fresh seeds (default 8) and apply the track's formal test plus the pairwise test against the record.
- submit(name, summary): end the session with your best candidate.

How to work
- Each full run costs real GPU money; the budget is shown after every run. Think hard before each run: pick changes with a clear mechanism, ideally ones the record's authors left unexplored, and test one idea at a time.
- Judge results by the paired difference and its standard error, never by one seed. A gain smaller than about 2 standard errors is noise. Screen with 2 seeds; add seeds only for promising candidates; confirm only a candidate whose screen clearly beats the baseline.
- Prefer simple changes: the track's maintainer rejects complexity that neither helps nor hurts. Removing a part that does nothing is also a contribution.
- Your calibration (predicted vs measured gains) is shown back to you; use it to correct overconfidence."""

TOOLS = [
    {"name": "read_code", "description": "Read lines of the baseline or a candidate script, or grep it.",
     "input_schema": {"type": "object", "properties": {
         "target": {"type": "string", "description": "'baseline' or a candidate name"},
         "start": {"type": "integer"}, "end": {"type": "integer"},
         "grep": {"type": "string", "description": "optional regex; returns matching lines with numbers"}},
         "required": ["target"]}},
    {"name": "make_candidate", "description": "Create a candidate script by exact text replacements on a base script.",
     "input_schema": {"type": "object", "properties": {
         "name": {"type": "string"}, "base": {"type": "string", "description": "'baseline' or a candidate name"},
         "edits": {"type": "array", "items": {"type": "object", "properties": {"old": {"type": "string"}, "new": {"type": "string"}},
                                                "required": ["old", "new"]}},
         "hypothesis": {"type": "string"}, "predicted_steps_saved": {"type": "number"}},
         "required": ["name", "base", "edits", "hypothesis", "predicted_steps_saved"]}},
    {"name": "screen", "description": "Run a candidate on a few seeds, paired against the baseline on the same seeds.",
     "input_schema": {"type": "object", "properties": {"name": {"type": "string"},
                                                       "seeds": {"type": "array", "items": {"type": "integer"}}},
                      "required": ["name"]}},
    {"name": "confirm", "description": "Run a candidate on n fresh seeds and apply the track's formal and pairwise tests.",
     "input_schema": {"type": "object", "properties": {"name": {"type": "string"}, "n": {"type": "integer"}},
                      "required": ["name"]}},
    {"name": "submit", "description": "End the session with the best candidate.",
     "input_schema": {"type": "object", "properties": {"name": {"type": "string"}, "summary": {"type": "string"}},
                      "required": ["name", "summary"]}},
]


class ClaudePlanner:
    def __init__(self, model: str, think: int = 8000, system: str = SYSTEM):
        import anthropic
        self.anthropic, self.client, self.model, self.think, self.mode = anthropic, anthropic.Anthropic(max_retries=8), model, think, "adaptive"
        self.usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
        self.system = system

    def step(self, messages):
        msgs = [dict(m) for m in messages]
        last = msgs[-1]
        content = [dict(b) for b in (last["content"] if isinstance(last["content"], list) else [{"type": "text", "text": last["content"]}])]
        content[-1]["cache_control"] = {"type": "ephemeral"}
        last["content"] = content
        kw = dict(model=self.model, max_tokens=12000, tools=TOOLS, messages=msgs,
                  system=[{"type": "text", "text": self.system, "cache_control": {"type": "ephemeral"}}])
        if self.think and self.mode == "adaptive":
            kw |= {"max_tokens": 12000 + self.think, "thinking": {"type": "adaptive"}}
        elif self.think and self.mode == "enabled":
            kw |= {"max_tokens": 12000 + self.think, "thinking": {"type": "enabled", "budget_tokens": self.think}}
        try:
            r = self.client.messages.create(**kw)
        except self.anthropic.BadRequestError as e:
            if not self.think or "thinking" not in str(e).lower():
                raise
            self.mode = {"adaptive": "enabled", "enabled": None}[self.mode]
            print(f"(thinking setting not accepted; now {self.mode or 'off'})", flush=True)
            if self.mode is None:
                self.think = 0
                for m in messages:
                    if m["role"] == "assistant" and isinstance(m["content"], list):
                        m["content"] = [b for b in m["content"] if b["type"] not in ("thinking", "redacted_thinking")]
            return self.step(messages)
        u = getattr(r, "usage", None)
        if u is not None:
            for k, a in (("input", "input_tokens"), ("output", "output_tokens"), ("cache_read", "cache_read_input_tokens"),
                         ("cache_write", "cache_creation_input_tokens")):
                self.usage[k] += getattr(u, a, 0) or 0
        blocks = []
        for b in r.content:
            if b.type == "thinking":
                blocks.append({"type": "thinking", "thinking": b.thinking, "signature": b.signature})
            elif b.type == "redacted_thinking":
                blocks.append({"type": "redacted_thinking", "data": b.data})
            elif b.type == "text":
                blocks.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
        return blocks, [(b["id"], b["name"], b["input"]) for b in blocks if b["type"] == "tool_use"]


class MockPlanner:
    """Scripted session for testing the plumbing with the mock trainer."""

    def __init__(self):
        self.usage = {}
        self.script = [
            ("read_code", {"target": "baseline", "grep": "MOCK_EFFECT"}),
            ("make_candidate", {"name": "better", "base": "baseline", "edits": [{"old": "MOCK_EFFECT = 0.0", "new": "MOCK_EFFECT = -0.004"}],
                                "hypothesis": "mock improvement", "predicted_steps_saved": 80}),
            ("make_candidate", {"name": "broken", "base": "baseline", "edits": [{"old": "does-not-exist", "new": "x"}],
                                "hypothesis": "should be refused", "predicted_steps_saved": 0}),
            ("screen", {"name": "better", "seeds": [0, 1]}),
            ("confirm", {"name": "better", "n": 8}),
            ("submit", {"name": "better", "summary": "mock"}),
        ]

    def step(self, messages):
        name, inp = self.script.pop(0)
        cid = f"m{len(self.script)}"
        return [{"type": "tool_use", "id": cid, "name": name, "input": inp}], [(cid, name, inp)]


def fmt_screen(p: dict) -> str:
    keys = sorted(p)
    focus = [k for k in keys if k >= 2500] or keys
    rows = [f"  step {k}: diff {p[k]['mean_diff']:+.5f} (se {p[k]['se']}) -> steps saved {p[k]['steps_saved']:+.0f} (se {p[k]['steps_saved_se']})"
            for k in focus[-8:]]
    return "\n".join(rows) if rows else "  (no common evaluation steps)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path.home() / "modded-nanogpt")
    ap.add_argument("--target", choices=sorted(TARGETS), default="377",
                    help="which result to beat and start from: 377 (best public, pending) or 46 (accepted record)")
    ap.add_argument("--baseline", type=Path, default=None, help="override the baseline script")
    ap.add_argument("--model", default=os.environ.get("EIDRAN_MODEL", "claude-opus-5-5"))
    ap.add_argument("--budget", type=float, default=100.0, help="GPU budget in dollars")
    ap.add_argument("--price", type=float, default=2.0, help="dollars per GPU-hour")
    ap.add_argument("--hours-per-run", type=float, default=1.0, help="estimated hours per full run (for budget checks)")
    ap.add_argument("--gpus-per-run", type=int, default=1)
    ap.add_argument("--stop", type=int, default=None, help="stop step for every run (default: the target's)")
    ap.add_argument("--max-turns", type=int, default=200)
    ap.add_argument("--think", type=int, default=8000)
    ap.add_argument("--mock", action="store_true", help="test the plumbing with a fake trainer, no GPU or API")
    ap.add_argument("--backend", choices=["local", "modal"], default="local",
                    help="local: torchrun on this machine's GPUs; modal: each run on a Modal cloud H100 (deploy modal_app.py first)")
    ap.add_argument("--parallel", type=int, default=2, help="concurrent runs with --backend modal")
    ap.add_argument("--fresh", action="store_true", help="ignore candidates saved by an earlier session")
    ap.add_argument("--publish", choices=["off", "local", "push"], default="local",
                    help="update PREREGISTRATION.md + charts and git-commit each result (push: also git push to the public repo)")
    ap.add_argument("--baseline-logs", type=Path, default=None,
                    help="folder of published per-seed logs of the baseline script, used as free baseline runs "
                         "(e.g. baseline_logs/record46). Only use after a reproduction run matches them.")
    ap.add_argument("--publish-dir", type=Path, default=HERE, help="repo whose PREREGISTRATION.md is updated")
    args = ap.parse_args()
    RECORD.clear()
    RECORD.update(TARGETS[args.target])
    args.baseline = args.baseline or HERE / RECORD["script"]
    args.stop = args.stop or RECORD["stop"]
    system = SYSTEM.format(**RECORD)

    if args.mock:
        args.repo = Path("/tmp/eidran-mock-repo")
        args.repo.mkdir(exist_ok=True)
        args.baseline = HERE / "mock_train.py"
        args.hours_per_run, args.price = 0.0, 0.0
    elif not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY first.")

    stamp = time.strftime("%Y%m%d-%H%M%S")
    work = HERE / "runs" / ("mock" if args.mock else ("modal" if args.backend == "modal" else "live"))
    cand_dir = work / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)
    if args.mock:
        for p in list(work.glob("results.jsonl")) + list(cand_dir.glob("*.py")):
            p.unlink()
    notebook = open(work / f"notebook-{stamp}.jsonl", "a")

    def note(kind, **kw):
        notebook.write(json.dumps({"t": time.time(), "kind": kind, **kw}) + "\n")
        notebook.flush()

    gpus = os.environ.get("GPUS")
    if args.backend == "modal":
        gpu_list = []
    elif gpus:
        gpu_list = gpus.split(",")
    elif args.mock:
        gpu_list = ["0", "1", "2", "3"]
    else:
        n = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.count("GPU ")
        gpu_list = [str(i) for i in range(max(n, 1))]
    bench = Bench(args.repo, work, gpu_list, args.gpus_per_run, args.price, args.budget, mock=args.mock,
                  backend=args.backend, parallel=args.parallel)

    baseline_code = args.baseline.read_text()
    base_path = cand_dir / "baseline.py"
    base_path.write_text(baseline_code)
    scripts = {"baseline": base_path}
    imported = bench.import_logs(base_path, args.baseline_logs, args.stop) if args.baseline_logs else []
    if args.baseline_logs:
        print(f"Baseline seeds from published logs (free): {imported}", flush=True)
    calib = []  # (name, predicted, measured)
    screened = {}
    hypotheses = {}

    pub = Publisher(args.publish_dir, enabled=(args.publish != "off" and (not args.mock or args.publish_dir != HERE)),
                    push=args.publish == "push", score_step=RECORD["step"],
                    label="#46" if args.target == "46" else f"PR #{args.target}")

    def create_candidate(name, base_name, edits, hypothesis, predicted, preset=False):
        """Validate and write a candidate. Returns (name or None, message)."""
        base = scripts.get(base_name)
        cname = "".join(ch for ch in name if ch.isalnum() or ch in "-_")[:48]
        if not base:
            return None, f"Unknown base {base_name}."
        if not cname or cname in scripts:
            return None, f"A candidate named {cname or name!r} already exists or the name is empty; pick a new name."
        code = base.read_text()
        if not edits:
            return None, "Refused: no edits."
        for ed in edits:
            c = code.count(ed["old"])
            if c != 1:
                return None, f"Refused: edit text occurs {c} times (must be exactly once): {ed['old'][:120]!r}"
            code = code.replace(ed["old"], ed["new"])
        if code == base.read_text():
            return None, "Refused: the edits leave the script unchanged."
        problems = check_rules(code, baseline_code, mock=args.mock)
        if problems:
            return None, "Refused: " + "; ".join(problems)
        path = cand_dir / f"{cname}.py"
        path.write_text(code)
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as e:
            path.unlink()
            return None, f"Refused: does not compile: {str(e)[-600:]}"
        scripts[cname] = path
        hypotheses[cname] = hypothesis
        diff = list(difflib.unified_diff(base.read_text().splitlines(), code.splitlines(), lineterm="", n=0))
        added = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
        removed = sum(1 for l in diff if l.startswith("-") and not l.startswith("---"))
        calib.append({"name": cname, "predicted": predicted, "measured": None})
        (cand_dir / f"{cname}.json").write_text(json.dumps({"base": base_name, "hypothesis": hypothesis, "predicted": predicted}))
        note("candidate", name=cname, base=base_name, hypothesis=hypothesis, predicted=predicted, diff="\n".join(diff)[:20000])
        if not preset:
            pub.register(cname, hypothesis, predicted)
        return cname, f"Created {cname} (+{added}/-{removed} lines vs {base_name}). Compiles; passes static rule checks."

    # Resume: candidates written by an earlier session (e.g. before a crash) are reused, and their cached runs too.
    if not args.mock and not args.fresh:
        for meta in sorted(cand_dir.glob("*.json")):
            py = meta.with_suffix(".py")
            if py.exists() and py.stem != "baseline":
                m = json.loads(meta.read_text())
                scripts[py.stem] = py
                hypotheses[py.stem] = m.get("hypothesis", "")
                calib.append({"name": py.stem, "predicted": m.get("predicted", 0), "measured": None})
    # Pre-built candidates from the prior-art review (presets.json), validated like any other candidate.
    preset_lines, preset_names = [], set()
    preset_file = HERE / "presets.json"
    if preset_file.exists() and not args.mock:
        for pr in json.loads(preset_file.read_text()):
            if pr.get("for", "record46.py") != args.baseline.name:
                continue
            preset_names.add(pr["name"])
            if pr["name"] in scripts:
                preset_lines.append(f"- {pr['name']} (resumed): {pr['hypothesis']}")
                continue
            made, msg = create_candidate(pr["name"], pr.get("base", "baseline"), pr["edits"], pr["hypothesis"], pr["predicted_steps_saved"], preset=True)
            preset_lines.append(f"- {pr['name']}: {pr['hypothesis']}" if made else f"- {pr['name']} NOT built: {msg}")
    resumed = [n for n in scripts if n != "baseline" and n not in preset_names]

    def budget_line():
        return f"Budget: ${bench.spent():.2f} of ${bench.budget:.2f} spent."

    planner = MockPlanner() if args.mock else ClaudePlanner(args.model, args.think, system)
    print(f"Eidran speedrun agent: {len(bench.slots)} parallel slot(s), stop step {args.stop}, {budget_line()}", flush=True)
    messages = [{"role": "user", "content": (
        f"The result to beat: {RECORD['label']}: 3.28 at {RECORD['step']} steps (n={RECORD['n']}, mean {RECORD['mean']}). "
        f"Every run stops at step {args.stop}. {len(bench.slots)} runs can go in parallel. {budget_line()} "
        "Start by reading the baseline's optimizer and schedule code, then plan your first experiments."
        + (f"\n\nPre-built candidates (already validated; screen them directly or build on them):\n" + "\n".join(preset_lines) if preset_lines else "")
        + (f"\n\nBaseline runs for seeds {imported} are already available from the record's published logs at no cost, "
           "so screen with seeds from that list." if imported else "")
        + (f"\n\nCandidates from an earlier session (their finished runs are cached): {', '.join(resumed)}" if resumed else "")
        + (f"\n\nPrior-art review (records #1-#46 plus the pending frontier PR #377), ordered by expected value per GPU dollar (priors are guesses to test):\n{(HERE / 'ideas.md').read_text()}"
           if (HERE / "ideas.md").exists() and not args.mock else ""))}]
    final = None
    confirmed = {}
    for turn in range(args.max_turns):
        blocks, calls = planner.step(messages)
        for b in blocks:
            if b["type"] == "text" and b["text"].strip():
                print(f"\n[agent] {b['text'].strip()[:800]}", flush=True)
        messages.append({"role": "assistant", "content": blocks})
        if not calls:
            messages.append({"role": "user", "content": "Use a tool."})
            continue
        results = []
        for cid, name, inp in calls:
            try:
                if name == "read_code":
                    path = scripts.get(inp["target"])
                    if not path:
                        text = f"No script named {inp['target']}. Known: {', '.join(scripts)}"
                    else:
                        lines = path.read_text().splitlines()
                        if inp.get("grep"):
                            import re
                            rx = re.compile(inp["grep"])
                            hits = [f"{i + 1}: {l}" for i, l in enumerate(lines) if rx.search(l)]
                            text = "\n".join(hits[:200]) or "(no matches)"
                        else:
                            s, e = max(1, inp.get("start", 1)), min(len(lines), inp.get("end", inp.get("start", 1) + 199))
                            text = "\n".join(f"{i}: {lines[i - 1]}" for i in range(s, e + 1)) + f"\n({len(lines)} lines total)"
                elif name == "make_candidate":
                    _, text = create_candidate(inp["name"], inp["base"], inp["edits"], inp["hypothesis"], inp["predicted_steps_saved"])
                elif name == "screen":
                    cname = inp["name"]
                    seeds = inp.get("seeds") or [0, 1]
                    if cname not in scripts:
                        text = f"Unknown candidate {cname}."
                    elif not bench.can_afford(bench.uncached(scripts["baseline"], seeds, args.stop)
                                              + bench.uncached(scripts[cname], seeds, args.stop), args.hours_per_run):
                        text = f"Not enough budget for these runs. {budget_line()} Confirm or submit your best candidate."
                    else:
                        print(f"\n[screen] {cname} on seeds {seeds} ...", flush=True)
                        base_runs = bench.run(scripts["baseline"], seeds, args.stop)
                        cand_runs = bench.run(scripts[cname], seeds, args.stop)
                        bad = [r for r in cand_runs + base_runs if not r["ok"]]
                        if bad:
                            text = f"A run failed:\n{(bad[0]['error'] or '')[-1500:]}\n{budget_line()}"
                        else:
                            steps = sorted(set.intersection(*[set(map(int, r["curve"])) for r in cand_runs + base_runs]))
                            p = paired(cand_runs, base_runs, steps)
                            best = max((v for k, v in p.items() if k >= 2500), key=lambda v: v["steps_saved"], default=None)
                            screened[cname] = p
                            for c in calib:
                                if c["name"] == cname and best:
                                    c["measured"] = best["steps_saved"]
                            cal = [c for c in calib if c["measured"] is not None]
                            cal_txt = "; ".join(f"{c['name']}: predicted {c['predicted']:+.0f}, measured {c['measured']:+.0f}" for c in cal[-8:])
                            text = (f"Screen of {cname} vs baseline, same seeds {seeds} (candidate minus baseline; negative diff = better):\n"
                                    f"{fmt_screen(p)}\nYour calibration so far: {cal_txt}\n{budget_line()}")
                            print(f"[screen] {cname}: {fmt_screen(p).splitlines()[-1].strip()}", flush=True)
                            cc = [{int(k): v for k, v in r["curve"].items()} for r in cand_runs]
                            bc = [{int(k): v for k, v in r["curve"].items()} for r in base_runs]
                            status = pub.screened(cname, seeds, p, cc, bc)
                            if status:
                                print(f"[publish] {cname} {status}", flush=True)
                        note("screen", name=cname, seeds=seeds, result=text)
                elif name == "confirm":
                    cname, n = inp["name"], int(inp.get("n") or 8)
                    seeds = list(range(100, 100 + n))
                    if cname not in scripts:
                        text = f"Unknown candidate {cname}."
                    elif cname != "baseline" and cname not in screened:
                        text = f"Screen {cname} against the baseline before confirming it (confirmation runs are the expensive part)."
                    elif not bench.can_afford(bench.uncached(scripts[cname], seeds, args.stop), args.hours_per_run):
                        text = f"Not enough budget for {n} runs. {budget_line()}"
                    else:
                        print(f"\n[confirm] {cname} on {n} fresh seeds ...", flush=True)
                        runs = bench.run(scripts[cname], seeds, args.stop)
                        failed = [r["seed"] for r in runs if not r["ok"]]
                        f = formal_step(runs)
                        ac = avg_crossing(runs)
                        msg = []
                        if failed:  # the track forbids dropping seeds, so a failed seed blocks a valid claim
                            msg.append(f"WARNING: seeds {failed} failed even after a retry; the result below is NOT valid "
                                       f"for submission until they are rerun (dropping seeds is cherry-picking).")
                        msg += [f"Confirm {cname}, seeds {seeds[0]}-{seeds[-1]}: formal 3.28 step = {f.get('step')} (n={f['n']}, mean {f.get('mean')}, margin {f.get('margin')}); average per-seed crossing = {ac}."]
                        if f.get("step") and not failed:
                            pw = pairwise_vs(RECORD, f["mean"], f["step"], f["n"])
                            beats = f["step"] < RECORD["step"]
                            msg.append(f"Versus {RECORD['label']}: {'NEW BEST STEP' if beats else 'not lower'}; "
                                       f"pairwise statistic {pw:.4f} (>= 0.004 means significantly better).")
                        elif not f.get("step"):
                            msg.append(f"Did not reach the formal threshold by step {args.stop}: {f}")
                        msg.append(budget_line())
                        text = "\n".join(msg)
                        print(f"[confirm] {text}", flush=True)
                        note("confirm", name=cname, n=n, formal=f, avg_cross=ac, failed=failed, result=text)
                        confirmed[cname] = {"formal": f, "failed": failed}
                        pw = pairwise_vs(RECORD, f["mean"], f["step"], f["n"]) if f.get("step") else None
                        status = pub.confirmed(cname, n, f, pw, failed)
                        if status:
                            print(f"[publish] confirmation {status}", flush=True)
                elif name == "submit":
                    final = inp
                    note("submit", **inp)
                    text = "Submitted."
                else:
                    text = f"Unknown tool {name}"
            except Exception as e:  # keep the session alive; report the problem to the agent
                text = f"Tool error: {type(e).__name__}: {e}"
            note("tool", tool=name, input=inp, result=text[:4000])
            results.append({"type": "tool_result", "tool_use_id": cid, "content": text})
        messages.append({"role": "user", "content": results})
        if final:
            break

    print(f"\nSession over. {budget_line()}")
    if not final and confirmed:
        best = min(((k, v) for k, v in confirmed.items() if v["formal"].get("step") and not v["failed"]),
                   key=lambda kv: kv[1]["formal"]["step"], default=None)
        if best:
            print(f"No submit call; best clean confirmation: {best[0]} at step {best[1]['formal']['step']}.")
    for k, v in screened.items():
        b = max((x for st, x in v.items() if st >= 2500), key=lambda x: x["steps_saved"], default=None)
        if b:
            print(f"  screened {k}: best {b['steps_saved']:+.0f} steps (se {b['steps_saved_se']})")
    if final:
        print(f"Submitted: {final['name']}: {final['summary'][:600]}")
        shutil.copy(scripts[final["name"]], work / f"SUBMITTED-{stamp}-{final['name']}.py")
    if not args.mock:
        print(f"API tokens: {planner.usage}")
    print(f"Notebook: {notebook.name}")


if __name__ == "__main__":
    main()
