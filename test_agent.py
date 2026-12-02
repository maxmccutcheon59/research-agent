"""Plumbing tests with the mock trainer (no GPU, no API): python test_agent.py"""
import io, os, shutil, subprocess, sys, contextlib
from pathlib import Path
import agent

def run(script, env=None):
    agent.MockPlanner.__init__ = lambda self: (setattr(self, "usage", {}), setattr(self, "script", list(script)))[0]
    shutil.rmtree("/tmp/eidran-mock-repo", ignore_errors=True)
    out = io.StringIO()
    old = dict(os.environ); os.environ.update(env or {})
    sys.argv = ["agent.py", "--mock"]
    try:
        with contextlib.redirect_stdout(out):
            agent.main()
    finally:
        os.environ.clear(); os.environ.update(old)
    return out.getvalue()

notebook_text = lambda: max(Path("runs/mock").glob("notebook-*.jsonl"), key=os.path.getmtime).read_text()

# 1. Confirming an unscreened candidate is refused.
run([("make_candidate", {"name": "c", "base": "baseline", "edits": [{"old": "MOCK_EFFECT = 0.0", "new": "MOCK_EFFECT = -0.004"}],
                         "hypothesis": "h", "predicted_steps_saved": 50}),
     ("confirm", {"name": "c"}), ("submit", {"name": "c", "summary": "s"})])
assert "Screen c against the baseline before confirming" in notebook_text()
# 2. A no-op edit is refused.
o = run([("make_candidate", {"name": "noop", "base": "baseline", "edits": [{"old": "MOCK_EFFECT = 0.0", "new": "MOCK_EFFECT = 0.0"}],
                             "hypothesis": "h", "predicted_steps_saved": 0}), ("submit", {"name": "baseline", "summary": "s"})])
assert "leave the script unchanged" in notebook_text()
# 3. A transient crash is retried and not cached as a failure.
marker = "/tmp/eidran-failmark"; Path(marker).unlink(missing_ok=True)
o = run([("make_candidate", {"name": "b", "base": "baseline", "edits": [{"old": "MOCK_EFFECT = 0.0", "new": "MOCK_EFFECT = -0.004"}],
                             "hypothesis": "h", "predicted_steps_saved": 50}),
         ("screen", {"name": "b", "seeds": [0, 1]}), ("submit", {"name": "b", "summary": "s"})], {"MOCK_FAIL_ONCE": marker})
assert "steps saved" in notebook_text() and "a1.txt" in "".join(p.name for p in Path("runs/mock/logs").glob("*")), o
# 4. Publishing: an agent-made candidate gets a row before it runs, then its result, a chart and git commits.
import tempfile
pub_dir = Path(tempfile.mkdtemp())
(pub_dir / "PREREGISTRATION.md").write_text("| Candidate | Predicted | Hypothesis | Measured |\n|---|---|---|---|\n| `preset_x` | +5 | h | _pending_ |\n")
subprocess.run(["git", "init", "-q"], cwd=pub_dir)
subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "init"], cwd=pub_dir)
os.environ.setdefault("GIT_AUTHOR_NAME", "t"); os.environ.setdefault("GIT_AUTHOR_EMAIL", "t@t")
os.environ.setdefault("GIT_COMMITTER_NAME", "t"); os.environ.setdefault("GIT_COMMITTER_EMAIL", "t@t")
sys_argv_extra = ["--publish", "local", "--publish-dir", str(pub_dir)]
_orig = run
def run_pub(script, env=None):
    agent.MockPlanner.__init__ = lambda self: (setattr(self, "usage", {}), setattr(self, "script", list(script)))[0]
    shutil.rmtree("/tmp/eidran-mock-repo", ignore_errors=True)
    sys.argv = ["agent.py", "--mock"] + sys_argv_extra
    with contextlib.redirect_stdout(io.StringIO()):
        agent.main()
run_pub([("make_candidate", {"name": "newidea", "base": "baseline", "edits": [{"old": "MOCK_EFFECT = 0.0", "new": "MOCK_EFFECT = -0.004"}],
                             "hypothesis": "a new idea", "predicted_steps_saved": 40}),
         ("screen", {"name": "newidea", "seeds": [0, 1]}), ("confirm", {"name": "newidea", "n": 8}),
         ("submit", {"name": "newidea", "summary": "s"})])
pr = (pub_dir / "PREREGISTRATION.md").read_text()
assert "| `newidea` | +40 | a new idea (added by the agent during the campaign) |" in pr, pr
assert "_pending_" not in pr.split("`newidea`")[1].split("\n")[0], pr
assert "## Confirmations" in pr and "`newidea` | 8 |" in pr, pr
log = subprocess.run(["git", "log", "--format=%s"], cwd=pub_dir, capture_output=True, text=True).stdout
assert "Pre-register newidea" in log and "Result for newidea" in log and "Confirmation for newidea" in log, log
assert log.index("Result for newidea") < log.index("Pre-register newidea"), "prediction must be committed before the result"
# 5. Published baseline logs are used as free cached runs.
from bench import Bench
logs = Path(tempfile.mkdtemp())
for sd in (0, 1):
    (logs / f"A40_seed{sd}_x.txt").write_text("".join(f"step:{k}/2900 val_loss:3.3 val_ema_loss:{3.29 - k * 1e-5:.5f}\n" for k in range(2600, 2905, 5)))
scr = Path(tempfile.mkdtemp()) / "b.py"; scr.write_text("x = 1\n")
bb = Bench(Path("/tmp"), Path(tempfile.mkdtemp()), ["0"], mock=True)
assert bb.import_logs(scr, logs, 2800) == [0, 1]
assert bb.uncached(scr, [0, 1, 2], 2800) == 1 and bb.spent() == 0
assert max(map(int, bb.run(scr, [0], 2800)[0]["curve"])) == 2800
print("all plumbing tests passed")
