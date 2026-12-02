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
print("all plumbing tests passed")
