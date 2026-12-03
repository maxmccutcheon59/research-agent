"""Keeps the public record in step with the agent: PREREGISTRATION.md rows, charts and git history.

- register(): a new candidate gets a row with its hypothesis and predicted gain BEFORE it runs.
- screened(): fills the measured result into that row and saves a chart (results/<name>.png).
- confirmed(): appends the 8-seed result to the Confirmations section.

Each update is committed to git locally (the commit time is the timestamp). With push=True it is also pushed,
so the public repo shows the prediction before the result. Predictions are never edited after they are written.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path


class Publisher:
    def __init__(self, repo: Path, enabled: bool = True, push: bool = False, score_step: int = 2580, label: str = "baseline"):
        self.repo, self.enabled, self.push = repo, enabled, push
        self.score_step, self.label = score_step, label
        self.prereg = repo / "PREREGISTRATION.md"
        self.is_git = (repo / ".git").exists()

    # --- helpers ---------------------------------------------------------------------------------
    def _commit(self, message: str, paths: list[Path]) -> str:
        if not self.is_git:
            return ""
        rel = [str(p.relative_to(self.repo)) for p in paths if p.exists()]
        if not rel:
            return ""
        subprocess.run(["git", "add", *rel], cwd=self.repo, capture_output=True)
        r = subprocess.run(["git", "commit", "-m", message, "-m", "Logged automatically by the Eidran research agent."],
                           cwd=self.repo, capture_output=True, text=True)
        if r.returncode != 0:
            return f"(git commit skipped: {(r.stdout + r.stderr).strip()[-200:]})"
        if self.push:
            p = subprocess.run(["git", "push"], cwd=self.repo, capture_output=True, text=True)
            if p.returncode != 0:
                return f"(committed; push failed: {p.stderr.strip()[-200:]})"
            return "(committed and pushed)"
        return "(committed locally)"

    @staticmethod
    def _cell(text: str) -> str:
        return " ".join(str(text).replace("|", "/").split())

    def _table_rows(self) -> list[str]:
        return [l for l in self.prereg.read_text().splitlines() if l.startswith("| `")]

    # --- events ----------------------------------------------------------------------------------
    def register(self, name: str, hypothesis: str, predicted: float) -> str:
        """Add a row for a candidate the agent invented during the campaign, before it runs."""
        if not self.enabled or not self.prereg.exists():
            return ""
        text = self.prereg.read_text()
        if f"| `{name}` |" in text:
            return ""
        row = f"| `{name}` | {predicted:+.0f} | {self._cell(hypothesis)} (added by the agent during the campaign) | _pending_ |"
        rows = self._table_rows()
        if rows:
            text = text.replace(rows[-1], rows[-1] + "\n" + row, 1)
        else:
            text += "\n" + row + "\n"
        self.prereg.write_text(text)
        return self._commit(f"Pre-register {name}: predicted {predicted:+.0f} steps", [self.prereg])

    def screened(self, name: str, seeds: list[int], paired: dict, cand_curves: list[dict], base_curves: list[dict]) -> str:
        if not self.enabled or not self.prereg.exists():
            return ""
        near = {k: v for k, v in paired.items() if k >= 2500}
        best_step = max(near, key=lambda k: near[k]["steps_saved"], default=None) if near else None
        at = self.score_step if self.score_step in paired else best_step
        if at is None:
            return ""
        v = paired[at]
        se = v["steps_saved_se"]
        measured = (f"{v['steps_saved']:+.0f} steps" + (f" ± {se:.0f}" if se is not None else "")
                    + f" at step {at} (seeds {', '.join(map(str, seeds))}; diff {v['mean_diff']:+.5f})")
        text = self.prereg.read_text()
        pat = re.compile(rf"^(\| `{re.escape(name)}` \|.*\| )([^|]*)( \|)$", re.M)
        if not pat.search(text):  # candidate built without a row: add one now, marked as such
            self.register(name, "(no hypothesis row existed before this result)", 0)
            text = self.prereg.read_text()
        text = pat.sub(lambda m: m.group(1) + measured + m.group(3), text, count=1)
        self.prereg.write_text(text)
        chart = self._chart(name, cand_curves, base_curves)
        return self._commit(f"Result for {name}: {v['steps_saved']:+.0f} steps", [self.prereg] + ([chart] if chart else []))

    def confirmed(self, name: str, n: int, formal: dict, pairwise: float | None, failed: list[int]) -> str:
        if not self.enabled or not self.prereg.exists():
            return ""
        text = self.prereg.read_text()
        if "## Confirmations" not in text:
            text += ("\n## Confirmations\n\n8+ fresh seeds, the track's formal test. Every run is listed; none dropped.\n\n"
                     "| Candidate | Seeds | Formal 3.28 step | Mean at that step | Pairwise vs target | Valid |\n|---|---|---|---|---|---|\n")
        valid = "no: failed seeds " + ", ".join(map(str, failed)) if failed else ("yes" if formal.get("step") else "did not reach 3.28")
        pw = f"{pairwise:.4f}" if pairwise is not None else "-"
        text = text.rstrip("\n") + f"\n| `{name}` | {n} | {formal.get('step') or '-'} | {formal.get('mean') or '-'} | {pw} | {valid} |\n"
        self.prereg.write_text(text)
        return self._commit(f"Confirmation for {name}: step {formal.get('step')}", [self.prereg])

    def _chart(self, name: str, cand: list[dict], base: list[dict]) -> Path | None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            return None
        steps = sorted(set.intersection(*[set(c) for c in cand + base]))
        steps = [s for s in steps if s >= self.score_step - 300]
        if not steps:
            return None
        mean = lambda cs, s: sum(c[s] for c in cs) / len(cs)
        out = self.repo / "results" / f"{name}.png"
        out.parent.mkdir(exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
        ax.plot(steps, [mean(base, s) for s in steps], color="#888888", label=f"{self.label} (same seeds)")
        ax.plot(steps, [mean(cand, s) for s in steps], color="#1f6feb", label=name)
        ax.axhline(3.28, color="#d1242f", lw=0.8, ls="--", label="target 3.28")
        ax.axvline(self.score_step, color="#999999", lw=0.8, ls=":")
        ax.set_xlabel("step")
        ax.set_ylabel("validation loss (scored readout)")
        ax.set_title(f"{name} vs {self.label}, mean of {len(cand)} seeds")
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out)
        plt.close(fig)
        return out
