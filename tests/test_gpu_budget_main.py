"""Planted test for S24: a GPU charge made from a worktree reaches main's meter,
and its receipt reaches main's receipt log."""
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from experiments import gpu  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def test_worktree_charge_visible_from_main():
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        main, wt = Path(d) / "main", Path(d) / "wt"
        (main / "experiments").mkdir(parents=True)
        (main / "experiments" / "x").write_text("x\n")
        g = ["git", "-c", "user.email=t@t", "-c", "user.name=t"]
        subprocess.run(g + ["-C", str(main), "init", "-q"], check=True)
        subprocess.run(g + ["-C", str(main), "add", "experiments/x"], check=True)
        subprocess.run(g + ["-C", str(main), "commit", "-qm", "x"], check=True)
        subprocess.run(g + ["-C", str(main), "worktree", "add", "-q", "--detach",
                            str(wt)], check=True)
        cwd = os.getcwd()
        os.chdir(wt)
        try:
            path = gpu.main_checkout(wt / "experiments") / "gpu_budget.json"
            assert path == main.resolve() / "experiments" / "gpu_budget.json", path
            assert gpu.Budget(path).charge("kaggle", 3600, job_id="planted")
        finally:
            os.chdir(cwd)
        seen = gpu.Budget(main / "experiments" / "gpu_budget.json")
        assert seen.data["charged_jobs"]["planted"]["hours"] == 1.0
        assert not (wt / "experiments" / "gpu_budget.json").exists()
        # The module as a worktree would import it: both files resolve to main.
        shutil.copy(gpu.__file__, wt / "experiments" / "gpu.py")
        spec = importlib.util.spec_from_file_location(
            "experiments._gpu_wt", wt / "experiments" / "gpu.py")
        mod = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod.SUBMISSION_LOG == main.resolve() / "experiments" / "gpu_submissions.jsonl", mod.SUBMISSION_LOG
        assert mod.BUDGET_FILE == main.resolve() / "experiments" / "gpu_budget.json"
        # S26: the CPU meter, imported from the worktree, resolves to main too.
        for f in ("cpu_budget.py", "rtf.py", "protocol.py"):
            shutil.copy(Path(gpu.__file__).parent / f, wt / "experiments" / f)
        sys.path.insert(0, str(wt))
        saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "experiments" or k.startswith("experiments.")}
        try:
            import experiments.cpu_budget as cb
            assert Path(cb.__file__).resolve().parent == (wt / "experiments").resolve()
            assert cb.BUDGET_FILE == main.resolve() / "experiments" / "cpu_budget.json", cb.BUDGET_FILE
        finally:
            sys.path.remove(str(wt))
            for k in [k for k in sys.modules if k == "experiments" or k.startswith("experiments.")]:
                del sys.modules[k]
            sys.modules.update(saved)
    # Outside git it falls back to the given dir; the real module points at main.
    with tempfile.TemporaryDirectory(dir="/data/tmp") as d:
        assert gpu.main_checkout(Path(d)) == Path(d)
    common = subprocess.run(["git", "-C", str(REPO), "rev-parse",
                             "--path-format=absolute", "--git-common-dir"],
                            capture_output=True, text=True).stdout.strip()
    assert gpu.BUDGET_FILE == Path(common).parent / "experiments" / "gpu_budget.json"


if __name__ == "__main__":
    test_worktree_charge_visible_from_main()
    print("PASS 1/1")
