"""On PYTHONPATH for turned_rescue.sh's fetch only. The fetch must run at the pinned HEAD (the job's hash holds it), whose gpu.py judges a
fetched kernel by another job's receipt; this gives it MAIN's `reattach_code_check` (2026-12-27). Delete with turned_rescue.sh."""
import importlib.util
import os
import pathlib
import sys

os.environ.pop("PYTHONPATH", None)          # not for the children (the kaggle CLI has its own python)
sys.path.insert(0, os.getcwd())
import experiments.gpu as pinned  # noqa: E402

_s = importlib.util.spec_from_file_location("experiments.gpu_main", pathlib.Path(__file__).resolve().parents[2] / "experiments/gpu.py")
_m = sys.modules[_s.name] = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
pinned.reattach_code_check = _m.reattach_code_check
sys.path.pop(0)
