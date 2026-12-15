"""INBOX 12-15: `gpu.KAGGLE_TORCH_FIX` (the Pascal torch pin prepended to every
Kaggle GPU kernel) must not touch a GPU that does not need it.

The prefix is EXECUTED here with pip/nvidia-smi stubbed:
1. T4 (compute capability 7.5): no pip install, no PIP_CONSTRAINT, no pin file —
   SB3 2.9.2 (torch>=2.8) can then install on the ambient torch.
2. P100 (6.0), pin installs: torch 2.5.1 + torchvision 0.20.1 installed, the
   constraint written — the Pascal behaviour is kept.
3. P100, pin fails (py3.13 has no 2.5.1 wheel): no constraint is written over a
   torch that is not 2.5.1.
4. nvidia-smi missing: treated as Pascal (the old behaviour).
Mutant: the pre-fix prefix (commit 3cca32d1) must fail check 1 and check 3.

Run: python -m tests.test_kaggle_torch_fix  (no network, no quota)
"""
import importlib.metadata
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import gpu  # noqa: E402

PRE_FIX = "3cca32d1"


def _run_prefix(src: str, cc, pin_installs: bool) -> dict:
    """Execute a prefix; return the pip calls, constraint env and pin file."""
    pin = Path(tempfile.mkdtemp(dir="/data")) / "pin.txt"
    src = src.replace("/tmp/jack_torch_pin.txt", str(pin))
    ver = {"torch": "2.11.0", "torchvision": "0.26.0"}
    pips = []

    class R:
        def __init__(self, out=""):
            self.stdout, self.returncode = out, 0

    def run(cmd, *a, **k):
        if cmd[0] == "nvidia-smi":
            if cc is None:
                raise FileNotFoundError("nvidia-smi")
            return R(f"{cc}\n")
        if "pip" in cmd:
            pips.append(cmd)
            if pin_installs:
                for c in cmd:
                    if c.startswith("torch=="):
                        ver["torch"] = c[7:]
                    if c.startswith("torchvision=="):
                        ver["torchvision"] = c[13:]
        return R()

    def version(name):
        if name in ver:
            return ver[name]
        raise importlib.metadata.PackageNotFoundError(name)

    saved = (subprocess.run, importlib.metadata.version, os.environ.get("PIP_CONSTRAINT"))
    os.environ.pop("PIP_CONSTRAINT", None)
    subprocess.run, importlib.metadata.version = run, version
    try:
        exec(compile(src, "prefix", "exec"), {"__name__": "kernel"})
        cons = os.environ.get("PIP_CONSTRAINT")
    finally:
        subprocess.run, importlib.metadata.version = saved[0], saved[1]
        os.environ.pop("PIP_CONSTRAINT", None)
        if saved[2] is not None:
            os.environ["PIP_CONSTRAINT"] = saved[2]
    return {"pips": pips, "constraint": cons,
            "pin": pin.read_text() if pin.exists() else None, "torch": ver["torch"]}


def checks(src: str) -> dict:
    t4 = _run_prefix(src, 7.5, True)
    p100 = _run_prefix(src, 6.0, True)
    p100_miss = _run_prefix(src, 6.0, False)
    no_smi = _run_prefix(src, None, True)
    return {
        "t4_untouched": not t4["pips"] and t4["constraint"] is None and t4["pin"] is None,
        "p100_pinned": (p100["torch"] == "2.5.1" and p100["constraint"] is not None
                        and p100["pin"] == "torch==2.5.1\ntorchvision==0.20.1\n"),
        "p100_miss_no_constraint": (bool(p100_miss["pips"])
                                    and p100_miss["constraint"] is None),
        "no_smi_is_pascal": no_smi["torch"] == "2.5.1" and no_smi["constraint"] is not None,
    }


def main() -> int:
    new = checks(gpu.KAGGLE_TORCH_FIX)
    old_src = subprocess.run(["git", "-C", str(ROOT), "show", f"{PRE_FIX}:experiments/gpu.py"],
                             capture_output=True, text=True, check=True).stdout
    ns = {}
    a = old_src.index('KAGGLE_TORCH_FIX = """')
    exec(old_src[a:old_src.index('"""\n', a + 22) + 4], ns)
    old = checks(ns["KAGGLE_TORCH_FIX"])
    for k, v in new.items():
        print(f"{'PASS' if v else 'FAIL'} {k}")
    mutant_caught = not old["t4_untouched"] and not old["p100_miss_no_constraint"]
    print(f"{'PASS' if mutant_caught else 'FAIL'} mutant (pre-fix prefix) caught: {old}")
    ok = all(new.values()) and mutant_caught
    print("ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
