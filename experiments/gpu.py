"""One job contract, two executors.

Tier 2 onward needs a GPU, and this box has none. What it has is two EPHEMERAL
free tiers — Colab (T4, VM torn down after the script) and Kaggle (30 h/week,
P100 or 2xT4, 12 h session cap). Neither offers a persistent process, so the unit
of work is: ship a self-contained script, run it, retrieve artifacts, forget the
machine.

The contract exists so a job never has to know which backend it landed on. That
is what makes failover (T0.11) a routing decision rather than a rewrite, and it
is why the 30 free Kaggle hours can be spent deliberately — short jobs go to
Colab, long ones to Kaggle, and neither choice touches the job.

Credentials live on this box and only this box: Colab's ADC at ~/.config/gcloud,
Kaggle's token at ~/.kaggle/access_token. That is precisely why the ladder loop
runs here rather than in a cloud runner.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .protocol import is_code_dirt, porcelain_path

JOB_ROOT = "/data/tmp/gpu"

COLAB = "/data/venvs/colab/bin/colab"
KAGGLE = "/data/venvs/kaggle/bin/kaggle"


def main_checkout(here: Path) -> Path:
    """The MAIN checkout owning `here` (S24): a worktree's charge must reach
    main's meter — W48's 19 Kaggle-h were billed only inside three worktrees
    and main read the week as 0 h. Falls back to `here` outside git."""
    try:
        out = subprocess.run(
            ["git", "-C", str(here), "rev-parse", "--path-format=absolute",
             "--git-common-dir", "--show-toplevel"], capture_output=True,
            text=True, timeout=10).stdout.split("\n")
        return Path(out[0]).parent / Path(here).resolve().relative_to(out[1])
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return here


BUDGET_FILE = main_checkout(Path(__file__).resolve().parent) / "gpu_budget.json"

# Append-only receipt for every remote dispatch. See `_record_submission`.
SUBMISSION_LOG = BUDGET_FILE.parent / "gpu_submissions.jsonl"  # main's too (S24)

# Job ids of every remote dispatch THIS PROCESS has made since the last drain,
# appended by `submit()` and drained by `protocol.run_spec` into the ledger
# record (`Result.gpu_job_id`). Overseer B3, carried three audits: the receipt
# log and the ledger shared no field, so "which hours bought which result" was
# answerable only by timestamp arithmetic — a coincidence of durations, not an
# audit trail. Folding it in at the recorder means no spec has to remember
# (only T1.02 ever did).
_SUBMITTED_JOB_IDS: list[str] = []

# Reattaches that went ahead DESPITE the pushed kernel's code differing from
# the local script (JACK_REATTACH_ACCEPT_MISMATCH), drained by the recorder
# into the row's `message`. Overseer 20th-audit B1: TA.02's PASS names
# `impl_sha f30e1ba6…` for numbers produced by `2e7ec096…`, because
# JACK_REUSE_KERNEL skips the push while `run_spec` stamps the LOCAL tree at
# recording time — staleness was built to catch a certificate about OLDER code
# and has no instrument for one about NEWER code. The invariant is not "the
# sha is current"; it is "the sha is the sha of what executed", so a tolerated
# divergence must reach the ledger row, not just this process's stderr.
_REATTACH_MISMATCHES: list[dict] = []


def drain_reattach_mismatches() -> list[dict]:
    """Return and clear tolerated reattach code mismatches, oldest first.

    Same drain discipline as `drain_job_ids`: the recorder drains before a
    spec's runs (so another spec's leftovers cannot be attributed to it) and
    after them (to fold this spec's divergences into its ledger record).
    """
    out = list(_REATTACH_MISMATCHES)
    _REATTACH_MISMATCHES.clear()
    return out


# Provider-metered seconds for the same window, appended once per attempt
# result (including failed attempts — they spent quota too) and drained by the
# recorder into `Result.compute_s`. Overseer 17th-audit B3: `duration_s` names
# the recording call, not the work, so LC.03's record read 0.02 s for ~45 h of
# GPU; this is the field that names the work.
_SUBMITTED_CHARGE_S: list[float] = []


def drain_charge_seconds() -> Optional[float]:
    """Summed metered seconds since the last drain, None when nothing remote ran.

    None, never 0.0, for the no-dispatch case — the `Arm.cost` lesson: a
    sentinel that is also a valid value cannot be detected, and a CPU-only run
    has NO remote compute cost rather than a zero one.
    """
    if not _SUBMITTED_CHARGE_S:
        return None
    total = sum(_SUBMITTED_CHARGE_S)
    _SUBMITTED_CHARGE_S.clear()
    return total


def drain_job_ids() -> list[str]:
    """Return and clear the job ids `submit()` recorded since the last drain.

    Deduplicated, order preserved. The recorder drains BEFORE a spec's runs
    (so another spec's leftovers cannot be attributed to it) and AFTER them
    (to fold this spec's dispatches into its ledger record). A test that
    drives `submit()` through stub backends must also drain in its own
    cleanup, or its stub ids would reach the ledger as fiction — the same
    scar as `_probe_submit` writing stub receipts into the real
    `gpu_submissions.jsonl`, one field over.
    """
    out = list(dict.fromkeys(_SUBMITTED_JOB_IDS))
    _SUBMITTED_JOB_IDS.clear()
    return out

# Kaggle's free allowance. Colab's is unpublished and elastic, so it is not
# budgeted — it is simply tried first for short work.
KAGGLE_WEEKLY_HOURS = 30.0
# S12: the TPU has its own weekly line on Kaggle's meter (`kaggle quota`).
KAGGLE_TPU_WEEKLY_HOURS = 20.0
KAGGLE_T4, KAGGLE_TPU = "nvidiaTeslaT4", "TpuV6E8"

# Hours a provider billed for a run that returned nothing get their own bucket
# per week: `{backend}` is work, `{backend}_failed` is waste. Both count against
# the quota; only one of them bought anything.
FAILED_SUFFIX = "_failed"

# How many job ids the budget remembers for idempotency. Only a reattach needs
# to find its own id, and that happens within hours of the original push.
MAX_TRACKED_JOBS = 500

# Per-job overrun mark (99th audit B4; D31 pending on the ceiling question —
# this marks, it caps NOTHING). A job whose billed hours exceed its own declared
# `est_hours` by more than this fraction gets an `overruns` entry and a stderr
# print, on EVERY backend. 0.25 is stated, not derived: comfortably below the
# two measured colab overruns that motivated the mark (47% and 55%, 2026-09-14)
# and above poll-granularity jitter. The comparison is against a number the
# dispatcher already declares for itself — no new threshold gates anything,
# `remaining("colab")` still returns infinity, and no dispatch is refused that
# was permitted before this constant existed.
PER_JOB_OVERRUN_MARGIN = 0.25

# Colab VMs start in /content, and `colab download` will not resolve a relative
# remote path. Verified 2026-08-04.
COLAB_CWD = "/content"

# S5 (2026-11-12): three finished Colab runs (T1.08 x2, T1.14) lost their result
# when the kept-session DOWNLOAD lost the VM; the stdout had arrived. So a
# fetching job is wrapped: whatever happens, its `finally` prints each fetch file
# as one `JACKFILE <basename> <b64 zlib>` line, and a failed download is
# recovered from that line. `colab run` executes the file as ONE kernel cell, so
# atexit never fires — try/finally around exec() is the hook that does.
CARRY_MAX_BYTES = 4_000_000
STDOUT_DIR = Path("/data/jack-logs/gpu_stdout")


def carry_wrap(script: Path, remote_paths: list[str]) -> Path:
    """A copy of `script` that prints every fetch file to stdout on the way out."""
    out = script.with_name(script.stem + "_carry.py")
    out.write_text(
        f"_JX_BODY = {script.read_text()!r}\n"
        "try:\n    exec(compile(_JX_BODY, 'job.py', 'exec'))\nfinally:\n"
        "    import base64 as _b, os as _o, zlib as _z\n"
        f"    for _p in {list(remote_paths)!r}:\n"
        f"        if _o.path.isfile(_p) and _o.path.getsize(_p) <= {CARRY_MAX_BYTES}:\n"
        "            print('JACKFILE', _o.path.basename(_p), _b.b64encode(_z.compress("
        "open(_p, 'rb').read())).decode(), flush=True)\n")
    return out


def carried_file(stdout: str, key: str) -> Optional[bytes]:
    """The bytes of the LAST `JACKFILE <key> ...` line in stdout, or None."""
    import base64, zlib
    for line in reversed((stdout or "").splitlines()):
        parts = line.split(" ")
        if len(parts) == 3 and parts[0] == "JACKFILE" and parts[1] == key:
            try:
                return zlib.decompress(base64.b64decode(parts[2]))
            except Exception:
                return None
    return None


def colab_busy() -> str:
    """The server's live Colab sessions, "; "-joined; "" when none (or unreadable).
    Colab runs ONE session per account: a second job beside a live one dies in
    seconds as a bare "exit 1" (UB.10 pilot beside T1.14, 2026-11-12)."""
    try:
        rc, out, _ = _run([COLAB, "--auth", "adc", "sessions"], 60)
    except Exception:
        return ""
    return "; ".join(ln.strip() for ln in out.splitlines() if "| Hardware:" in ln)

def colab_reap(client, local_endpoints) -> list:
    """Unassign every server-side Colab VM that has no local session; return their
    endpoints. `colab run`'s assign POST can time out at 120 s while the server
    assigns the VM anyway (3 of 5 submits on 2026-11-24): that orphan is never
    recorded locally, so nothing stops it and every later submit is refused as
    "session busy". A recorded (live) session is never touched. Self-contained:
    its source also runs inside the colab venv (colab_reap_orphans)."""
    gone = []
    for a in client.list_assignments():
        if a.endpoint not in local_endpoints:
            client.unassign(a.endpoint)
            gone.append(a.endpoint)
    return gone


def colab_reap_orphans() -> list:
    """colab_reap against the real account, run in the colab CLI's own venv."""
    import inspect
    src = (inspect.getsource(colab_reap) + "import json\n"
           "from colab_cli.common import State\nfrom colab_cli.auth import AuthProvider\n"
           "s = State(); s.auth_provider = AuthProvider.ADC\n"
           "print(json.dumps(colab_reap(s.client, "
           "{v.endpoint for v in s.store.list().values()})))\n")
    try:
        rc, out, _ = _run([str(Path(COLAB).with_name("python")), "-c", src], 180)
        return json.loads(out.strip().splitlines()[-1]) if rc == 0 else []
    except Exception:
        return []


# Kaggle assigns a Tesla P100 (sm_60) regardless of the accelerator requested —
# nvidiaTeslaT4 and gpuT4x2 both return P100 — while its preinstalled
# torch 2.10+cu128 ships kernels for sm_70 and above only. Every CUDA op then
# raises "no kernel image is available for execution on the device".
# cu121 wheels are the last line carrying Pascal, so jobs prepend this.
# Verified 2026-08-04: torch 2.5.1+cu121, arch_list sm_50..sm_90, matmul OK.
# By 2026-12 Kaggle hands a real T4 (sm_75) — so the fix now gates on the GPU.
KAGGLE_TORCH_FIX = """
import subprocess as _sp, sys as _sys, os as _os
import importlib.metadata as _md
def _torch_v():
    try:
        return _md.version("torch")
    except _md.PackageNotFoundError:
        return ""
def _tv_v():
    try:
        return _md.version("torchvision")
    except _md.PackageNotFoundError:
        return ""
# 2026-12-15: Kaggle's GPU image is now py3.13 + torch 2.11 on a T4 (sm_75).
# torch 2.5.1 has no cp313 wheel, so the pin below failed, the ambient torch
# stayed — and the constraint still said torch==2.5.1, so every later install
# of SB3 2.9.2 (torch>=2.8) died at ResolutionImpossible (J53 probe
# jack-ladder-1797299887). The fix is for Pascal: it runs only when the GPU
# reports compute capability < 7.0 (or none — the old behaviour), and the
# constraint is written only when torch 2.5.1 actually got installed.
def _jack_cc():
    try:
        _r = _sp.run(["nvidia-smi", "--query-gpu=compute_cap",
                      "--format=csv,noheader"], capture_output=True,
                     text=True, timeout=60)
        return float(_r.stdout.split()[0])
    except Exception:
        return 0.0
_JACK_CC = _jack_cc()
print("GPU_CC", _JACK_CC or "UNKNOWN", flush=True)
if _JACK_CC < 7.0:
    _sp.run([_sys.executable, "-m", "pip", "install", "-q", "torch==2.5.1",
             "--index-url", "https://download.pytorch.org/whl/cu121"], check=False)
    # 2026-08-13: the exact-pin install above started failing UPSTREAM — torch
    # 2.5.1's metadata pins nvidia-cudnn-cu12==9.1.0.70 and the package index no
    # longer serves that version (nearest survivor 9.1.1.17), so pip resolution
    # fails after downloading the 780 MB wheel, check=False swallows it, and the
    # AMBIENT torch (sm_70+, no Pascal kernels) silently stays: the P100 warns
    # "sm_60 is not compatible" and every CUDA op is doomed. Detect the miss and
    # fall back to --no-deps plus the nearest available cudnn 9.1.x — CUDA 12.x
    # runtime libraries are minor-version compatible, and what the P100 needs is
    # torch's own sm_60 fatbins, not exact dependency pins. The kernel prints
    # TORCH_PIN so the console log says which torch actually ran.
    if not _torch_v().startswith("2.5.1"):
        _sp.run([_sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                 "torch==2.5.1", "--index-url",
                 "https://download.pytorch.org/whl/cu121"], check=False)
        _sp.run([_sys.executable, "-m", "pip", "install", "-q",
                 "nvidia-cudnn-cu12==9.1.1.17"], check=False)
    # torchvision must move WITH torch: the ambient 0.25.0+cu128 was built
    # against torch 2.10, and under 2.5.1 its C++ ops fail to register
    # ("operator torchvision::nms does not exist") — which surfaces two
    # imports away, inside transformers' image_utils, as Dinov2Model refusing
    # to import (kernel jack-ladder-1786598450, 2026-08-13, 251 s in). 0.20.1
    # is torch 2.5.1's published pair. This pin is keyed on the INSTALLED
    # torchvision, never on which torch install path ran: it first lived inside
    # the fallback branch above, and when the upstream cudnn index healed
    # (2026-08-19, kernel jack-ladder-1787166872) the primary install succeeded,
    # the branch stopped firing, and the ambient torchvision came back — the fix
    # had repaired the failure that motivated it, not the invariant.
    if _torch_v().startswith("2.5.1") and not _tv_v().startswith("0.20.1"):
        _sp.run([_sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                 "torchvision==0.20.1", "--index-url",
                 "https://download.pytorch.org/whl/cu121"], check=False)
print("TORCH_PIN", _torch_v() or "MISSING", "TV_PIN", _tv_v() or "MISSING",
      flush=True)
# Pin torch for every later pip install in this job. On 2026-08-09 T2.02's own
# dependency install (stable-baselines3, whose torch range 2.5.1 satisfies)
# nevertheless dragged torch up to 2.13.0+cu130 — no sm_60 kernels — and the
# P100 died in .to(device) six minutes in. PEP 440 says ==2.5.1 is satisfied
# by the installed 2.5.1+cu121, so constrained installs leave it alone, and a
# dependency that genuinely cannot live with 2.5.1 now fails resolution loudly
# instead of silently un-fixing Pascal.
if _torch_v().startswith("2.5.1"):
    open("/tmp/jack_torch_pin.txt", "w").write("torch==2.5.1\\ntorchvision==0.20.1\\n")
    _os.environ["PIP_CONSTRAINT"] = "/tmp/jack_torch_pin.txt"
    for _m in [m for m in list(_sys.modules) if m.startswith("torch")]:
        del _sys.modules[_m]
"""


REPO_URL = "https://github.com/JannoLouwrens/JackTheLearner"


def repo_preamble(ref: str = "main") -> str:
    """Put the repo on an ephemeral machine that has never seen it.

    Every training spec from Tier 1 onward needs UnifiedBrain, and shipping it
    inline is not viable — it is 4700 lines and it drifts. The repo is public, so
    the cheapest correct answer is to clone it and pin a ref, which also makes a
    GPU result attributable to an exact commit rather than to "whatever was on the
    box that day".

    Only numpy is needed beyond torch, and both backends ship it, so there is no
    dependency install to go wrong.
    """
    return f"""
import subprocess as _sp, sys as _sys, os as _os
_sp.run(["git", "clone", "--depth", "50", "-q", "{REPO_URL}", "/tmp/jack"], check=True)
# A pin more than 50 commits behind main is not in the shallow clone (J18,
# 11-25: forge g5/g7 died here in 5 s). Fetch that one commit and retry.
if _sp.run(["git", "-C", "/tmp/jack", "checkout", "-q", "{ref}"]).returncode:
    _sp.run(["git", "-C", "/tmp/jack", "fetch", "-q", "--depth", "1", "origin", "{ref}"], check=True)
    _sp.run(["git", "-C", "/tmp/jack", "checkout", "-q", "FETCH_HEAD"], check=True)
_sys.path.insert(0, "/tmp/jack")
_os.environ["MUJOCO_GL"] = "disabled"
# Backend-neutral output directory. Colab VMs start in /content; Kaggle kernels
# must write to /kaggle/working or the file is never collected. A job that
# hardcodes either one breaks the moment failover moves it (T0.11), so jobs write
# to JACK_OUT and never name a backend.
JACK_OUT = "/kaggle/working" if _os.path.isdir("/kaggle/working") else "/content"
_os.environ["JACK_OUT"] = JACK_OUT
print("JACK_OUT", JACK_OUT, flush=True)
print("REPO", _sp.run(["git", "-C", "/tmp/jack", "rev-parse", "--short", "HEAD"],
                      capture_output=True, text=True).stdout.strip(), flush=True)
# The job certifies its OWN clone: the full sha it actually checked out, in a
# marker line `submit` compares against the attempt receipt's head — repair (ii)
# of `gpu-receipt-head-is-push-time-not-kernel-time`. (i) pins the ref, but
# `build_job(verify=False)`, a hand-passed branch name, and a failed resolve all
# bypass (i); this line is what makes those cases loud instead of silent.
print("CLONED_HEAD", _sp.run(["git", "-C", "/tmp/jack", "rev-parse", "HEAD"],
                             capture_output=True, text=True).stdout.strip(), flush=True)
"""


def offending_dirt(porcelain_lines) -> list:
    """Which uncommitted lines mean the GPU would run DIFFERENT code than we test.

    OUTPUTS, not inputs, are excluded. These are written BY a run and never read
    by the remote job, so a modification to one says nothing about whether the
    GPU's code matches ours. Including them deadlocked the guard against itself:
    `Budget.charge()` writes `gpu_budget.json` at the end of every job, so the
    first GPU run dirtied the tree and blocked the second. A guard that fails on
    its own side effects trains people to bypass it.

    The exclusion is `protocol.is_code_dirt` — NOT a second list that happens to
    agree. On 2026-08-12 the two lists disagreed by exactly one entry each way:
    this file knew `gpu_budget.json` was an output and `protocol.py` did not,
    while `protocol.py`'s stamp called a `LOOP_JOURNAL.md` edit uncommitted code
    and blocked 47 specs on it. Both organs answer ONE question — does this
    uncommitted file mean the code moved — so there is now one predicate and
    zero permitted difference. T0.22 P15 pins them together.

    A function over a fixture list, not an inline filter over the real tree, for
    the reason `is_code_dirt` was extracted: a predicate exercisable only by
    dirtying the repo it audits is a predicate nothing will ever test.
    """
    return [ln for ln in porcelain_lines if is_code_dirt(ln)]


_EXP_TEXT: Optional[str] = None


def reaches_vm(path: str, root: Optional[Path] = None) -> bool:
    """Could the remote job load this file? S7(1), after 11-15: a dashboard
    file nobody imports ended D1.0's 5.9 GPU-h slice at a unit boundary.

    Everything under `experiments/` counts (the job body is built there). Any
    other path counts only if some `experiments/**/*.py` names it — the module
    stem for a `.py`, the file name otherwise (`test_*.py` proofs are not job
    code and are not read, or this guard's own test would name its fixtures).
    Conservative by construction: a
    false mention keeps the old refusal; only a file no experiment code names
    (dashboard/*, a status script) stops being fatal.
    Ruling 120 (S18): `docs/**` and `*.md` are outputs, never dirt — a dirty
    `docs/ORDERS.md` (named by coverage.py) killed the ear's Colab loop 11-25."""
    if path.startswith("docs/") or path.endswith(".md"):
        return False
    if not path or path.startswith("experiments/"):
        return True
    global _EXP_TEXT
    if _EXP_TEXT is None or root is not None:
        base = root or Path(__file__).parent.parent
        _EXP_TEXT = "\n".join(p.read_text(errors="ignore")
                              for p in (base / "experiments").rglob("*.py")
                              if not p.name.startswith("test_"))
    p = Path(path)
    return (p.stem if p.suffix == ".py" else p.name) in _EXP_TEXT


def split_dirt(porcelain_lines, root: Optional[Path] = None) -> tuple[list, list]:
    """(fatal, foreign): code dirt the VM could load vs dirt it never sees.
    The foreign list is named in the submission row, never fatal."""
    fatal, foreign = [], []
    for ln in offending_dirt(porcelain_lines):
        (fatal if reaches_vm(porcelain_path(ln), root) else foreign).append(ln)
    return fatal, foreign


def untracked_code(paths) -> list:
    """Untracked files the clone would lack: `.py` under experiments/ only."""
    return [p for p in paths if p.startswith("experiments/") and p.endswith(".py")]


def _foreign_dirt() -> list:
    p = subprocess.run(["git", "-C", str(Path(__file__).parent.parent), "status",
                        "--porcelain", "--untracked-files=no"],
                       capture_output=True, text=True)
    return split_dirt(p.stdout.splitlines())[1] if p.returncode == 0 else []


def assert_ref_is_current(ref: str = "main") -> None:
    """Refuse to ship a job whose code is not the code being tested.

    The VM clones from GitHub, so anything uncommitted or unpushed simply is not
    there. On 2026-08-05 that cost two GPU runs and produced a WRONG DIAGNOSIS:
    a fix to UnifiedBrain existed only in the working tree, the clone ran the
    published file, and the job died on both backends with a terse "exit 1" that
    looked like an infrastructure fault rather than stale code. Worse was the
    near-miss before it -- had the missing method been an OPTIONAL path instead of
    an AttributeError, the run would have SUCCEEDED and silently measured the old
    model, and the ladder would have recorded that number as evidence.

    A GPU result is only attributable to a commit if the commit is what ran. So
    this is checked, not documented.
    """
    def git(*a) -> tuple[int, str]:
        p = subprocess.run(["git", "-C", str(Path(__file__).parent.parent), *a],
                           capture_output=True, text=True)
        return p.returncode, p.stdout.strip()

    rc, dirty = git("status", "--porcelain", "--untracked-files=no")
    if rc == 0 and dirty:
        offending = split_dirt(dirty.splitlines())[0]
        if offending:
            raise RuntimeError(
                "Uncommitted changes to tracked files -- the GPU would run "
                "DIFFERENT code than you are testing:\n"
                + "\n".join(offending) + "\nCommit and push first."
            )

    # UNTRACKED experiment code is invisible to the line above, and that is a
    # separate question rather than a wider version of the same one: that check
    # asks "did TRACKED code move since the commit", this one asks "is there
    # code the clone will simply NOT HAVE". `--untracked-files=no` cannot see a
    # brand-new file at all, so a spec whose only copy is unversioned passes
    # the guard and then does not exist on the VM. SM.03 was the live
    # demonstration: 710 lines, registered, smoke-tested, untracked for 4.5
    # days, and a dispatch of it any time in that window would have cloned a
    # repo without it. (36th audit B7, carried to the 45th.)
    #
    # Deliberately narrow — `.py` under `experiments/` only. A guard that fires
    # on ordinary junk in the tree trains people to bypass it, which is the
    # failure `offending_dirt` above was written to end; scratch artifacts and
    # untracked data are not code the job would import.
    rc, untracked = git("ls-files", "--others", "--exclude-standard",
                        "--", "experiments")
    if rc == 0 and untracked:
        new_code = untracked_code(untracked.splitlines())
        if new_code:
            raise RuntimeError(
                "Untracked experiment code -- the VM clones from GitHub, so "
                "these files would NOT exist on it:\n"
                + "\n".join(f"  {ln}" for ln in new_code)
                + "\nCommit and push first (git add <path>; git commit -- "
                  "<path>)."
            )

    git("fetch", "-q", "origin")
    rc, _ = git("merge-base", "--is-ancestor", "HEAD", f"origin/{ref}")
    if rc != 0:
        _, head = git("log", "--oneline", "-1")
        raise RuntimeError(
            f"HEAD ({head}) is not on origin/{ref}. The VM clones from GitHub, so "
            "unpushed work is invisible to it. Push before submitting."
        )


def _jobdir() -> str:
    """One scratch folder per job, under /data/tmp/gpu (S11): the folders used
    to land loose in /data with nothing removing them (136 by 11-24).
    `scripts/reap_gpu_tmp.py`, run by regate.sh, removes one a day after its
    last write once every output has a byte-identical copy in /data/jack-logs."""
    os.makedirs(JOB_ROOT, exist_ok=True)
    return tempfile.mkdtemp(dir=JOB_ROOT)


def build_job(body: str, ref: str = "main", verify: bool = True) -> Path:
    """Wrap a script body into a runnable job file: clone the repo, then run it.

    verify=True refuses to build unless HEAD is committed and pushed, because a
    result computed from stale code is worse than no result -- it looks like
    evidence. Pass verify=False only for jobs whose body is fully self-contained.
    """
    if verify:
        assert_ref_is_current(ref)
        if ref == "main":
            # Repair (i) of `gpu-receipt-head-is-push-time-not-kernel-time`:
            # resolve the dispatch HEAD to a full sha and pin THAT, so the
            # kernel checks out a commit, never a branch. A branch checkout
            # means "whatever origin/main is at CLONE time", and a push inside
            # the dispatch-to-clone window puts a wrong commit id on a ledger
            # row (measured 2026-09-30: attempt head 5eba43e, 5ab1271 pushed
            # 4m23s later, inside the window). Pinning also makes
            # `kernel_sha256` vary with the dispatched commit BY DESIGN — the
            # receipt becomes self-enforcing. A failed resolve falls back to
            # the branch name and is caught at harvest by the CLONED_HEAD
            # refusal, repair (ii).
            p = subprocess.run(["git", "-C", str(Path(__file__).parent.parent),
                                "rev-parse", "HEAD"],
                               capture_output=True, text=True)
            if p.returncode == 0 and p.stdout.strip():
                ref = p.stdout.strip()
    f = Path(_jobdir()) / "job.py"
    f.write_text(repo_preamble(ref) + "\n" + body)
    return f


def cloned_head(stdout: str) -> str:
    """The HEAD a remote job certified it checked out — the last
    `CLONED_HEAD <sha>` marker in its stdout. Empty when the kernel predates
    the marker (pre-2026-10-17 dispatches print only the short `REPO` line),
    which is UNVERIFIABLE, not a mismatch — refusing it would strand every
    kernel pushed before the marker existed, the same rule
    `reattach_code_check` applies to pre-guard receipts."""
    found = ""
    for ln in (stdout or "").splitlines():
        if ln.startswith("CLONED_HEAD "):
            parts = ln.split(None, 1)
            tok = parts[1].strip() if len(parts) > 1 else ""
            if tok and all(c in "0123456789abcdef" for c in tok):
                found = tok
    return found


@dataclass
class JobResult:
    backend: str
    ok: bool
    stdout: str = ""
    stderr: str = ""
    duration_s: float = 0.0
    artifacts: dict = field(default_factory=dict)   # name -> local path
    gpu_name: str = ""
    message: str = ""
    # Identity of the remote unit of work: the Kaggle kernel `user/slug`, the
    # Colab session. Two JobResults with the same id are the SAME compute, so
    # the budget may bill it once — that is what makes a reattach free.
    job_id: str = ""
    # Where the backend's own console log landed locally, when it is a file
    # rather than a pipe. Kaggle returns one; it is EVIDENCE, not an artifact,
    # and conflating the two cost T1.02 a completed run (see `result_json`).
    log_path: str = ""
    # The window the provider actually meters, when it is narrower than this
    # box's wall clock. `duration_s` includes pushing the kernel, waiting in
    # Kaggle's queue and downloading artifacts; none of that is GPU time, and
    # billing it is how a 30 h ceiling closed a week at 37.4554 h. None means
    # "no narrower window is known" and the full duration is charged.
    billable_s: Optional[float] = None
    # HEAD at DISPATCH — the same value `submit` writes into the attempt
    # receipt (`gpu_submissions.jsonl`). A blocking `submit` can span pushes,
    # so a caller that stamps `_head_sha()` AFTER it returns names a commit
    # the kernel never ran (80th audit: all four of D1.0 attempt 2's kernels,
    # off by 3–11 commits). Mergers must stamp THIS. On a reattach the repo
    # head may have moved since the original dispatch; the kernel BODY is
    # separately proven byte-identical by `reattach_code_check`, which refuses
    # or records any divergence.
    head: str = ""

    @property
    def charge_seconds(self) -> float:
        return self.duration_s if self.billable_s is None else self.billable_s


def week_key(t: float | None = None) -> str:
    """Quota week of epoch `t`. Kaggle resets SATURDAY 00:00 UTC (ruling 9,
    2026-11-15): shift a day forward and take the Sunday-start %U week in
    gmtime, so Sun-Fri keep their old labels and only Saturday moves on. The
    old local-time %U key filed all 15.39 Kaggle-h of Sat 11-14 under W45
    while Kaggle billed them to W46 (migrated in the same commit). Before
    that, an ISO %G-W%V key (retired 2026-08-08) shared this namespace."""
    return time.strftime("%Y-W%U", time.gmtime(
        (time.time() if t is None else t) + 86400))


class Budget:
    """Weekly GPU-hour accounting, so a run cannot quietly exhaust the quota.

    Deliberately a plain JSON file: the value is not the mechanism, it is that a
    number exists somewhere a person can read before wondering why Kaggle stopped
    granting GPUs mid-week.
    """

    def __init__(self, path: Path = BUDGET_FILE):
        self.path = path
        self.data = self._load()

    def _load(self) -> dict:
        data = json.loads(self.path.read_text()) if self.path.exists() else {}
        # Lazily migrate older files rather than hand-editing the accounting
        # record: a budget written before 2026-08-09 has weeks and nothing else.
        data.setdefault("weeks", {})
        data.setdefault("charged_jobs", {})
        data.setdefault("overruns", [])
        return data

    @staticmethod
    def _week() -> str:
        return week_key()

    def productive_hours(self, backend: str) -> float:
        """Hours that bought a result."""
        return float(self.data["weeks"].get(self._week(), {}).get(backend, 0.0))

    def failed_hours(self, backend: str) -> float:
        """Hours the provider still billed for a run that returned nothing.

        Kept in a separate bucket because it is WASTE, and waste that cannot be
        seen cannot be reduced. It counts against the quota all the same — a
        crashed kernel occupied a real GPU.
        """
        key = backend + FAILED_SUFFIX
        return float(self.data["weeks"].get(self._week(), {}).get(key, 0.0))

    def used_hours(self, backend: str) -> float:
        return self.productive_hours(backend) + self.failed_hours(backend)

    def remaining(self, backend: str) -> float:
        cap = {"kaggle": KAGGLE_WEEKLY_HOURS,
               "kaggle-tpu": KAGGLE_TPU_WEEKLY_HOURS}.get(backend)
        if cap is None:
            return float("inf")
        if self.full(backend):
            return 0.0   # ruling 124: Kaggle said the week is spent
        return max(0.0, cap - self.used_hours(backend))

    def full(self, backend: str) -> bool:
        return f"{self._week()}:{backend}" in self.data.get("full_weeks", {})

    def close_week(self, backend: str, said: str) -> None:
        """Ruling 124: the account is shared, so Kaggle's own quota refusal is
        the meter. Mark this week FULL (`closed_by: kaggle`) so no later job
        is planned into it; nothing here reopens it (the week key does)."""
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with open(lock_path, "w") as lockf:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
            self.data = self._load()
            self.data.setdefault("full_weeks", {}).setdefault(
                f"{self._week()}:{backend}",
                {"closed_by": "kaggle", "said": said[:200],
                 "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            self._write()

    def _write(self) -> None:
        # tmp + os.replace so a SIGKILL mid-write cannot truncate the record.
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, self.path)

    def unattributable_hours(self, backend: str) -> float:
        """This week's productive hours that no `charged_jobs` row accounts for.

        A positive value means `remaining()` is a FLOOR, not a fact: the week
        counter carries hours no known job spent. W32 opened with 6.3849 such
        Kaggle hours — a pre-per-job-records balance, frozen since `92931a6`
        when `charged_jobs` was empty (overseer 16th audit, RANK 2) — labelled
        in the file's `opening_balances`. If this number ever EXCEEDS the
        labelled opening balance, hours are leaking NOW, not historically, and
        `remaining_range` says so on stderr.
        """
        wk = self._week()
        attributed = sum(j["hours"] for j in self.data["charged_jobs"].values()
                         if j["week"] == wk and j["backend"] == backend
                         and j["ok"])
        return max(0.0, round(self.productive_hours(backend) - attributed, 4))

    def labelled_opening_balance(self, backend: str) -> float:
        entry = self.data.get("opening_balances", {}).get(
            f"{self._week()}:{backend}", {})
        return float(entry.get("hours", 0.0))

    def remaining_range(self, backend: str) -> tuple:
        """(floor, ceiling) for hours remaining. The floor is `remaining()`,
        which treats unattributable hours as spent — the safe direction, kept
        deliberately. The ceiling is what it would read if none of them were
        real GPU time. Anyone RATIONING against the number should see the
        range, not the floor presented as a fact."""
        lo = self.remaining(backend)
        if backend != "kaggle" or self.full(backend):
            return lo, lo
        gap = self.unattributable_hours(backend)
        excess = round(gap - self.labelled_opening_balance(backend), 4)
        if excess > 0.05:
            print(f"!! GPU BUDGET LEAK: {excess:.4f}h of this week's {backend} "
                  f"hours are unattributable BEYOND the labelled opening "
                  f"balance — a job charged the week counter without a "
                  f"charged_jobs row, live, not legacy", file=sys.stderr,
                  flush=True)
        return lo, min(KAGGLE_WEEKLY_HOURS, lo + gap)

    def overruns(self) -> list:
        return list(self.data.get("overruns", []))

    def charge(self, backend: str, seconds: float, *,
               ok: bool = True, job_id: str = "",
               est_hours: float = 0.0) -> bool:
        """Bill `seconds` of `backend`. Returns True if this call actually billed.

        `est_hours` is the dispatcher's own declared estimate; 0.0 means
        undeclared (reattach harvests, hand charges) and no per-job overrun
        can be marked for the job.

        `job_id` makes billing idempotent per unit of remote compute. Without it,
        `JACK_REUSE_KERNEL` — which reattaches to a kernel that is already
        running and deliberately skips `afford()` because reattaching is free —
        billed the whole kernel a second time on every recovery.

        `ok=False` files the hours as waste. Before 2026-08-09 this call sat
        above `if res.ok`, so a kernel that crashed, timed out or lost its
        artifact download was indistinguishable in the record from work.
        """
        # Lock, RE-READ from disk, mutate, write atomically — the same pattern
        # `Ledger.record` adopted on 2026-08-10 for the same disease. Until
        # 2026-08-12 this method wrote the whole file from `self.data`, loaded
        # at construction: a `submit()` poll builds its Budget when the job is
        # dispatched and charges hours later, so its write carried a stale view
        # of every charge made in between. Measured that day: the T2.01 poll
        # (Budget loaded 07:24) erased a colab charge recorded at 08:17 —
        # 0.5498 h and its charged_jobs entry gone, repaired by hand in
        # `dd7186b`. The idempotency check must also run against the FRESH
        # state, or a job charged by another process bills twice here.
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with open(lock_path, "w") as lockf:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
            self.data = self._load()
            if job_id and job_id in self.data["charged_jobs"]:
                # Idempotency is on the AMOUNT, never on the outcome label.
                # Until 2026-10-26 this returned before reconsidering `ok`,
                # so a job first charged ok=False by a watcher timeout could
                # never be re-labelled by the reattach that proved it
                # succeeded: W42 read 96.0% waste where 47.7% was real
                # (`gpu-charge-ok-flag-is-frozen-by-the-dedupe-guard`). On a
                # False->True repeat, move the already-billed hours between
                # buckets in the record's OWN week — a re-label can land
                # after that week closed — flip the label, and still return
                # False so no caller believes fresh hours were billed. The
                # demotion direction (True->False) is deliberately not
                # taken: a recorded success is never re-filed as waste.
                rec = self.data["charged_jobs"][job_id]
                if ok and not rec.get("ok", True):
                    bk, hrs = rec["backend"], float(rec["hours"])
                    wk_rec = self.data["weeks"].setdefault(rec["week"], {})
                    failed_key = bk + FAILED_SUFFIX
                    wk_rec[failed_key] = round(wk_rec.get(failed_key, 0.0) - hrs, 4)
                    wk_rec[bk] = round(wk_rec.get(bk, 0.0) + hrs, 4)
                    rec["ok"] = True
                    self._write()
                    print(f"GPU CHARGE RE-LABELLED: {job_id} ok False->True — "
                          f"{hrs:.4f}h moved {failed_key} -> {bk} in "
                          f"{rec['week']}; no new hours billed",
                          file=sys.stderr, flush=True)
                return False
            key = backend if ok else backend + FAILED_SUFFIX
            wk = self.data["weeks"].setdefault(self._week(), {})
            wk[key] = round(wk.get(key, 0.0) + seconds / 3600.0, 4)
            if job_id:
                self.data["charged_jobs"][job_id] = {
                    "week": self._week(), "backend": backend,
                    "hours": round(seconds / 3600.0, 4), "ok": ok,
                }
                # Unbounded growth would eventually make the file the largest
                # thing in the repo. Insertion order is the age order.
                while len(self.data["charged_jobs"]) > MAX_TRACKED_JOBS:
                    self.data["charged_jobs"].pop(next(iter(self.data["charged_jobs"])))
            # `afford()` gates on the DECLARED estimate and this bills the
            # ACTUAL elapsed time, so nothing prevents an overrun — but an
            # overrun that leaves no mark is how week 31 closed at 37.4554 of a
            # 30.0 h ceiling with T0.12 green throughout, and denied T1.02 its
            # 0.7 h.
            # Per-job overrun (99th audit B4): every backend, observe-only.
            # The weekly-ceiling mark below stays kaggle-only — colab has no
            # ceiling and inventing one is D31, the owner's, not this code's.
            billed_h = seconds / 3600.0
            if est_hours > 0 and billed_h > est_hours * (1.0 + PER_JOB_OVERRUN_MARGIN):
                self.data["overruns"].append({
                    "kind": "per_job", "week": self._week(), "backend": backend,
                    "job_id": job_id, "est_hours": round(est_hours, 4),
                    "billed_hours": round(billed_h, 4),
                    "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                })
                print(f"!! PER-JOB OVERRUN: {backend} job {job_id or '<no id>'} "
                      f"billed {billed_h:.4f}h against a declared "
                      f"{est_hours:.4f}h ({billed_h / est_hours:.0%}) — "
                      f"marked, not refused (D31 owns the ceiling question)",
                      file=sys.stderr, flush=True)
            used = self.used_hours(backend)
            if backend == "kaggle" and used > KAGGLE_WEEKLY_HOURS:
                self.data["overruns"].append({
                    "week": self._week(), "backend": backend,
                    "used_hours": round(used, 4), "ceiling": KAGGLE_WEEKLY_HOURS,
                    "job_id": job_id, "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                })
                print(f"!! GPU BUDGET OVERRUN: {backend} {used:.4f}h of "
                      f"{KAGGLE_WEEKLY_HOURS}h this week ({self._week()}) — "
                      f"the ceiling is not being enforced, only observed",
                      file=sys.stderr, flush=True)
            self._write()   # the T0.05 pattern
        return True

    def refund(self, job_id: str, reason: str, keep_hours: float = 0.0) -> bool:
        """Lower a charge to `keep_hours` (default 0), keeping why.

        `charge` never lowers a bill; this exists for compute that provably
        did not exist (S2: a Kaggle push refused on stdout, polled as
        "queued" and billed its whole timeout; S15 (3): queue time billed as
        run time, `keep_hours` = the kernel log's own window). The record
        keeps the removed hours as `refunded_hours`. True if it refunded.
        """
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with open(lock_path, "w") as lockf:
            fcntl.flock(lockf.fileno(), fcntl.LOCK_EX)
            self.data = self._load()
            rec = self.data["charged_jobs"].get(job_id)
            if (rec is None or "refunded_hours" in rec
                    or not 0.0 <= keep_hours < float(rec["hours"])):
                return False
            cut = round(float(rec["hours"]) - keep_hours, 4)
            key = rec["backend"] + ("" if rec.get("ok", True) else FAILED_SUFFIX)
            wk = self.data["weeks"].setdefault(rec["week"], {})
            wk[key] = round(wk.get(key, 0.0) - cut, 4)
            rec.update(refunded_hours=cut, hours=round(keep_hours, 4),
                       refund_reason=reason)
            self._write()
        return True

    def afford(self, backend: str, est_hours: float) -> bool:
        return self.remaining(backend) >= est_hours


def _run(cmd: list[str], timeout: int) -> tuple[int, str, str]:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def run_on_colab(script: Path, gpu: str = "T4", timeout_s: int = 900,
                 fetch: Optional[list[str]] = None, _retry: bool = True) -> JobResult:
    """Provision a fresh Colab VM, run the script, retrieve files, release the VM.
    A failed run that left an orphan VM (colab_reap) releases it and retries ONCE;
    a plain job failure (nothing to reap) is not retried."""
    res = _run_on_colab_once(script, gpu, timeout_s, fetch)
    # A busy refusal ran nothing of ours: the holder may be another process
    # mid-assign (not yet recorded locally), so it is never reaped from here.
    if res.ok or not _retry or res.message.startswith("session busy"):
        return res
    gone = colab_reap_orphans()
    if not gone:
        return res
    again = run_on_colab(script, gpu, timeout_s, fetch, _retry=False)
    again.message = (f"retried after releasing orphan VM(s) {gone} left by a failed "
                     f"run ({res.message[:200]})" + (" | " + again.message if again.message else ""))
    return again


def _run_on_colab_once(script: Path, gpu: str, timeout_s: int,
                       fetch: Optional[list[str]]) -> JobResult:
    t0 = time.time()
    session = f"ladder-{int(t0)}"
    busy = colab_busy()
    if busy:
        return JobResult("colab", False, message=f"session busy — refused before "
                         f"running: one session per account, server holds {busy[:300]}")
    keep = bool(fetch)
    if keep:
        script = carry_wrap(script, [r if r.startswith("/") else f"{COLAB_CWD}/{r}"
                                     for r in fetch])
    cmd = [COLAB, "--auth", "adc", "run", "--gpu", gpu,
           "--timeout", str(timeout_s - 60), "-s", session]
    if keep:
        cmd.append("--keep")
    cmd.append(str(script))

    try:
        rc, out, err = _run(cmd, timeout_s)
    except subprocess.TimeoutExpired:
        return JobResult("colab", False, duration_s=time.time() - t0,
                         message=f"timed out after {timeout_s}s", job_id=session)
    # Colab keeps the VM alive across the artifact download (`--keep`, released
    # only by `stop` below), so wall clock here IS the held window: `billable_s`
    # stays None and `charge_seconds` falls back to `duration_s`.

    artifacts = {}
    fetch_errors: list[str] = []
    if keep:
        tmp = Path(_jobdir())
        for remote in fetch or []:
            # Absolute paths only. `colab download` resolves nothing relative:
            # "marker.json" returns "File or directory not found" while
            # "/content/marker.json" succeeds. The VM's CWD is /content, verified.
            remote_abs = remote if remote.startswith("/") else f"{COLAB_CWD}/{remote}"
            local = tmp / Path(remote).name
            key = Path(remote).name
            drc, dout, derr = _run([COLAB, "--auth", "adc", "download",
                                    "-s", session, remote_abs, str(local)], 300)
            if drc == 0 and local.exists():
                # Keyed by BASENAME on both backends. Colab used to key by full
                # remote path and Kaggle by filename, so res.artifacts[...] found
                # nothing after a failover -- the job contract held right up until
                # the moment it mattered.
                artifacts[key] = str(local)
            elif carried_file(out, key) is not None:
                local.write_bytes(carried_file(out, key))
                artifacts[key] = str(local)
                fetch_errors.append(f"{remote_abs}: download rc={drc}, "
                                    f"RECOVERED from stdout JACKFILE")
            else:
                # A silent download failure is indistinguishable from a job that
                # never wrote its artifact, and the two need opposite fixes. On
                # 2026-08-05 T1.08 returned "no artifact; stdout tail: " with an
                # EMPTY tail and no other information, which was unactionable.
                fetch_errors.append(
                    f"{remote_abs}: rc={drc} exists={local.exists()} "
                    f"{(derr or dout or '').strip()[:200]}"
                )
        # Always release the VM, even if the run failed — a kept session that is
        # never stopped holds a GPU and burns quota silently.
        _run([COLAB, "--auth", "adc", "stop", "-s", session], 120)

    gpu_name = ""
    for line in out.splitlines():
        if "Tesla" in line or "NVIDIA" in line:
            gpu_name = line.strip()[:80]
            break

    msg = "" if rc == 0 else f"exit {rc}: stderr {(err or '').strip()[-300:]!r}"
    if fetch_errors:
        msg = (msg + " | " if msg else "") + "fetch failed: " + "; ".join(fetch_errors)
    # A run that produced no stdout at all did not execute the job body: the
    # preamble prints REPO <sha> before anything else. Say so rather than
    # reporting an empty tail.
    if rc == 0 and not out.strip():
        msg = (msg + " | " if msg else "") + \
              "remote produced NO stdout — the preamble prints 'REPO <sha>', so " \
              "the script body almost certainly never ran (clone or import failed)"
    return JobResult("colab", rc == 0, out, err, time.time() - t0,
                     artifacts, gpu_name, msg, job_id=session)


def _kaggle_log_streams(path: Path) -> tuple[str, str]:
    """Split a Kaggle kernel log into (stdout, stderr).

    Kaggle has no stdout pipe — the console arrives afterwards as a JSON array
    of `{stream_name, time, data}` records. Until 2026-08-12 nothing parsed it,
    so `JobResult.stdout` was ALWAYS empty on Kaggle and every spec's
    "fall back to the printed RESULT line" branch was dead code on the one
    backend that runs the long jobs. Unparseable is not fatal: the raw text is
    still more useful than nothing, so it is returned as stdout.
    """
    try:
        recs = json.loads(path.read_text())
        if not isinstance(recs, list):
            raise ValueError("not a record array")
    except Exception:
        return path.read_text(errors="replace"), ""
    out, err = [], ""
    errs = []
    for r in recs:
        if not isinstance(r, dict):
            continue
        (errs if r.get("stream_name") == "stderr" else out).append(str(r.get("data", "")))
    return "".join(out), "".join(errs)


def _kaggle_log_window(path: Path) -> Optional[float]:
    """Kaggle's own report of how long a kernel ran, in seconds, or None.

    The console log is a JSON array of `{stream_name, time, data}` records whose
    `time` is seconds since the kernel started, so the last record's stamp is
    the kernel's run window as the PROVIDER measured it. This is the only number
    on this box that can close a reattached kernel's billing window honestly:
    the local clock only knows when the local process came back to look, which
    on a reattach can be hours after the kernel went terminal.
    """
    try:
        recs = json.loads(path.read_text())
        stamps = [float(r["time"]) for r in recs
                  if isinstance(r, dict) and "time" in r]
        return max(stamps) if stamps else None
    except Exception:
        return None


def _kaggle_collect(outdir: Path, slug: str) -> tuple[dict, str, str, str]:
    """Sort what `kernels output` downloaded into (artifacts, log, stdout, stderr).

    `kernels output` ships the console log ALONGSIDE the artifacts, named after
    the kernel. It is not an artifact. On 2026-08-11 T1.02 took it as one,
    `json.loads`'d the log's own array-of-records straight into `dict.update`,
    and died with "dictionary update sequence element #0 has length 3" — AFTER
    0.66 paid GPU-hours had already produced the right answer, which was sitting
    in that very log on the `RESULT` line. Separated here, once, rather than in
    each spec: the log becomes stdout, where every spec already knows to look.
    """
    artifacts, log_path, out, err = {}, "", "", ""
    for f in sorted(outdir.rglob("*")):
        if not f.is_file():
            continue
        if f.name == f"{slug}.log":
            log_path = str(f)
            out, err = _kaggle_log_streams(f)
            continue
        artifacts[f.name] = str(f)
    return artifacts, log_path, out, err


def result_json(res: "JobResult", name: str) -> dict:
    """The one sanctioned way to read a GPU job's JSON result.

    Artifact named `name` first, then the `RESULT {...}` line the job printed.
    Both are checked; a job that delivered NEITHER raises, and the message says
    which of the two was tried, because "no result" and "the wrong file" need
    opposite fixes.

    THE SCAR (2026-08-11). T1.02 hand-rolled this as
    `artifacts.get("/content/out.json") or next(iter(artifacts.values()))` —
    two defects in one line. Artifacts are keyed by BASENAME on both backends,
    so the first lookup could never hit; and the `next(iter(...))` fallback
    accepts *any* file the backend happened to return. It got the console log,
    and a completed 0.66 GPU-hour run became a ValueError. A blind pick is not
    a fallback: it is a guess about which file is the answer.
    """
    key = Path(name).name
    if key != name:
        raise ValueError(
            f"result_json takes a BASENAME; {name!r} is a remote path. "
            f"Both backends key artifacts by basename — pass {key!r}.")
    path = res.artifacts.get(key)
    if path:
        return json.loads(Path(path).read_text())
    for line in (res.stdout or "").splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError(
        f"job produced no result: no artifact named {key!r} "
        f"(got {sorted(res.artifacts)}) and no 'RESULT ' line in "
        f"{len(res.stdout or '')} chars of stdout")


def _kernel_body(body: str, cpu: bool = False) -> str:
    """kernel.py as pushed. A CPU kernel (S1) skips the Pascal torch fix: it
    pulls a 780 MB CUDA wheel that a CPU-only session cannot use."""
    return body if cpu else KAGGLE_TORCH_FIX + "\n" + body


def _kernel_sha256(script: Path, cpu: bool = False) -> Optional[str]:
    """sha256 of EXACTLY the bytes `run_on_kaggle` pushes as kernel.py.

    Computed from the same construction (`KAGGLE_TORCH_FIX + "\\n" + script`)
    at both ends — recorded into the attempt receipt at submit time, recomputed
    from the local script at reattach time — so equality means "the kernel that
    ran is byte-identical to what this tree would push", not something weaker.
    None when the script is unreadable (a push would fail anyway; the receipt
    must not invent a hash for a file that was never read).
    """
    try:
        body = script.read_text()
    except OSError:
        return None
    return hashlib.sha256(_kernel_body(body, cpu).encode()).hexdigest()


def reattach_code_check(slug: str, local_sha: Optional[str],
                        receipts: list[dict]) -> tuple[str, dict]:
    """Does the kernel named by a reattach run the code this tree would push?

    Overseer 20th-audit B1 (RANK 1). `JACK_REUSE_KERNEL` skips `kernels push`,
    so the remote code is the ORIGINAL submission's while `run_spec` stamps
    `impl_sha` from the local tree at recording time — a local edit between
    submit and reattach is silently laundered into the certificate, and
    `stale_claims()` can never fire on this direction (it was built for
    certificates about OLDER code, not NEWER). The instrument: the attempt
    receipt records `kernel_sha256` at push time; a reattach recomputes it and
    compares.

    Returns (verdict, info): verdict is "match", "mismatch", or "unverifiable"
    (no receipt found for the slug, or one that predates `kernel_sha256`).
    Unverifiable is deliberately NOT a mismatch — refusing it would strand
    every kernel submitted before the guard existed, and a warned recovery
    beats a lost artifact. The original attempt is found by joining a
    result-phase receipt's `job_id` back to its attempt, falling back to the
    slug's embedded epoch (`jack-ladder-<int(t0)>`, taken moments after the
    attempt receipt's `ts`).
    """
    attempts = [r for r in receipts if r.get("phase") == "attempt"
                and str(r.get("backend", "")).startswith("kaggle")]
    # Join 1: a result line that names this kernel points at its attempt_id.
    ids = {r.get("attempt_id") for r in receipts
           if r.get("phase") == "result"
           and str(r.get("job_id", "")).endswith("/" + slug)}
    matched = [a for a in attempts if a.get("attempt_id") in ids]
    # Join 2: the watcher died before writing a result line — the exact case
    # JACK_REUSE_KERNEL exists for. The slug embeds int(t0), t0 taken just after
    # the receipt's ts, so the cut epoch usually lies up to 1 s BEFORE it. Same
    # backend, nearest attempt: "any in the 600 s before" found no receipt for
    # 564 of 889 past kernels and another job's for 310 (2026-12-27).
    if not matched:
        kind, _, tail = slug.rpartition("-")
        backend = {"jack-cpu": "kaggle-cpu", "jack-tpu": "kaggle-tpu"}.get(kind, "kaggle")
        near = [a for a in attempts if tail.isdigit() and a["backend"] == backend
                and isinstance(a.get("ts"), (int, float))
                and -1 < int(tail) - a["ts"] <= 600]
        matched = [max(near, key=lambda a: a["ts"])] if near else []
    stamped = [a for a in matched if a.get("kernel_sha256")]
    if not stamped:
        return "unverifiable", {
            "slug": slug,
            "reason": ("no attempt receipt found for this kernel" if not matched
                       else "attempt receipt predates kernel_sha256")}
    orig = stamped[-1]
    info = {"slug": slug, "attempt_id": orig.get("attempt_id"),
            "recorded_sha": orig.get("kernel_sha256"), "local_sha": local_sha,
            "submitted_head": orig.get("head", "")}
    if local_sha and orig["kernel_sha256"] == local_sha:
        return "match", info
    return "mismatch", info


NOSESSION_S = 300.0


NAME_CLOCK = Path("/tmp/jack-kernel-second")


def _own_second(t0: float, clock: Optional[Path] = None) -> int:
    """`t0`'s whole second, or the next one no other push on this box has taken.

    Two pushes in one second got one kernel name, and the second became a new
    VERSION of the first (J73, 2027-01-01). The name keeps its shape, since the
    epoch in it is parsed in several places. A clock over a minute ahead is not ours.
    """
    with open(clock or NAME_CLOCK, "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.seek(0)
        last = f.read().strip()
        mine = int(t0)
        if last.isdigit() and mine <= int(last) <= mine + 60:
            mine = int(last) + 1
        f.truncate(0)
        f.write(str(mine))
    return mine


def _push_refused(rc: int, out: str) -> bool:
    return rc != 0 or "error" in out.lower()


QUEUE_MAX_S = 24 * 3600.0   # S23: a kernel queued longer than this is abandoned


def _kaggle_poll(kid: str, timeout_s: float, t_open: float) -> tuple[str, float, str]:
    """Poll `kernels status` to a terminal state -> (status, billable_s, note).

    A status call that fails (rc != 0, "404 Client Error" — Kaggle's answer
    for a kernel that does not exist, written to STDERR) for NOSESSION_S in a
    row ends the poll, so `submit` fails over in minutes instead of polling
    blind to the full timeout (S2: 3.01 h billed for two such kernels). If
    Kaggle never once answered for the kernel it never had a session: bill 0.
    Otherwise bill up to the last answer. The meter opens at the first
    RUNNING answer, not at push: a kernel QUEUED for a session spends no
    quota (S15 (3): `…268291` billed 10.02 h, Kaggle ran it 5.09 h).
    S23: time spent QUEUED does not count against `timeout_s` (seed 12 sat
    queued 6.2 h, the watcher quit at 37.8 ks and the kernel then ran whole,
    unharvested); past QUEUE_MAX_S of queue the poll gives up. A poll that
    gives up returns the LAST status seen, "queued" (billed 0) or "running" —
    `submit` abandons such a kernel and never fails over beside it.
    """
    deadline = time.time() + timeout_s
    seen_at, fail_since, note, queued = None, None, "", None
    last, queued_s, prev, backoff = "queued", 0.0, time.time(), 0
    while time.time() < deadline:
        time.sleep(20)
        rc, s_out, s_err = _run([KAGGLE, "kernels", "status", kid], 120)
        now = time.time()
        if "429 client error" in (s_out + s_err).lower():
            # A rate limit is Kaggle's API, not the kernel: back off, never end
            # the watch on it (12-03 14:25 a 429 burst ended five watchers and
            # a COMPLETE kernel went unharvested). Blind queue time stays queue.
            if last == "queued":
                deadline += now - prev
                queued_s += now - prev
                if queued_s >= QUEUE_MAX_S:
                    return "queued", 0.0, "429 while queued"
            backoff = min(2 * (backoff or 30), 900)
            time.sleep(backoff - 20)
            prev = time.time()
            continue
        backoff = 0
        if rc != 0 or "404 client error" in (s_out + s_err).lower():
            fail_since = fail_since or now
            note = " ".join((s_err or s_out).split())[:200]
            if now - fail_since >= NOSESSION_S:
                if seen_at is None:
                    return "nosession", 0.0, note
                return "status-failed", seen_at - t_open, note
            prev = now
            continue
        fail_since, seen_at = None, now
        low = s_out.lower()
        if "queued" in low:
            deadline += now - prev          # queue time is not run time
            queued_s += now - prev
            if queued_s >= QUEUE_MAX_S:
                return "queued", 0.0, f"queued {queued_s:.0f}s"   # ran nothing yet
        elif "running" in low:
            last = "running"
        prev = now
        if queued is None:                 # first answer: was it waiting?
            queued = "queued" in low
        elif queued and "running" in low:
            queued, t_open = False, seen_at - 20   # started inside the last gap
        if "complete" in low:
            return "complete", time.time() - t_open, ""
        if "error" in low or "cancel" in low:
            return "error", time.time() - t_open, ""
    # Still queued: nothing ran, nothing is billed; a reattach bills its log.
    return last, (time.time() - t_open) if last == "running" else 0.0, note


_REUSED_SLUGS: set[str] = set()


def _claim_reuse(reuse: str) -> Optional[str]:
    """S7 (3): JACK_REUSE_KERNEL is consumed by the FIRST kaggle submission in
    a process. The env var outlives that call, so a second body (the next seed
    of a multi-seed spec) used to reattach the same kernel and record the first
    seed's numbers as its own. Now any later ask for a reattached slug is
    refused. Returns the refusal message, or None (and marks the slug used).
    """
    if not reuse:
        return None
    slug = reuse.split("/", 1)[1] if "/" in reuse else reuse
    if slug in _REUSED_SLUGS:
        return (f"reattach refused: JACK_REUSE_KERNEL={reuse} was already "
                f"used by an earlier submission in this process; a second "
                f"body would record that kernel's output as its own. Unset "
                f"JACK_REUSE_KERNEL to push this job fresh.")
    _REUSED_SLUGS.add(slug)
    return None


def output_pattern(fetch: Optional[list[str]]) -> list[str]:
    """`--file-pattern` args selecting exactly the basenames in `fetch` (the
    CLI `re.search`es each output file name); [] = download everything."""
    if not fetch:
        return []
    names = "|".join(re.escape(Path(f).name) for f in fetch)
    return ["--file-pattern", f"(^|/)({names})$"]


def _kaggle_fetch_output(ref: str, work: Path, fetch: Optional[list[str]],
                         fetch_only: bool, timeout_s: int = 300) -> tuple[Path, str]:
    """Download a finished kernel's output; never let the download eat the result.

    THE SCAR (11-21, J14): A2b/A3 left 0.6-1.2 GB of sheeprl logs, the
    whole-output pull hit its 300 s timeout, and `TimeoutExpired` escaped
    AFTER the GPU job completed: no result receipt, ~3.8 T4-h never charged.
    On a timeout the named `fetch` files (+ console log) are pulled again into
    a FRESH dir (the first may hold truncated files). Returns (dir, note);
    note is "" when the first pull finished."""
    def pull(d: Path, pattern: list[str]) -> bool:
        d.mkdir(exist_ok=True)
        try:
            _run([KAGGLE, "kernels", "output", ref, "-p", str(d)] + pattern, timeout_s)
            return True
        except subprocess.TimeoutExpired:
            return False

    first = work / "out"
    if pull(first, output_pattern(fetch if fetch_only else None)):
        return first, ""
    if fetch and not fetch_only:
        retry = work / "out_named"
        if pull(retry, output_pattern(list(fetch) + [ref.split("/")[-1] + ".log"])):
            return retry, (f"whole-output download timed out after {timeout_s}s; "
                           f"re-fetched only {', '.join(fetch)}")
    return first, f"output download timed out after {timeout_s}s"


def run_on_kaggle(script: Path, timeout_s: int = 1800,
                  fetch: Optional[list[str]] = None,
                  journal: Optional[Path] = None, cpu: bool = False,
                  kernel_sources: Optional[list[str]] = None,
                  fetch_only: bool = False,
                  accelerator: str = KAGGLE_T4) -> JobResult:
    """Push a kernel, poll to completion, retrieve output.

    `accelerator=KAGGLE_TPU` (S12): backend "kaggle-tpu", `enable_tpu`, no
    Pascal torch fix, hours on their own weekly line. The default pushes the
    byte-identical T4 job every caller pushed before (t0_12 pins it).

    `kernel_sources=["user/slug", ...]` goes into kernel-metadata.json, so the
    kernel mounts those kernels' outputs read-only under /kaggle/input/ (a
    resume segment reads the previous segment's checkpoint there, J10).
    `fetch_only=True` downloads only the files named in `fetch` (by basename;
    the console log always comes too). Opt-in, because recovery paths such as
    pilot_b2's `cells_from_artifacts` read artifacts never listed in `fetch`.
    Without it a kernel with a ~6 GB checkpoint lands whole on /data — and the
    CLI holds each file in memory while writing it.

    `cpu=True` (S1, backend "kaggle-cpu"): `enable_gpu:false`, no accelerator,
    so the session draws on no GPU quota — billable_s is 0 and `submit` charges
    nothing. Measured 11-12: a CPU kernel is accepted with the GPU quota spent.

    Kaggle has no ephemeral-run primitive — a kernel is pushed, queued, and its
    output collected afterwards, so this polls rather than blocking on a process.

    `journal` is the receipt log the reattach guard reads and writes — passed
    through from `submit` so a test driving stub scenarios consults its OWN
    receipts. Without it, a fixture slug whose embedded epoch happened to land
    within the join window of a real attempt receipt would be checked against
    the real log — a refusal with no cause in the test's own inputs.
    """
    t0 = time.time()
    tpu = not cpu and accelerator.lower().startswith("tpu")
    backend = "kaggle-cpu" if cpu else "kaggle-tpu" if tpu else "kaggle"
    refusal = _claim_reuse(os.environ.get("JACK_REUSE_KERNEL", "").strip())
    if refusal:
        return JobResult(backend, False, billable_s=0.0, message=refusal)
    work = Path(_jobdir())

    # `kaggle config view` prints text, not JSON; read the username from it.
    cfg = subprocess.run([KAGGLE, "config", "view"], capture_output=True, text=True).stdout
    username = next((l.split(":", 1)[1].strip() for l in cfg.splitlines()
                     if l.strip().startswith("- username")), None)
    if not username:
        return JobResult(backend, False, message="could not determine Kaggle username")

    # REATTACH, not resubmit. If the local runner dies while a kernel runs
    # (session restart SIGPIPEd T2.01 v3's waiter at ~80 min in), the kernel
    # keeps computing and its artifact survives on Kaggle — the only thing lost
    # is the process that was waiting. JACK_REUSE_KERNEL=<slug or user/slug>
    # skips the push and polls/fetches that kernel instead, so recovering a
    # finished run costs zero GPU quota. One-shot (S7 (3)): `_claim_reuse`
    # lets only the first submission in a process reattach.
    reuse = os.environ.get("JACK_REUSE_KERNEL", "").strip()
    if reuse:
        slug = reuse.split("/", 1)[1] if "/" in reuse else reuse
        # The slug embeds the original submission epoch. Charge the budget from
        # THERE: Kaggle bills the kernel's full wall time whether or not anyone
        # local was watching, and a budget file that only counts the reattach
        # window would drift optimistic exactly when runs are long.
        try:
            t0 = float(slug.rsplit("-", 1)[-1])
        except ValueError:
            pass
    else:
        slug = f"jack-{'cpu' if cpu else 'tpu' if tpu else 'ladder'}-{_own_second(t0)}"
    # Pascal-compatible torch first (GPU only), then the job itself.
    (work / "kernel.py").write_text(_kernel_body(script.read_text(), cpu or tpu))

    (work / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{username}/{slug}",
        "title": slug,
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": not cpu and not tpu,
        **({"enable_tpu": True} if tpu else {}),
        "enable_internet": True,
        "kernel_sources": list(kernel_sources or []),
    }, indent=2))

    job_id = f"{username}/{slug}"

    if reuse:
        # A reattach must not launder a code edit into a certificate (overseer
        # 20th-audit B1): the kernel runs the ORIGINAL submission's code, so if
        # the local script has since diverged, refuse before anything is
        # fetched or recorded — the kernel and its artifact stay on Kaggle, and
        # reattaching from the submitting commit recovers them at zero quota.
        local_sha = _kernel_sha256(script, cpu or tpu)
        verdict, info = reattach_code_check(slug, local_sha, submissions(journal))
        if verdict == "mismatch":
            if not os.environ.get("JACK_REATTACH_ACCEPT_MISMATCH", "").strip():
                return JobResult(
                    backend, False, job_id=job_id, billable_s=0.0,
                    message=(f"reattach refused: kernel {job_id} was pushed with "
                             f"code sha {info['recorded_sha'][:16]}… (attempt "
                             f"{info['attempt_id']}, head {info['submitted_head']}) "
                             f"but the local script hashes to "
                             f"{(local_sha or 'unreadable')[:16]}…. The certificate "
                             f"would claim code that did not run. Either reattach "
                             f"from the submitting commit, or — if the divergence "
                             f"is provably outside the kernel body — set "
                             f"JACK_REATTACH_ACCEPT_MISMATCH=1, which records the "
                             f"divergence in the receipt log and the ledger row."))
            # Tolerated: proceed, but the divergence must outlive this process —
            # a receipt line now, and the ledger row's message when run_spec
            # drains it. Silence is the failure mode this guard exists for.
            _record_submission({"phase": "reattach_mismatch", "ts": time.time(),
                                "iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                "job_id": job_id, **info,
                                "spec": os.environ.get("JACK_SPEC_ID", "")},
                               journal)
            _REATTACH_MISMATCHES.append({"job_id": job_id, **info})
            print(f"!! reattach code mismatch TOLERATED for {job_id}: kernel ran "
                  f"{info['recorded_sha'][:16]}…, local script is "
                  f"{(local_sha or 'unreadable')[:16]}… — recorded to the receipt "
                  f"log and the ledger row", file=sys.stderr, flush=True)
        elif verdict == "unverifiable":
            print(f"!! reattach unverifiable for {job_id}: {info['reason']} — "
                  f"proceeding; kernels submitted before the kernel_sha256 guard "
                  f"cannot be checked", file=sys.stderr, flush=True)

    if not reuse:
        rc, out, err = _run([KAGGLE, "kernels", "push", "-p", str(work)]
                            + ([] if cpu else ["--accelerator", accelerator]), 300)
        said = " ".join((out + " " + err).split())[:400]
        print(f"kaggle push {job_id}: rc={rc} {said}", file=sys.stderr, flush=True)
        # S2 (2026-11-12): the CLI refuses a push on STDOUT with rc=0 —
        # "Kernel push error: Maximum weekly GPU quota of 30.00 hours reached."
        # (the account is shared with another project). Read as success, two
        # T1.14 kernels that never existed polled "queued" for 3.01 h and were
        # billed all of it. A push that never landed ran nothing: bill zero.
        if _push_refused(rc, out):
            return JobResult(backend, False, out, err, time.time() - t0,
                             message=f"push failed: {said[:300]}",
                             job_id=job_id, billable_s=0.0)

    # The metered window opens when the kernel exists on Kaggle and closes when
    # it reaches a terminal status. Pushing and downloading the output happen on
    # THIS box and are not GPU time; charging them is part of why `used_hours`
    # stopped being an account of hours consumed. On a reattach the local `t0`
    # was already rewound to the slug's submission epoch above, because the
    # kernel ran whether or not anyone here was watching.
    t_meter_open = t0 if reuse else time.time()

    status, billable_s, poll_note = _kaggle_poll(job_id, timeout_s, t_meter_open)

    # An errored kernel still leaves a console log, and on a reattach that log
    # is the only honest meter (below) — so fetch output for any terminal
    # status when reusing, not only for `complete`.
    artifacts, log_path, k_out, k_err = {}, "", "", ""
    if status == "complete" or reuse:
        outdir, fetch_note = _kaggle_fetch_output(f"{username}/{slug}", work, fetch,
                                                  fetch_only)
        artifacts, log_path, k_out, k_err = _kaggle_collect(outdir, slug)
        if fetch_note:
            poll_note = f"{poll_note}; {fetch_note}" if poll_note else fetch_note
            print(f"!! {job_id}: {fetch_note}", file=sys.stderr, flush=True)

    # Kaggle's own run window closes EVERY kernel's bill when its log is
    # readable (S15 (3)); the polled window stays the fallback. A FRESH push
    # cannot have run longer than push -> now, so there the log may only
    # shorten the bill (S19: T0.12 caught a 2 362 s log billed for a ~0 s run —
    # a log longer than the watch is another version's, not this kernel's).
    window = _kaggle_log_window(Path(log_path)) if log_path else None
    if window is not None:
        billable_s = window if reuse else min(window, time.time() - t_meter_open)
    elif reuse:
        # THE 15x SCAR (10th overseer audit, 2026-08-12). With the meter opened
        # at the slug's submission epoch and closed at `time.time()`, a reattach
        # billed every idle hour between the kernel going terminal and the local
        # process coming back: 35 330 s charged for a kernel whose own metered
        # window was 2 361.88 s. The idempotency key never covered this — it
        # only fires when the original poll already charged, and JACK_REUSE_
        # KERNEL exists precisely for the poll that died before charging. Close
        # the window from Kaggle's OWN report of what the kernel ran, never the
        # local clock.
        print(f"!! reattach meter: no readable kernel log for {job_id}; "
              f"billing the local window {billable_s:.0f}s, an UPPER BOUND "
              f"that includes idle time since submission",
              file=sys.stderr, flush=True)

    if cpu:
        billable_s = 0.0   # a CPU session spends no GPU-hours (S1)
    return JobResult(backend, status == "complete", k_out, k_err, time.time() - t0,
                     artifacts, "", "" if status == "complete" else
                     f"status={status}" + (f" ({poll_note})" if poll_note else ""),
                     job_id=job_id, log_path=log_path, billable_s=billable_s)


def _head_sha() -> str:
    """HEAD right now — which is only ever the head a kernel RAN if you call
    this at DISPATCH. Any call after a blocking `submit()` returns is the 80th
    audit's bug (D1.0 attempt 2 stamped four kernels with harvest-time HEAD,
    off by 3–11 commits): use `JobResult.head`, which `submit` fills with the
    same value it writes to the attempt receipt.
    """
    p = subprocess.run(["git", "-C", str(Path(__file__).parent.parent),
                        "rev-parse", "--short", "HEAD"],
                       capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else ""


def _record_submission(entry: dict, log: Optional[Path] = None) -> dict:
    """Append one line to the submission receipt log, durably.

    THE SCAR (2026-08-11, 7th overseer audit). Commit `6b001e7` handed off a
    claim that a T1.02 GPU poll was in flight. Nothing had been submitted. That
    false claim passed every gate the project owns: `gpu_budget.json` was
    unchanged, which reads as "nothing spent"; the ledger was unchanged, which
    reads as "not run yet"; and the only thing contradicting it was prose that
    no gate reads. An iteration that never called `submit()` and one whose
    submission died in flight left byte-identical evidence.

    So a dispatch now leaves a trace that is written BEFORE the remote call and
    survives the process dying mid-flight — a claim of "I submitted X" becomes
    checkable rather than believable. The log is append-only and never read by
    the ladder's decisions; it is evidence, not state.

    fsync'd because the whole point is surviving a kill: a line sitting in the
    page cache of a process that gets SIGKILLed is exactly the absent receipt
    this exists to prevent.
    """
    path = Path(log) if log is not None else SUBMISSION_LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    return entry


def submissions(log: Optional[Path] = None) -> list[dict]:
    """Every recorded dispatch, oldest first. Unparseable lines are skipped."""
    path = Path(log) if log is not None else SUBMISSION_LOG
    if not path.exists():
        return []
    out = []
    for ln in path.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


def last_submission(log: Optional[Path] = None) -> Optional[dict]:
    recs = submissions(log)
    return recs[-1] if recs else None


def no_failover() -> bool:
    """`JACK_NO_FAILOVER=1`: submit() tries `prefer` only (T0.11's clause)."""
    return os.environ.get("JACK_NO_FAILOVER", "").strip() == "1"


def _sender() -> str:
    """Who sent this job, for the receipt: the registered spec, else the program
    and its arguments (S48: 263 jobs were sent with no name). Not written into
    JACK_SPEC_ID, which also refuses read-only specs. An anonymous `-c`/stdin
    call stays "", so `gpu_unattributed_jobs` can still grow."""
    spec = os.environ.get("JACK_SPEC_ID", "").strip()
    prog = Path(sys.argv[0]).stem if sys.argv and sys.argv[0] else ""
    if spec or prog in ("", "-c", "-"):
        return spec
    return " ".join([f"run:{prog}", *sys.argv[1:]])[:160]


def submit(script: Path, prefer: str = "kaggle", est_hours: float = 0.1,
           gpu: str = "T4", timeout_s: int = 900,
           fetch: Optional[list[str]] = None,
           budget: Optional["Budget"] = None,
           journal: Optional[Path] = None,
           kernel_sources: Optional[list[str]] = None,
           fetch_only: bool = False, allow_colab: bool = False) -> JobResult:
    """Run a job on Kaggle; the job does not know where it landed.

    KAGGLE ONLY BY DEFAULT (ruling 222, S39): Colab's FAQ forbids free runtimes
    driven without the notebook UI, so a Kaggle refusal — capacity ("Maximum
    batch GPU session count") or budget — comes back as a refusal by name, and
    `prefer="colab"` lands on Kaggle. Colab is tried only under an explicit
    `allow_colab=True`, which no order grants today; then the old order holds
    (`prefer` first, the other second; Kaggle checked against its weekly budget).

    `budget` exists so a test can exercise this routing without writing to the
    real accounting file. A function that hard-codes the path to the record it
    mutates cannot be tested except by corrupting it.
    """
    ro = os.environ.get("JACK_GPU_READ_ONLY", "").strip()   # dispatch_guard.READ_ONLY_ENV
    if ro and ro == os.environ.get("JACK_SPEC_ID", "").strip():
        raise RuntimeError(f"gpu.submit refused: {ro} is registered read-only "
                           f"(dispatch_guard.READ_ONLY_GPU) and may not submit (S35 c)")
    budget = budget or Budget()
    order = ["colab", "kaggle"] if prefer == "colab" else ["kaggle", "colab"]
    if prefer == "kaggle-tpu":
        order = ["kaggle-tpu"]   # S12: never fails over onto the T4 quota
    if prefer == "kaggle-cpu":
        # S1: a CPU job never fails over onto a GPU backend — that would spend
        # the scarce quota on work that needs none.
        order = ["kaggle-cpu"]
    attempts = []
    # Reattaching to an already-finished kernel consumes no quota, so it must
    # not be blocked by the affordability gate — that exact gate turned a
    # zero-cost recovery of T2.01 v4 into a Colab failover and an ERROR.
    reuse = bool(os.environ.get("JACK_REUSE_KERNEL", "").strip())
    if reuse and prefer != "kaggle-cpu":
        # A reattach names ONE Kaggle kernel. Walking the normal order would run
        # `prefer="colab"` first — paying a full fresh job to recover a finished
        # free one, and returning a DIFFERENT run's numbers if it succeeded.
        # Colab burned 0.99 h on exactly this shape of waste on 2026-08-11.
        order = ["kaggle"]
    if not allow_colab:
        if prefer == "colab":
            attempts.append("colab: not tried — ruling 222 (allow_colab not granted)")
        order = [b for b in order if b != "colab"]
    if no_failover():
        # S31 (3), ruling 190: a seat frozen to one venue (a_pilot_s2.md's
        # "Kaggle T4") was nearly filled by Colab; the waiter says so and we
        # never try a second backend.
        order = order[:1]

    head = _head_sha()
    kept = None   # S35 (e): the last failed attempt that named a remote job or brought files
    for backend in order:
        if backend == "kaggle-tpu" and not budget.afford(backend, est_hours):
            attempts.append(f"kaggle-tpu: {budget.remaining(backend):.1f}h "
                            f"left, need {est_hours}h")
            continue
        if backend == "kaggle" and not reuse and not budget.afford("kaggle", est_hours):
            lo, hi = budget.remaining_range("kaggle")
            attempts.append(
                f"kaggle: {lo:.1f}h left (floor; up to {hi:.1f}h — "
                f"{budget.unattributable_hours('kaggle'):.1f}h of the week's "
                f"charge is unattributable, see opening_balances), "
                f"need {est_hours}h")
            continue
        if backend == "colab":
            # A Colab result dies with THIS process, so never start one that
            # outlives the iteration's deadline (T2.03 pilot, 2026-08-13).
            # Kaggle kernels persist; JACK_REUSE_KERNEL reattaches.
            _dl = os.environ.get("JACK_ITER_DEADLINE", "").strip()
            if _dl:
                try:
                    _left = float(_dl) - time.time()
                except ValueError:
                    _left = None
                if _left is not None and timeout_s > _left:
                    attempts.append(
                        f"colab: skipped — timeout_s {timeout_s}s exceeds the "
                        f"{_left:.0f}s left before JACK_ITER_DEADLINE; a Colab "
                        f"result cannot outlive its watcher")
                    continue
        # BEFORE the call, so a job killed in flight still leaves evidence it
        # existed. `attempt_id` is what links this to its outcome line.
        started = time.time()
        attempt_id = f"{int(started * 1000)}-{os.getpid()}-{backend}"
        _record_submission({"phase": "attempt", "attempt_id": attempt_id,
                            "ts": started, "iso": time.strftime("%Y-%m-%dT%H:%M:%S"),
                            "backend": backend, "prefer": prefer,
                            "est_hours": est_hours, "timeout_s": timeout_s,
                            "script": str(script), "head": head,
                            "spec": _sender(),
                            # "pilot" for gate-sizing runs outside run_spec, ""
                            # for registered runs — so pilot spend is summable
                            # separately (overseer 20th-audit B2).
                            "spec_phase": os.environ.get("JACK_SPEC_PHASE", ""),
                            # S7(1): uncommitted files the VM never loads —
                            # named, not fatal.
                            "foreign_dirt": _foreign_dirt(),
                            # sha of the exact kernel a kaggle push would send,
                            # recorded so a later reattach can prove the kernel
                            # it recovers ran THIS code (overseer 20th-audit B1).
                            "kernel_sha256": (_kernel_sha256(script, backend != "kaggle")
                                              if backend.startswith("kaggle") else None),
                            "pid": os.getpid()}, journal)
        res = (run_on_colab(script, gpu, timeout_s, fetch) if backend == "colab"
               else run_on_kaggle(script, timeout_s, fetch, journal,
                                  cpu=backend == "kaggle-cpu",
                                  kernel_sources=kernel_sources,
                                  fetch_only=fetch_only,
                                  accelerator=KAGGLE_TPU if backend == "kaggle-tpu"
                                  else KAGGLE_T4))
        stdout_path = ""
        try:  # the WHOLE stdout, before anything can fail; best-effort
            STDOUT_DIR.mkdir(parents=True, exist_ok=True)
            stem = f"{STDOUT_DIR}/{os.environ.get('JACK_SPEC_ID') or 'nospec'}-{attempt_id}"
            Path(stem + ".stdout").write_text(res.stdout or "")
            Path(stem + ".stderr").write_text(res.stderr or "")
            stdout_path = stem + ".stdout"
        except Exception:
            pass
        _record_submission({"phase": "result", "attempt_id": attempt_id,
                            "ts": time.time(), "backend": backend,
                            "job_id": res.job_id, "ok": bool(res.ok),
                            "duration_s": res.duration_s,
                            "charge_seconds": res.charge_seconds,
                            "spec": _sender(),
                            "spec_phase": os.environ.get("JACK_SPEC_PHASE", ""),
                            "message": (res.message or "")[:500],
                            "stderr_tail": (res.stderr or "")[-500:],
                            "stdout_path": stdout_path}, journal)
        if res.job_id:
            # Failed attempts append too: a crashed kernel still spent quota,
            # and the record should name every remote job the run paid for.
            _SUBMITTED_JOB_IDS.append(res.job_id)
        _SUBMITTED_CHARGE_S.append(res.charge_seconds)
        # Charge the metered window, labelled by outcome, once per remote job.
        # All three of those qualifiers were missing until 2026-08-09.
        if backend != "kaggle-cpu":   # S1: CPU kernels draw no GPU-hours
            if res.message.startswith("push failed") and "quota" in res.message.lower():
                budget.close_week(backend, res.message)   # ruling 124
            budget.charge(backend, res.charge_seconds, ok=res.ok, job_id=res.job_id,
                          est_hours=est_hours)
        if res.ok:
            # Repair (ii) of `gpu-receipt-head-is-push-time-not-kernel-time`:
            # the job certified the HEAD it actually checked out; a row whose
            # certified head differs from the attempt receipt's head would
            # attribute the artifact to code that did not run, so it is
            # REFUSED, not returned ok. Fresh dispatches only: a reattached
            # kernel certifies its ORIGINAL dispatch head while this attempt
            # receipt carries today's, and that lane's attribution burden is
            # already carried by `reattach_code_check` (kernel-body sha,
            # refuse-or-record). No marker (pre-marker kernel) = unverifiable,
            # not a mismatch.
            certified = cloned_head(res.stdout)
            if not reuse and certified and head and not certified.startswith(head):
                _record_submission({"phase": "cloned_head_mismatch",
                                    "ts": time.time(), "attempt_id": attempt_id,
                                    "backend": backend, "job_id": res.job_id,
                                    "cloned_head": certified, "head": head}, journal)
                res.ok = False
                res.message = (
                    f"refused at harvest: kernel certified CLONED_HEAD "
                    f"{certified[:12]} but the attempt receipt names head {head} "
                    f"— the artifact was computed from code this row would not "
                    f"name (gpu-receipt-head-is-push-time-not-kernel-time, "
                    f"repair (ii)). The quota is charged; the row is not written.")
                res.head = head
                return res
            res.message = (res.message + f" | attempts: {attempts}") if attempts else res.message
            # Carry the dispatch head out on the result, so a multi-kernel
            # merger never has to (wrongly) re-read HEAD at harvest time.
            res.head = head
            return res
        if res.message.startswith(("status=queued", "status=running")):
            # S23: Kaggle still holds this kernel and will run it. A second
            # backend beside it is two copies of one seed — the worse failure.
            said = f"ABANDONED {res.job_id} {res.message.split(' ')[0]}"
            print(said, file=sys.stderr, flush=True)
            _record_submission({"phase": "abandoned", "ts": time.time(),
                                "attempt_id": attempt_id, "backend": backend,
                                "job_id": res.job_id}, journal)
            return JobResult(backend, False, job_id=res.job_id, head=head,
                             message=f"{said} — no failover; harvest with "
                                     f"JACK_REUSE_KERNEL once it is COMPLETE")
        attempts.append(f"{backend}: {res.message}")
        if res.job_id or res.artifacts:
            kept = res

    return JobResult(kept.backend if kept else order[-1], False, head=head,
                     job_id=kept.job_id if kept else "", artifacts=dict(kept.artifacts) if kept else {},
                     log_path=kept.log_path if kept else "",
                     message="all backends failed: " + "; ".join(attempts))
