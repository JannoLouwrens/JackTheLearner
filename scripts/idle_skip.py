"""S16 / ruling 97 — a jack slot with nothing to do costs nothing.

    idle_skip.py check   exit 10 = SKIP (prints the three readings), 0 = RUN (prints why)
    idle_skip.py mark start|end   record a real slot's live detached jobs + now
    idle_skip.py test    the planted tests

A slot is skipped only when ALL three readings say idle: every Kaggle CPU
session (5, ruling 85) holds one of our kernels and Kaggle itself says each in-
flight kernel is RUNNING; no detached box job recorded at the last real slot has
since died; `docs/ORDERS.md` is clean and was not committed after that slot
ended. Any reading that cannot be taken RUNS the slot (lesson 11). At most
MAX_SKIPS in a row, then the slot runs regardless. GPU openness is not read:
the skip cap bounds what that can cost to 3 slots.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
STATE = Path(os.environ.get("JACK_IDLE_STATE", "/data/jack-logs/idle_skip.json"))
DECL = Path(os.environ.get("JACK_PROC_DECL", "/data/jack-logs/declared_pids"))
LOGS = Path("/data/jack-logs")
SUBS = REPO / "experiments/gpu_submissions.jsonl"
KAGGLE = "/data/venvs/kaggle/bin/kaggle"
SESSIONS = 5          # Kaggle CPU sessions in all (ruling 85)
MAX_SKIPS = 3
SLUG = {"kaggle-cpu": "cpu", "kaggle": "ladder", "kaggle-tpu": "tpu"}


class Unreadable(Exception):
    pass


def _alive(key: str) -> bool:
    """`pid:starttime` as lib_procwatch.sh's proc_key writes it."""
    pid, _, start = key.partition(":")
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except OSError:
        return False
    return fields[19] == start


def detached_keys() -> set[str]:
    """Live declared launch_detached/dispatch jobs (not regate's run_spec rows)."""
    try:
        lines = DECL.read_text().splitlines()
    except FileNotFoundError:
        return set()
    out = set()
    for ln in lines:
        key, _, rest = ln.partition("\t")
        label = rest.partition("\t")[2]
        if label.startswith(("launch_detached", "dispatch")) and _alive(key):
            out.add(key)
    return out


def our_slugs() -> list[str]:
    """Our newest kernels' slugs, from Kaggle itself."""
    try:
        p = subprocess.run([KAGGLE, "kernels", "list", "--mine", "--sort-by", "dateRun",
                            "--page-size", "40", "--csv"],
                           capture_output=True, text=True, timeout=90)
    except Exception as e:
        raise Unreadable(f"kaggle kernels list: {e}")
    refs = [l.split(",", 1)[0] for l in p.stdout.splitlines() if l.count("/") and "," in l]
    if p.returncode or not refs:
        raise Unreadable(f"kaggle kernels list: rc {p.returncode}")
    return [r.split("/", 1)[1] for r in refs]


def resolve(backend: str, ts: float, slugs: list[str]) -> str:
    """The receipt's `ts` is taken BEFORE gpu.py's `t0`, so the slug's epoch can
    be a second or more later (jack-cpu-1795565428 was really ...429): match the
    window gpu.reattach_code_check uses, never a guessed int(ts)."""
    pre = f"jack-{SLUG[backend]}-"
    hits = [s for s in slugs if s.startswith(pre) and s[len(pre):].isdigit()
            and 0 <= int(s[len(pre):]) - int(ts) <= 600]
    if not hits:
        raise Unreadable(f"no kaggle kernel for the {backend} attempt at {int(ts)}")
    return min(hits, key=lambda s: int(s[len(pre):]))


def kaggle_in_flight(slugs=our_slugs) -> list[tuple[str, str]]:
    """[(backend, slug)] for kaggle attempts with no result row, last 13 h."""
    try:
        rows = [json.loads(l) for l in SUBS.read_text().splitlines() if l.strip()]
    except (OSError, ValueError) as e:
        raise Unreadable(f"gpu_submissions unreadable: {e}")
    done = {r.get("attempt_id") for r in rows if r.get("phase") != "attempt"}
    now = time.time()
    flight = [r for r in rows
              if r.get("phase") == "attempt" and r.get("backend") in SLUG
              and r.get("attempt_id") not in done and now - r.get("ts", 0) < 13 * 3600]
    if not flight:
        return []
    have = slugs()
    return [(r["backend"], resolve(r["backend"], r["ts"], have)) for r in flight]


def kaggle_status(slug: str) -> str:
    try:
        p = subprocess.run([KAGGLE, "kernels", "status", slug],
                           capture_output=True, text=True, timeout=90)
    except Exception as e:
        raise Unreadable(f"kaggle status {slug}: {e}")
    if p.returncode or "KernelWorkerStatus." not in p.stdout:
        raise Unreadable(f"kaggle status {slug}: rc {p.returncode} "
                         + " ".join((p.stderr or p.stdout).split())[:120])
    return p.stdout.split("KernelWorkerStatus.", 1)[1].split('"')[0].strip()


def receipts(logs: Path = LOGS) -> list[dict]:
    """Receipt rows from EVERY worktree (J32's relaunch, 12-02) and from every
    `wt_receipts_*.jsonl` a waiter saved under the logs (S27: the A2-off twin's
    only receipt outlived its removed worktree there and cried wolf 38 slots)."""
    p = subprocess.run(["git", "-C", str(REPO), "worktree", "list", "--porcelain"],
                       capture_output=True, text=True)
    roots = [l[9:] for l in p.stdout.splitlines() if l.startswith("worktree ")]
    files = [Path(r, "experiments/gpu_submissions.jsonl") for r in roots or [str(REPO)]]
    rows = []
    for f in files + sorted(logs.rglob("wt_receipts_*.jsonl")):
        try:
            rows += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        except (OSError, ValueError):
            continue
    return rows


def unharvested(slugs=our_slugs, status=kaggle_status, rows=receipts,
                logged=None, days: float = 8) -> list[str]:
    """S23 (2): our kernels Kaggle reports COMPLETE with no ok result line in any
    receipt log and no commit message naming the slug (a by-hand harvest) —
    seed 12 lay so three days. Print-only; anything unreadable is skipped."""
    if logged is None:
        logged = lambda s: bool(subprocess.run(
            ["git", "-C", str(REPO), "log", "--all", "-1", "--format=%h",
             "--fixed-strings", f"--grep={s}"], capture_output=True, text=True).stdout.strip())
    ok = {str(r.get("job_id", "")).rsplit("/", 1)[-1] for r in rows()
          if r.get("phase") == "result" and r.get("ok")}
    out = []
    for s in slugs():
        e = s.rsplit("-", 1)[-1]
        if (not s.startswith("jack-") or not e.isdigit() or s in ok
                or time.time() - int(e) > days * 86400):
            continue
        try:
            if status(s) == "COMPLETE" and not logged(s):
                out.append(s)
        except Unreadable:
            continue
    return out


SEG = re.compile(r"_seg(\d+)\.json$")


def chain_lost(logs: Path = LOGS, hours: float = 24) -> list[str]:
    """S38: `CHAIN-LOST <segment file> <cell>` when a cell's latest segment record
    (fresh within `hours`) says error / rc != 0 / no decisions, or its decisions did
    not advance over the record before. A cut carried on logs `0 lives` and is alive
    (522 false alarms by 12-15); the 12-10 state-load death still alarms."""
    cells, out = {}, []                        # (segments dir, cell) -> [(seg, file, rec)]
    for f in logs.glob("**/chains/segments/*_seg*.json"):
        try:
            for c, rec in (json.loads(f.read_text()).get("cells") or {}).items():
                cells.setdefault((f.parent, c), []).append((int(SEG.search(f.name)[1]), f, rec))
        except (OSError, ValueError):
            continue
    for (_, c), recs in cells.items():
        (_, f, last), prev = max(recs, key=lambda r: r[0]), sorted(r[0] for r in recs)
        n = last.get("decisions")
        before = [r[2].get("decisions") for r in recs if len(prev) > 1 and r[0] == prev[-2]]
        if time.time() - f.stat().st_mtime < hours * 3600 and (
                "error" in last or last.get("rc") or n is None
                or (before and before[0] is not None and n <= before[0])):
            out.append(f"CHAIN-LOST {f} {c}")
    return sorted(out)


def orders_changed_after(ts: float) -> str | None:
    def git(*a):
        return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True)
    if git("diff", "--quiet", "HEAD", "--", "docs/ORDERS.md").returncode:
        return "ORDERS.md has uncommitted edits"
    p = git("log", "-1", "--format=%ct %h", "--", "docs/ORDERS.md")
    if p.returncode or not p.stdout.strip():
        raise Unreadable("git log of ORDERS.md unreadable")
    ct, h = p.stdout.split()
    return f"ORDERS.md changed after the last slot ({h})" if int(ct) > ts else None


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def save_state(s: dict) -> None:
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(s))
    tmp.replace(STATE)


def decide(state: dict, live: set[str], in_flight, status, orders) -> tuple[bool, str]:
    """(skip?, readings). `status(slug)` and `orders(ts)` may raise Unreadable."""
    if "ts" not in state or "keys" not in state:
        return False, "no record of the last real slot"
    skips = state.get("skips", 0)
    if skips >= MAX_SKIPS:
        return False, f"{skips} skips in a row — this slot runs regardless"
    try:
        flight = in_flight()
        cpu = [s for b, s in flight if b == "kaggle-cpu"]
        if len(cpu) < SESSIONS:
            return False, f"kaggle cpu {len(cpu)}/{SESSIONS} sessions in flight — one is free"
        for _, slug in flight:
            st = status(slug)
            if st != "RUNNING":
                return False, f"kaggle {slug} is {st}"
        gone = set(state["keys"]) - live
        if gone:
            return False, f"{len(gone)} detached job(s) finished since the last slot"
        why = orders(state["ts"])
        if why:
            return False, why
    except Unreadable as e:
        return False, f"unreadable: {e}"
    return True, (f"kaggle {len(flight)} in flight all RUNNING ({len(cpu)}/{SESSIONS} cpu); "
                  f"detached {len(live)} live, 0 finished; orders unchanged; "
                  f"skip {skips + 1}/{MAX_SKIPS}")


def check() -> int:
    state = load_state()
    try:
        left = unharvested()
    except Unreadable as e:
        left = []
        print(f"unharvested: unreadable ({e})")
    if left:
        print(f"UNHARVESTED {len(left)} kernel(s) COMPLETE on Kaggle, no result here: "
              + " ".join(left) + " — harvest with JACK_REUSE_KERNEL")
        skip, why = False, "an unharvested kernel is waiting"
    else:
        print("unharvested: 0")
        skip, why = decide(state, detached_keys(), kaggle_in_flight, kaggle_status,
                           orders_changed_after)
    for line in chain_lost():
        print(line)
    print(why)
    if skip:
        state["skips"] = state.get("skips", 0) + 1
        save_state(state)
        return 10
    return 0


def mark(phase: str) -> int:
    """A real slot's `start` records the live jobs fresh; its `end` adds the
    ones it launched, so a job that dies during or after the slot is seen."""
    keys = detached_keys()
    if phase == "end":
        keys |= set(load_state().get("keys", []))
    save_state({"ts": time.time(), "keys": sorted(keys), "skips": 0})
    return 0


def test() -> int:
    busy = lambda: [("kaggle-cpu", f"jack-cpu-{i}") for i in range(5)]
    running = lambda slug: "RUNNING"
    same = lambda ts: None
    st = {"ts": 1.0, "keys": ["1:2"], "skips": 0}
    def unread(slug):
        raise Unreadable("planted outage")
    cases = [
        ("all busy skips", st, busy, running, same, True),
        ("one finished kernel runs", st, busy,
         lambda s: "COMPLETE" if s.endswith("3") else "RUNNING", same, False),
        ("unreadable kaggle runs", st, busy, unread, same, False),
        ("4th skip runs", dict(st, skips=3), busy, running, same, False),
        ("free session runs", st, lambda: busy()[:4], running, same, False),
        ("finished box job runs", dict(st, keys=["1:2", "9:9"]), busy, running, same, False),
        ("director edit runs", st, busy, running, lambda ts: "ORDERS.md changed", False),
        ("no record runs", {}, busy, running, same, False),
        ("receipt a second before its slug resolves", st,
         lambda: [("kaggle-cpu", resolve("kaggle-cpu", 1795565428.997,
                                         ["jack-cpu-1795565429", "jack-cpu-1795565331"]))] * 5,
         lambda s: "RUNNING" if s == "jack-cpu-1795565429" else "?", same, True),
        ("receipt with no kernel runs", st,
         lambda: [("kaggle-cpu", resolve("kaggle-cpu", 1795560000.0, ["jack-cpu-1795565429"]))] * 5,
         running, same, False),
    ]
    bad = 0
    for name, s, fl, stt, od, want in cases:
        got, why = decide(s, {"1:2"}, fl, stt, od)
        ok = got == want
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: skip={got} — {why}")
    st_of = {"jack-cpu-9000000001": "COMPLETE", "jack-cpu-9000000002": "COMPLETE",
             "jack-ladder-9000000003": "COMPLETE", "jack-cpu-9000000004": "RUNNING"}
    got = unharvested(slugs=lambda: list(st_of) + ["recorder-eval"],
                      status=st_of.get, logged=lambda s: s.endswith("3"),
                      rows=lambda: [{"phase": "result", "ok": True,
                                     "job_id": "u/jack-cpu-9000000002"},
                                    {"phase": "result", "ok": False,
                                     "job_id": "u/jack-cpu-9000000001"}], days=1e9)
    ok = got == ["jack-cpu-9000000001"]
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} unharvested: only the complete, unreceipted, "
          f"uncommitted kernel is listed — {got}")
    import tempfile                       # S27: a waiter's saved receipt file
    with tempfile.TemporaryDirectory() as d:
        Path(d, "w").mkdir()
        Path(d, "w", "wt_receipts_x.jsonl").write_text(json.dumps(
            {"phase": "result", "ok": True, "job_id": "u/jack-ladder-9000000005"}) + "\n")
        two = {"jack-ladder-9000000005": "COMPLETE", "jack-ladder-9000000006": "COMPLETE"}
        got = unharvested(slugs=lambda: list(two), status=two.get, logged=lambda s: False,
                          rows=lambda: receipts(Path(d)), days=1e9)
        mut = unharvested(slugs=lambda: list(two), status=two.get, logged=lambda s: False,
                          rows=lambda: receipts(Path(d, "nowhere")), days=1e9)
    ok = got == ["jack-ladder-9000000006"] and len(mut) == 2
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} unharvested: a waiter-saved receipt silences its kernel, "
          f"the unreceipted one still alarms — {got}; without the file both alarm — {mut}")
    with tempfile.TemporaryDirectory() as d:   # S38: the 12-10 death vs a cut carried on
        g = Path(d, "j", "race", "chains", "segments"); g.mkdir(parents=True)
        w = lambda n, cells: g.joinpath(n).write_text(json.dumps({"cells": cells}))
        cut = {"cut": True, "resumable": True, "rc": 0, "lives": []}
        w("x_s1_seg0.json", {"A_s1": {**cut, "decisions": 243000},
                             "B_s1": {**cut, "decisions": 241000}})
        w("x_s1_seg1.json", {"A_s1": {**cut, "decisions": 440000},       # alive, 0 lives
                             "B_s1": {"lives": [], "error": "rc=1: s2_mem.py line 138"}})
        w("x_s2_seg0.json", {"C_s2": {**cut, "decisions": 9000}})        # one segment so far
        got = [l.rsplit(" ", 1)[1] for l in chain_lost(Path(d))]
        global SEG
        real, SEG = SEG, re.compile(r"(?!)")                              # mutant: no records read
        try:
            mut = chain_lost(Path(d))
        except TypeError:
            mut = "crash"
        SEG = real
        w("x_s1_seg1.json", {"A_s1": {**cut, "decisions": 243000}})       # stalled: no advance
        stall = [l.rsplit(" ", 1)[1] for l in chain_lost(Path(d))]
    ok = got == ["B_s1"] and mut != got and stall == ["A_s1"]
    bad += not ok
    print(f"{'ok  ' if ok else 'FAIL'} chain-lost: the 12-10 death alarms, a cut carried on with "
          f"decisions growing is silent — {got}; stalled decisions alarm — {stall}; mutant {mut}")
    print(f"{len(cases) + 3 - bad}/{len(cases) + 3} planted cases")
    return 1 if bad else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "mark":
        sys.exit(mark(sys.argv[2] if len(sys.argv) > 2 else "start"))
    sys.exit({"check": check, "test": test}[cmd]())
