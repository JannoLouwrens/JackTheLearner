"""Watch Jack: a private page on this laptop (127.0.0.1 only). Shows the newest saved brain playing live.
Training is a separate process and never waits for this page. Nothing here writes to a run folder."""
import glob, json, os, queue, re, shutil, subprocess, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
H = Path.home() / "jack"; APP = Path(__file__).resolve().parent; W = H / "watch"; SNAPS = W / "snaps"
PORT = int(os.environ.get("WATCH_PORT", 8765)); PY = os.environ.get("WATCH_PY", str(H / "v-a2off/bin/python")); REPO = W / "repo"; WPY = str(H / "envs/watch-world/bin/python")   # own code copy and own env for his world
MAXCK, KEEP, RUNS_KEPT = 60e6, 12, 2     # small brains only, 12 per run, 2 newest runs: about 200 MB at most
L = threading.RLock(); clients = set(); S = dict(speed=1.0, stage="new", run="", seen=0.0); runs = {}; P = dict(p=None, run="", step=None, scene=None)
def push(o):
    m = json.dumps(o, separators=(",", ":"))
    for q in list(clients):
        try: q.put_nowait(m)
        except queue.Full: pass
def visible(): return time.time() - S["seen"] < 6
def scan():
    out = {}; found = []
    for c in glob.glob(str(H / "runs/**/config.yaml"), recursive=True):
        c = Path(c); top = next((q for q in c.parents if q.name.startswith("logs")), None)
        if not top or "twin" in top.name: continue
        cks = {int(re.search(r"ckpt_(\d+)", f).group(1)): f for f in glob.glob(str(c.parent / "**/ckpt_*.ckpt"), recursive=True)}
        found.append((max((os.stat(f).st_mtime for f in cks.values()), default=0), c, top, cks))
    for i, (_, c, top, cks) in enumerate(sorted(found, key=lambda x: -x[0])):
        name = top.name.removeprefix("logs_"); rid = f"{top.parent.parent.name}-{top.parent.name}-{name}"; dst = SNAPS / rid
        if cks and (dst.exists() or i < RUNS_KEPT and time.time() - max(os.stat(f).st_mtime for f in cks.values()) < 86400):
            dst.mkdir(parents=True, exist_ok=True)
            if not (dst / "config.yaml").exists(): shutil.copy(c, dst / "config.yaml")
            for st, f in cks.items():
                e = sorted(glob.glob(str(top / "eyes" / f"eye_{st}_*.json")), key=lambda x: int(x[:-5].rsplit("_", 1)[1]))   # lowest env seed = env 0
                if e and not (dst / f"eye_{st}.json").exists(): shutil.copy(e[0], dst / f"eye_{st}.json")
                t = dst / f"ckpt_{st}.ckpt"
                try:
                    z = os.stat(f)
                    if t.exists() or z.st_size > MAXCK or time.time() - z.st_mtime < 4: continue
                    shutil.copy(f, str(t) + ".part"); os.replace(str(t) + ".part", t)
                except OSError: pass
        if not dst.exists(): continue
        have = sorted(int(re.search(r"(\d+)\.ckpt$", x.name).group(1)) for x in dst.glob("ckpt_*.ckpt"))
        while len(have) > KEEP:                                   # drop the closest-spaced middle brain
            i = min(range(1, len(have) - 1), key=lambda j: have[j + 1] - have[j - 1]); st = have.pop(i); (dst / f"ckpt_{st}.ckpt").unlink(); (dst / f"eye_{st}.json").unlink(missing_ok=True)
        log = top.parent / f"{name}.log"; curve, upd = [], 0
        if log.exists():
            upd = log.stat().st_mtime; d = {}
            for a, r in re.findall(r"policy_step=(\d+), reward_env_\d+=(-?[0-9.]+)", log.read_text(errors="replace")): d.setdefault(int(a), []).append(float(r))
            curve = [[k, round(sum(v) / len(v), 1)] for k, v in sorted(d.items())]
        cfg = c.read_text(); g = lambda k: (re.search(rf"^\s*{k}: (\S+)", cfg, re.M) or [0, ""])[1]
        band = None; twin = None
        for f in top.parent.glob("RESULT_*.json"):
            try: band = json.loads(f.read_text()).get("band")
            except Exception: pass
        for f in top.parent.glob("*twin*.json"):
            try:
                j = json.loads(f.read_text()); e = j.get("episodes") or j["runs"][0]["episodes"]; twin = round(sum(x[1] for x in e) / len(e), 1)
            except Exception: pass
        about = {}
        for f in (top.parent / "ABOUT.json", SNAPS / rid / "ABOUT.json"):
            try: about = {k: str(v)[:600] for k, v in json.loads(f.read_text()).items()}; break
            except Exception: pass
        out[rid] = dict(about=about, id=rid, env=g("id"), total=int(float(g("total_steps") or 0)), steps=[0] + have, curve=curve, band=band, twin=twin, upd=upd)
    for x in sorted((x for x in out.values() if not x["id"].startswith("TEST-")), key=lambda x: -x["upd"])[RUNS_KEPT:]:
        shutil.rmtree(SNAPS / x["id"], ignore_errors=True); out.pop(x["id"])
    with L: runs.clear(); runs.update(out)
def sh(*a): return subprocess.run(a, capture_output=True, text=True, timeout=8).stdout.strip()
def status():
    u = [x.split()[0] for x in sh("systemctl", "--user", "list-units", "--plain", "--no-legend", "--state=active", "jack-gpu-*").splitlines()]
    fr = bool(u) and sh("systemctl", "--user", "show", "-p", "FreezerState", "--value", u[0]) == "frozen"
    g = sh("/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu", "--format=csv,noheader,nounits").split(",")
    lock = subprocess.run(["flock", "-n", str(Path.home() / "gpu.lock"), "true"]).returncode != 0
    return dict(jobs=[x.removeprefix("jack-gpu-").removesuffix(".service") for x in u], training=bool(u), frozen=fr, tradelab=lock, gpu=int(g[0]) if len(g) == 2 else None, temp=int(g[1]) if len(g) == 2 else None)
def cur():
    r = runs.get(S["run"]) or (max(runs.values(), key=lambda x: x["upd"]) if runs else None)
    if not r: return None, None
    return r, (r["steps"][-1] if S["stage"] == "new" else min(r["steps"], key=lambda x: abs(x - S["stage"])))
def send(**k):
    p = P["p"]
    if p and p.poll() is None:
        try: p.stdin.write(json.dumps(k) + "\n"); p.stdin.flush()
        except OSError: pass
def pump(p):
    for l in p.stdout:
        o = json.loads(l)
        if o["k"] == "scene": P["scene"] = o
        if P["p"] is p: push(o)
def drive():
    r, st = cur(); on = visible(); p = P["p"]
    if p and (p.poll() is not None or (r and P["run"] != r["id"]) or time.time() - S["seen"] > 12):   # hidden: give all memory back
        p.kill(); P.update(p=None, step=None, scene=None); p = None
    if not on: send(run=False); return
    if not r: return
    if not p:
        env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1", MUJOCO_GL="disabled", JACK_NATIVE_DIR=str(W / "native"), PATH=f"{W}/shim:{os.environ['PATH']}")
        p = subprocess.Popen(["nice", "-n", "19", WPY if "JackWorld" in r["env"] else PY, str(APP / "player.py"), str(SNAPS / r["id"] / "config.yaml")], cwd=W, env=env, text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(W / "player.log", "w"))
        P.update(p=p, run=r["id"], step=None); threading.Thread(target=pump, args=(p,), daemon=True).start(); send(speed=S["speed"])
    if P["step"] != st:
        P["step"] = st; send(load=str(SNAPS / r["id"] / f"ckpt_{st}.ckpt") if st else None, step=st)
    send(run=True)
def loop():
    i = 0
    while True:
        try:
            with L:
                if i % 10 == 0: scan()
                drive()
                r, st = cur()
            if clients and i % 2 == 0: push(dict(k="info", runs=[dict(id=x["id"], env=x["env"]) for x in sorted(runs.values(), key=lambda x: -x["upd"])], run=r, stage=st, follow=S["stage"] == "new", speed=S["speed"], st=status()))
        except Exception as e: print("loop:", type(e).__name__, e, flush=True)
        i += 1; time.sleep(1)
class R(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def ok(self): return self.headers.get("Host", "") in (f"localhost:{PORT}", f"127.0.0.1:{PORT}") and self.headers.get("Origin", "") in ("", f"http://localhost:{PORT}", f"http://127.0.0.1:{PORT}")
    def out(self, code, b=b"", t="text/plain"):
        self.send_response(code); self.send_header("Content-Type", t); self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if not self.ok(): return self.out(403)
        n = self.path.split("?")[0]
        if n == "/live":
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.close_connection = True
            q = queue.Queue(120); clients.add(q)
            if P["scene"]: q.put(json.dumps(P["scene"]))
            try:
                while True:
                    try: self.wfile.write(f"data: {q.get(timeout=10)}\n\n".encode())
                    except queue.Empty: self.wfile.write(b": .\n\n")
                    self.wfile.flush()
            except OSError: pass
            finally: clients.discard(q)
            return
        f = {"/": "index.html", "/three.module.min.js": "three.module.min.js", "/OrbitControls.js": "OrbitControls.js"}.get(n)
        if not f: return self.out(404)
        self.out(200, (APP / "www" / f).read_bytes(), "text/html; charset=utf-8" if f.endswith("html") else "text/javascript")
    def do_POST(self):
        if not self.ok() or self.path != "/ctl": return self.out(403)
        try: c = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 2000)))
        except ValueError: return self.out(400)
        with L:
            if "visible" in c: S["seen"] = time.time() if c["visible"] else 0
            if c.get("speed") in (.25, .5, 1, 2, 4, 8, 0): S["speed"] = c["speed"]; send(speed=c["speed"])
            if c.get("stage") == "new" or isinstance(c.get("stage"), int): S["stage"] = c["stage"]
            if c.get("run") in runs: S["run"] = c["run"]; S["stage"] = "new"
            if c.get("restart"): send(restart=True)
        self.out(200, b"ok")
if __name__ == "__main__":
    SNAPS.mkdir(parents=True, exist_ok=True); threading.Thread(target=loop, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", PORT), R).serve_forever()
