"""same_life on planted lives.   PYTHONPATH=. /data/venvs/jack-std/bin/python tests/test_same_life.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments import same_life as S     # noqa: E402

L = lambda *n: [{"decisions": k, "floor_meals": 1, "reward": 1.5} for k in n]
A = L(20_000, 25_000, 30_000, 9_000)
assert S.parted(A, A) is None and S.same(A, A)
assert S.same(A, L(20_000, 25_000, 6_000)), "parting at 51,000 is the redraw's doing"
assert not S.same(A, L(20_000, 25_000, 4_000)), "a life that ends otherwise at 49,000 is the machine's"
late = [dict(x) for x in A]; late[1]["reward"] = 1.5000001
assert not S.same(A, late), "same lengths, another reward: not the same life"

c = {("K-bins16", 1): ("k1", A, 20), ("K1-bins16", 1): ("k2", A, 20), ("K-bins16-blind", 1): ("k1", A, 20),
     ("K1-bins16-blind", 1): ("k2", late, 20), ("R3-BK1", 5): ("k3", A, 20), ("R3-P2", 5): ("k3", A, 20), ("R3-BK1", 6): ("k3", A, 20)}
r = S.pairs(c)
assert len(r) == 3, r
assert S.summary(r) == {"one_kernel": (1, 1), "kernel_pairs": (0, 1)}, "one parted cell parts the pair of kernels"

import tempfile                             # noqa: E402
from experiments.j24_launch import host_chip   # noqa: E402
with tempfile.TemporaryDirectory() as d:
    f = Path(d) / "c"
    f.write_text("processor : 0\nmodel name : Chip X: 2.0GHz\nflags : sse avx2 avx512f\n\nprocessor : 1\nmodel name : other\n")
    assert host_chip(f) == {"model": "Chip X: 2.0GHz", "avx512": True}
    f.write_text("model name : Y\nflags : sse avx512fake\n")
    assert host_chip(f) == {"model": "Y", "avx512": False}
    assert host_chip(Path(d) / "none") == {"model": "unknown", "avx512": None}
print("ok")
