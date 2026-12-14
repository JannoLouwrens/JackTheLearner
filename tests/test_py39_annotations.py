"""S35 (b): the box's project venv is Python 3.9, where `float | None` in a
signature raises TypeError at import unless the module has
`from __future__ import annotations`. j24_chain, j24_launch, b7mem_launch,
j26_probe and hindsight_nb all failed that way. This scans experiments/ by
AST (no imports, so it runs on any venv in < 1 s) and fails on any module
that uses a `|` annotation without the future import. Planted: a source
string with the fault must be caught, its fixed twin must pass.

    /data/venvs/jackthelearner/bin/python tests/test_py39_annotations.py
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def pep604_without_future(src: str) -> bool:
    t = ast.parse(src)
    if any(isinstance(n, ast.ImportFrom) and n.module == "__future__"
           and any(a.name == "annotations" for a in n.names) for n in t.body):
        return False
    anns = []
    for n in ast.walk(t):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = n.args
            anns += [x.annotation for x in a.args + a.kwonlyargs + a.posonlyargs
                     + [a.vararg, a.kwarg] if x is not None] + [n.returns]
        elif isinstance(n, ast.AnnAssign) and not isinstance(n.target, ast.Attribute):
            anns.append(n.annotation)
    return any(isinstance(s, ast.BinOp) and isinstance(s.op, ast.BitOr)
               for a in anns if a is not None for s in ast.walk(a))


def main() -> int:
    bad = "def f(x: float | None = None) -> int | None:\n    return 1\n"
    assert pep604_without_future(bad), "planted fault not caught"
    assert not pep604_without_future("from __future__ import annotations\n" + bad)
    assert not pep604_without_future("x = 1 | 2\n")  # a plain `|` is not an annotation
    hits = [p.name for p in sorted((ROOT / "experiments").glob("*.py"))
            if pep604_without_future(p.read_text())]
    if hits:
        print("FAIL: `X | Y` annotation without the future import (breaks 3.9):", hits)
        return 1
    print("ALL PASS (planted fault caught; experiments/ clean)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
