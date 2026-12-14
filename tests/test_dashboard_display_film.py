"""S35 (d): the walking film shows in the dashboard's film list, titled as a
display of a published walker (not Jack), survives the archive's thinning, and
is not re-linked on every build. Control: with the source absent, no slot.

    /data/venvs/jackthelearner/bin/python tests/test_dashboard_display_film.py
"""
import importlib
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def films(tmp, plant):
    (tmp / "v" / "walk").mkdir(parents=True, exist_ok=True)
    if plant:
        (tmp / "v" / "walk" / "walk_s20.mp4").write_bytes(b"\0" * 2000)
        (tmp / "v" / "walk" / "walk_s20.json").write_text('{"summary": "seed 20 walker"}')
    os.environ.update(JACK_DASH_OUT=str(tmp / "o"), JACK_VIDEO_DIR=str(tmp / "v"))
    d = importlib.reload(importlib.import_module("dashboard_status"))
    return d.archive_films(), d.archive_films()


def main():
    with tempfile.TemporaryDirectory() as t:
        a, b = films(Path(t), True)
        w = [f for f in a if "walk" in f["video"]]
        ok = (len(w) == 1 and "display only" in w[0]["title"] and "not Jack" in w[0]["title"]
              and w[0]["summary"] == "seed 20 walker" and a == b)
    with tempfile.TemporaryDirectory() as t:
        c, _ = films(Path(t), False)
        ok &= not any("walk" in f["video"] for f in c)
    print("ALL PASS" if ok else f"FAIL {a} {c}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
