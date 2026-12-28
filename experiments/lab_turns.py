"""LAB 12-29: how should the wheel change hands? RESEARCH's question on prereg/two_ways.md, played instead of reckoned. No learning anywhere.

hand_over.py's 24 dry lives (15 births) of saved brains B. From the moment B went dry, every TURN decisions a coin (chance .25) says who pushes in the next
TURN: the net that taught itself the way (lab_own_way.py, O_2042x.pt as filed, learning no more) or B, going on as he was.
On file already: B alone feeds 3 of 24; the net given the wheel for good, 15; its shuffled twin, 4.

    python -m experiments.lab_turns play ARM OUT.jsonl
    python -m experiments.lab_turns read OUT.jsonl
Arms: T32 (the draft's turns), T128, X128 (the shuffled twin's nets, turns of 128). COINS coins each.
Fixed before any of these lives was flown (12-29). Read once, no extension. A birth's score in an arm is the share of its dry lives and coins that ate.
  LONGER   "turns of 128 rescue more than turns of 32"   iff T128 beats T32 by birth, one-sided sign p < .05
  SHORT IS ENOUGH   iff T32 feeds, a coin, at least 8 of 24;     else CANNOT TELL
  RESCUES  for each T: a coin feeds on average at least 8 of 24 AND more than B alone by birth at p < .05
  If neither T rescues, a quarter of the turns by a coin is not a cure for starving, and the page should hand over by HUNGER (15 of 24 on file), not by a coin.
Said before (PRIORS 41): T32 1.9-7.5 of 24, T128 5.9-6.5. Four brains of one arm in today's room; B does not learn from what the net did.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from experiments import lab_own_way as W

SHARE, COINS, NETS = .25, 4, "/data/jack-logs/lab/own_way"
ARMS = {"T32": ("O", 32), "T128": ("O", 128), "X128": ("X", 128)}


class Shared:
    """Two pushers, one wheel. The one who does not drive still feels where he is."""

    def __init__(self, b, way, turn, coin):
        self.b, self.way, self.turn, self.coin, self.n, self.mine, self.drove = b, way, turn, coin, 0, False, 0

    def act(self, o):
        if self.n % self.turn == 0:
            self.mine = bool(self.coin.random() < SHARE)
            self.way._fresh()
        self.n += 1
        u = self.b.act(o)                                                       # his noise runs on whoever drives
        if self.mine:
            self.drove += 1
            return self.way.act(o)
        self.way.past.add(o, u[6:8])
        return u


def play(arm, out):
    from experiments import hungry_strong as h
    from experiments import j24_bins_forager as j
    from experiments.hand_over import BRAINS, FILED
    which, turn = ARMS[arm]
    lives, hand = W.dry_lives(BRAINS), j.BinsForager
    births = sorted({k[:2] for k in lives})
    try:
        for (b, s, of), old in sorted(lives.items()):
            z, i = dict(np.load(f"{FILED}/brains/{b}.npz", allow_pickle=False)), births.index((b, s)) % 8
            for coin in range(COINS):
                held = {}

                def wheel(seed, shuffle_bins=False):
                    held["w"] = Shared(h.Actor(z, np.random.default_rng([s, int(of == "W2"), 2])), W.grown_from(which, f"{NETS}/{which}_{20421 + i}.pt", s), turn,
                                       np.random.default_rng([s, int(of == "W2"), coin, 0xC014]))
                    return held["w"]
                j.BinsForager = wheel
                r = h.life(z, s, of, then="HB")
                if r["dry"] != old["dry"]:
                    raise ValueError("not the life on file")
                with open(out, "a") as f:
                    f.write(json.dumps(dict(r, arm=arm, brain=b, coin=coin, drove=held["w"].drove)) + "\n")
    finally:
        j.BinsForager = hand


def read(rows, old):
    from experiments.lab_turned import by_birth
    keys = [(r["brain"], r["seed"], r["of"], r["arm"], r["coin"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != {k + (a, c) for k in old for a in ARMS for c in range(COINS)}:
        raise ValueError("lives missing, doubled or not asked for")
    A = rows + list(old.values())
    fed = {a: [sum(r["end"] == "ate" for r in rows if r["arm"] == a and r["coin"] == c) for c in range(COINS)] for a in ARMS}
    v = {f"{x}_{y}": by_birth(A, x, y) for x, y in (("T128", "T32"), ("T32", "WB"), ("T128", "WB"), ("X128", "WB"), ("T128", "X128"))}
    mean = {a: float(np.mean(fed[a])) for a in ARMS}
    return dict(turns="LONGER" if v["T128_T32"]["p"] < .05 else "SHORT IS ENOUGH" if mean["T32"] >= len(old) / 3 else "CANNOT TELL",
                rescues={a: bool(mean[a] >= len(old) / 3 and v[f"{a}_WB"]["p"] < .05) for a in ("T32", "T128")}, fed_of=len(old), fed=fed, mean=mean, by_birth=v,
                drove={a: round(float(np.mean([r["drove"] / max(1, r["n"] - r["dry"]) for r in rows if r["arm"] == a])), 3) for a in ARMS})


if __name__ == "__main__":
    from experiments.hand_over import BRAINS
    if sys.argv[1] == "play":
        play(sys.argv[2], sys.argv[3])
    else:
        print(json.dumps(read([json.loads(x) for p in sys.argv[2:] for x in open(p)], W.dry_lives(BRAINS)), indent=1))
