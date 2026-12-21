"""Planted test for E4's SET step (J61 step 1).

Toy: 2 real + 98 noise inputs, y = 3*x0 - 2*x1, a 32-unit ReLU net whose input
layer is 80 % sparse and re-shaped by the REAL `set_step` every 100 updates.
Pruning the smallest |w| must keep the real columns' weights (they grow) and
let random regrowth add more, so the real columns' density rises well above
the 0.2 it starts at. The MUTANT (prune the largest) must fail the same bar.
Bar history: 0.5 was guessed before any run and was wrong about the dynamics --
the correct SET plateaus at 0.31-0.47 (seeds 0-2, same at 60 and 150 changes)
because real-column weights into unused hidden units stay small and are pruned.
Bar now 1.5 x the start density (0.3) for the correct step, and below half the
start (0.1) for the mutant, which measured 0.00-0.06.
"""
import numpy as np

from experiments.e4_anf_sac import init_mask, real_column_density, set_step

N_REAL, N_FAKE, H = 2, 98, 32


def _run(prune_largest: bool, seed: int = 0, changes: int = 60) -> float:
    rng = np.random.default_rng(seed)
    n_in = N_REAL + N_FAKE
    W1 = rng.normal(0, 0.1, (n_in, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, 0.1, (H, 1)).astype(np.float32)
    mask = init_mask(rng, n_in, H)
    W1 *= mask
    lr, wd = 1e-2, 2e-4
    for _ in range(changes):
        for _ in range(100):
            x = rng.standard_normal((64, n_in)).astype(np.float32)
            y = (3 * x[:, 0] - 2 * x[:, 1])[:, None]
            h_pre = x @ W1 + b1
            h = np.maximum(h_pre, 0)
            err = h @ W2 - y
            gW2 = h.T @ err / len(x) + wd * W2
            gh = err @ W2.T * (h_pre > 0)
            gW1 = x.T @ gh / len(x) + wd * W1
            gb1 = gh.mean(0)
            W2 -= lr * gW2
            W1 -= lr * gW1
            b1 -= lr * gb1
            W1 *= mask
        mask = set_step(rng, W1, mask, zeta=0.05, prune_largest=prune_largest)
        W1 *= mask  # regrown weights start at 0
    return real_column_density(mask, N_REAL)


def test_init_mask_exact_count():
    m = init_mask(np.random.default_rng(1), 856, 256)
    assert int(m.sum()) == int(np.floor(0.2 * 856 * 256))


def test_set_step_preserves_active_count():
    rng = np.random.default_rng(2)
    m = init_mask(rng, 100, 32)
    w = rng.normal(size=(100, 32)) * m
    m2 = set_step(rng, w, m)
    assert m2.sum() == m.sum() and (m2 != m).sum() == 2 * int(np.ceil(0.05 * m.sum()))


def test_set_moves_input_weights_onto_real_columns():
    for seed in (0, 1, 2):
        assert _run(False, seed) >= 0.3, seed


def test_mutant_prune_largest_fails():
    for seed in (0, 1, 2):
        assert _run(True, seed) < 0.1, seed


if __name__ == "__main__":  # no pytest in the project venv
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
