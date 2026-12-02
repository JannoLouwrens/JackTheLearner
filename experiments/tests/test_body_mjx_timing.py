"""J28 cell 1: the MJX timing body compiles, both levels, and carries the cut and the fetch name."""
from experiments.body import mjx_timing as M


def test_job_and_probe_compile():
    b = M.job_body()
    compile(b, "job", "exec")
    probe = b.split('PROBE = r"""')[1].split('"""')[0]
    compile(probe, "probe", "exec")
    assert str(M.TIMESTEPS) in probe and "HumanoidStand" in probe and repr(M.FETCH) in b
    assert "nvidia-smi" in b          # the GPU kind is printed before anything can fail


def test_installs_a_real_pypi_name_and_forces_the_jax_path():
    """RESEARCH 11-27 04:11: `mujoco_playground` is a PyPI 404 and 0.2.0's humanoid defaults to
    impl="warp" — the cell must install `playground==0.2.0` and time the JAX/MJX path."""
    b = M.job_body()
    install = [l for l in b.splitlines() if '"pip", "install"' in l]
    assert len(install) == 1 and "'playground==0.2.0'" in install[0]
    assert '"mujoco_playground"' not in install[0]
    probe = b.split('PROBE = r"""')[1].split('"""')[0]
    assert 'config_overrides={"impl": "jax"}' in probe and "VERSIONS " in probe


def test_preamble_carries_the_box_verified_jax_triple():
    """J33 (2): brax 0.14.2 calls jax.device_put_replicated, removed by jax 0.10.0; the unpinned
    11-28 install got 0.11.1 and died. The install line must carry the pinned triple exactly, and
    an unpinned jax (the mutant that killed the cell) must not pass this check."""
    def pinned(body):
        line = [l for l in body.splitlines() if '"pip", "install"' in l][0]
        return all("'%s'" % p in line for p in ("jax[cuda12]==0.9.2", "brax==0.14.2", "playground==0.2.0"))
    b = M.job_body()
    assert pinned(b) and "__PINS__" not in b
    mutant = b.replace("'jax[cuda12]==0.9.2'", "'jax[cuda12]'")
    assert not pinned(mutant)
    compile(b, "job", "exec")
