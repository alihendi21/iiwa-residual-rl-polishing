"""Fast checks that the scene, the baseline and the environment work (pytest -q)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from iiwa_polish.env import PolishingEnv  # noqa: E402
from iiwa_polish.metrics import episode_metrics  # noqa: E402
from iiwa_polish.task import ParamRanges, PolishingTask, TaskParams  # noqa: E402


@pytest.fixture(scope="module")
def task():
    return PolishingTask()


def test_baseline_tracks_force_on_nominal_part(task):
    L = task.run_baseline(TaskParams())
    m = episode_metrics(L, 10.0)
    assert m["completed"]
    assert m["force_rmse"] < 0.3          # N, steady sliding without burr
    assert m["contact_loss_ms"] == 0
    assert m["lateral_err_max_mm"] < 1.0


@pytest.mark.parametrize("radius", [0.3, 1.0])
@pytest.mark.parametrize("offset_z", [-0.005, 0.005])
def test_contact_is_never_missed(task, radius, offset_z):
    """Regression test: resizing the workpiece must not break collision detection."""
    L = task.run_baseline(TaskParams(radius=radius, offset_z=offset_z))
    m = episode_metrics(L, 10.0)
    assert m["contact_loss_ms"] == 0
    assert L["dist_true"].min() > -0.0005  # tip never sinks into the part


def test_burr_produces_force_spike(task):
    L = task.run_baseline(TaskParams(burr_height=0.001))
    assert episode_metrics(L, 10.0)["sweep_peak"] > 20.0


def test_zero_action_equals_baseline():
    params = ParamRanges().sample(np.random.default_rng(3))
    env = PolishingEnv(fixed_params=params, log=True)
    env.reset(seed=11)
    while True:
        _, _, term, trunc, info = env.step(np.zeros(env.action_space.shape))
        if term or trunc:
            break
    f_env = env.task.log_arrays()["f_true"]
    # the env seeds the task's sensor noise with the first integer drawn from its np_random
    task_seed = int(np.random.default_rng(11).integers(2**31))
    L = PolishingTask().run_baseline(params, seed=task_seed)
    assert info["metrics"]["completed"]
    np.testing.assert_allclose(f_env, L["f_true"], atol=1e-9)


def test_env_api():
    from gymnasium.utils.env_checker import check_env
    env = PolishingEnv()
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (17,)
    obs, r, term, trunc, _ = env.step(env.action_space.sample())
    assert np.isfinite(r)
