"""Fast checks that the scene, the baseline and the environment work (pytest -q).

The first group tests the earlier ball tool (tool="ball"), the last group the foam pad."""

from pathlib import Path

import numpy as np
import pytest

from iiwa_polish.env import PolishingEnv
from iiwa_polish.metrics import episode_metrics
from iiwa_polish.task import ParamRanges, PolishingTask, TaskParams, TiltGains


@pytest.fixture(scope="module")
def task():
    return PolishingTask(tool="ball")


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
    env = PolishingEnv(fixed_params=params, log=True, tool="ball")
    env.reset(seed=11)
    while True:
        _, _, term, trunc, info = env.step(np.zeros(env.action_space.shape))
        if term or trunc:
            break
    f_env = env.task.log_arrays()["f_true"]
    # the env seeds the task's sensor noise with the first integer drawn from its np_random
    task_seed = int(np.random.default_rng(11).integers(2**31))
    L = PolishingTask(tool="ball").run_baseline(params, seed=task_seed)
    assert info["metrics"]["completed"]
    np.testing.assert_allclose(f_env, L["f_true"], atol=1e-9)


def test_env_api():
    from gymnasium.utils.env_checker import check_env
    env = PolishingEnv(tool="ball")
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (19,)
    obs, r, term, trunc, _ = env.step(env.action_space.sample())
    assert np.isfinite(r)


def test_two_stage_approach_lowers_impact(task):
    stiff = dict(contact_timeconst=0.005)
    m_const = episode_metrics(task.run_baseline(TaskParams(**stiff)), 10.0)
    m_two = episode_metrics(task.run_baseline(TaskParams(
        approach_speed=0.04, approach_slow_zone=0.008, approach_slow_speed=0.0075, **stiff)), 10.0)
    assert m_two["impact_peak"] < 0.6 * m_const["impact_peak"]


def test_policy_rate_does_not_change_baseline():
    """At zero action, a 100 Hz policy loop must give exactly the 50 Hz result."""
    params = ParamRanges().sample(np.random.default_rng(5))
    forces = []
    for hz in (50, 100):
        env = PolishingEnv(fixed_params=params, control_hz=hz, log=True, tool="ball")
        env.reset(seed=2)
        while True:
            obs, _, term, trunc, _ = env.step(np.zeros(env.action_space.shape))
            assert env.observation_space.contains(obs)
            if term or trunc:
                break
        forces.append(env.task.log_arrays()["f_true"])
    np.testing.assert_allclose(forces[0], forces[1], atol=1e-9)


def test_impact_before_contact_detection_is_penalized():
    """Regression test: a fast approach must not hide its impact force from the reward."""
    params = TaskParams(contact_timeconst=0.005)
    returns = []
    for a3 in (0.0, 1.0):                      # nominal vs. 2.8x approach speed
        env = PolishingEnv(fixed_params=params, tool="ball")
        env.reset(seed=0)
        total = 0.0
        while env.task.phase < 2:              # until the sweep starts
            _, r, term, trunc, _ = env.step(np.array([0, 0, 0, a3]))
            total += r
            if term or trunc:
                break
        returns.append(total)
    assert returns[1] < returns[0]             # rushing in is worse despite the shorter approach


@pytest.fixture(scope="module")
def flange_task():
    return PolishingTask(flange=True, tool="ball")


def test_flange_force_measurement_unbiased(flange_task):
    """Regression test: the F/T tare must use the weight at rest (flange head settles at reset)."""
    m = episode_metrics(flange_task.run_baseline(TaskParams()), 10.0)
    assert m["completed"]
    assert m["force_rmse"] < 0.3


def test_flange_absorbs_impact_and_burr(task, flange_task):
    hard = TaskParams(contact_timeconst=0.005, burr_height=0.001)
    rigid = episode_metrics(task.run_baseline(hard), 10.0)
    flange = episode_metrics(flange_task.run_baseline(hard), 10.0)
    assert flange["impact_peak"] < 0.4 * rigid["impact_peak"]
    assert flange["sweep_peak"] < 0.4 * rigid["sweep_peak"]
    assert flange["contact_loss_ms"] == 0


def test_removal_metric_sees_the_burr(task):
    clean = episode_metrics(task.run_baseline(TaskParams()), 10.0, sweep_speed=0.05)
    burr = episode_metrics(task.run_baseline(TaskParams(burr_height=0.001, contact_timeconst=0.005)),
                           10.0, sweep_speed=0.05)
    assert clean["removal_cv"] < 0.015
    assert burr["removal_cv"] > 2 * clean["removal_cv"]


def test_flange_env_api():
    env = PolishingEnv(flange=True, tool="ball")
    obs, _ = env.reset(seed=0)
    assert obs.shape == (19,)
    for _ in range(5):
        obs, r, term, trunc, _ = env.step(env.action_space.sample())
        assert np.isfinite(r) and env.observation_space.contains(obs)


def test_hybrid_mode_keeps_classical_approach():
    """With residual_after_contact the policy cannot change anything before contact."""
    params = TaskParams(approach_speed=0.04)
    times = []
    for hybrid, action in ((False, 0.0), (True, 1.0)):
        env = PolishingEnv(fixed_params=params, flange=True, residual_after_contact=hybrid, log=True,
                           tool="ball")
        env.reset(seed=3)
        while env.task.contact_time is None:
            env.step(np.full(4, action))
        times.append(env.task.contact_time)
    assert times[0] == times[1]


def test_stored_policy_runs():
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import SAC
    path = Path(__file__).resolve().parent.parent / "models" / "policies" / "sac_flange_200k" / "policy.zip"
    policy = SAC.load(path, device="cpu")
    env = PolishingEnv(flange=True, control_hz=100, residual_after_contact=True,
                       param_overrides=dict(approach_speed=0.04), tool="ball")
    obs, _ = env.reset(seed=0)
    for _ in range(200):
        a, _ = policy.predict(obs, deterministic=True)
        obs, r, term, trunc, _ = env.step(a)
        assert np.isfinite(r)


# ---------------------------------------------------------------------- foam pad
@pytest.fixture(scope="module", params=[False, True], ids=["pad_arm", "pad_flange"])
def pad_task(request):
    return PolishingTask(tool="pad", flange=request.param)


def test_pad_tracks_force_and_removes_evenly(pad_task):
    L = pad_task.run_baseline(TaskParams())
    m = episode_metrics(L, 10.0)
    assert m["completed"] and m["contact_loss_ms"] == 0
    assert m["force_rmse"] < 0.2
    assert m["removal_cv"] < 0.02 and m["removal_asym"] < 0.02
    assert 0.85 < m["removal_min"] and m["removal_max"] < 1.2     # 1.0 = nominal removal


def test_pad_wrench_reaches_the_ft_sensor(pad_task):
    """The foam contact is applied as an external wrench: the wrist sensor must measure it."""
    L = pad_task.run_baseline(TaskParams(force_noise=0.0))
    sw = L["phase"] == 2
    assert abs(np.mean(L["f_filt"][sw]) - np.mean(L["f_true"][sw])) < 0.1


@pytest.mark.parametrize("radius", [0.3, 1.0])
def test_pad_contact_on_tight_and_flat_curves(pad_task, radius):
    m = episode_metrics(pad_task.run_baseline(TaskParams(radius=radius, offset_z=0.005)), 10.0)
    assert m["completed"] and m["contact_loss_ms"] == 0


def test_tilt_alignment_centres_the_pressure():
    tilted = TaskParams(tilt=np.radians(2.0))
    on = episode_metrics(PolishingTask(tool="pad").run_baseline(tilted), 10.0)
    off = episode_metrics(PolishingTask(tool="pad", tilt_gains=TiltGains(enabled=False))
                          .run_baseline(tilted), 10.0)
    assert off["removal_asym"] > 0.5 and off["cop_offset_mm"] > 10      # one edge does the work
    assert on["removal_asym"] < 0.05 and on["cop_offset_mm"] < 2


def test_pad_removal_sees_the_burr(pad_task):
    m = episode_metrics(pad_task.run_baseline(TaskParams(burr_height=0.001)), 10.0)
    assert m["burr_removal"] > 1.2          # the pad presses harder on the ridge
    assert m["removal_min"] < 0.95          # ... and lifts off the surface around it


def test_pad_env_api_and_zero_action():
    from gymnasium.utils.env_checker import check_env
    env = PolishingEnv(tool="pad", flange=True)
    check_env(env, skip_render_check=True)
    params = ParamRanges().sample(np.random.default_rng(3))
    env = PolishingEnv(fixed_params=params, log=True, tool="pad", flange=True)
    obs, _ = env.reset(seed=11)
    assert obs.shape == (24,) and env.action_space.shape == (5,)
    while True:
        obs, r, term, trunc, info = env.step(np.zeros(5))
        assert np.isfinite(r) and env.observation_space.contains(obs)
        if term or trunc:
            break
    task_seed = int(np.random.default_rng(11).integers(2**31))
    L = PolishingTask(tool="pad", flange=True).run_baseline(params, seed=task_seed)
    np.testing.assert_allclose(env.task.log_arrays()["f_true"], L["f_true"], atol=1e-9)
