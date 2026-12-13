"""Gymnasium environment: residual RL on top of the classical polishing controller.

Action (4, in [-1, 1]), held for one 20 ms control period:
    a0  extra normal-force feed-forward   (+/- 50 % of the force reference)
    a1  normal stiffness scale            (x 2**a1, i.e. 0.5 .. 2)
    a2  normal damping scale              (x 2**a2, i.e. 0.5 .. 2)
    a3  approach speed scale              (x 2**(1.5 a3), i.e. 0.35 .. 2.8; approach phase only)
An all-zero action reproduces the classical baseline exactly.

Observation (17, float32): only signals a real cell would have
(F/T sensor, joint encoders, the nominal path) - no ground truth.

Reward: squared force-tracking error (true force, training-time only),
penalties for force spikes, contact loss, approach time (cycle time) and
action jumps. The impact peak at first contact is mostly set by the approach
speed, so the policy has to trade cycle time against impact force.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .metrics import episode_metrics
from .task import N_ACTIONS, ParamRanges, Phase, PolishingTask, ResidualConfig, TaskParams


class PolishingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, ranges: ParamRanges | None = None,
                 residual_cfg: ResidualConfig | None = None,
                 fixed_params: TaskParams | None = None,
                 max_time: float = 15.0, log: bool = False,
                 w_spike: float = 0.5, w_loss: float = 2.0, w_smooth: float = 0.05,
                 w_time: float = 0.05):
        super().__init__()
        self.task = PolishingTask(residual_cfg=residual_cfg, log=log)
        self.ranges = ranges or ParamRanges()
        self.fixed_params = fixed_params
        self.max_time = max_time
        self.w_spike, self.w_loss, self.w_smooth, self.w_time = w_spike, w_loss, w_smooth, w_time
        self.action_space = spaces.Box(-1.0, 1.0, shape=(N_ACTIONS,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(10 + 3 + N_ACTIONS,), dtype=np.float32)
        self.prev_action = np.zeros(N_ACTIONS)

    # ------------------------------------------------------------------ helpers
    def _obs(self) -> np.ndarray:
        t, p = self.task, self.task.params
        F = p.force_ref
        pr = t.period or {}
        phase = np.zeros(3)
        phase[min(int(t.phase), 2)] = 1.0
        progress = t.s / p.sweep_length if t.phase >= Phase.SWEEP else 0.0
        return np.concatenate([
            [(t.f_filt - t.f_ref) / F,          # force error (sensor)
             t.f_filt / F,
             t.f_ref / F,
             pr.get("f_filt_max", 0.0) / F,     # peak in the last period (spike detector)
             t.fpi.integral / F,                # state of the PI integrator
             t.f_cmd / F,
             t.v_normal / 0.05,                 # normal velocity from joint encoders
             t.normal_offset / p.approach_height,
             0.3 / p.radius,                    # nominal curvature (known from CAD)
             progress],
            phase,
            self.prev_action,
        ]).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        params = self.fixed_params or self.ranges.sample(self.np_random)
        self.task.reset(params, seed=int(self.np_random.integers(2**31)))
        self.prev_action = np.zeros(N_ACTIONS)
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        done = self.task.control_step(a)
        pr = self.task.period
        F = self.task.params.force_ref

        r = 0.0
        if self.task.contact_time is None:   # still approaching: cycle-time cost
            r -= self.w_time
        if pr["contact_steps"] > 0:
            r -= pr["f_true_sq_err"] / pr["steps"]
            r -= self.w_spike * max(0.0, pr["f_true_max"] / F - 1.5)
            r -= self.w_loss * pr["loss_steps"] / pr["steps"]
        r -= self.w_smooth * float(np.sum((a - self.prev_action) ** 2))
        self.prev_action = a

        truncated = (not done) and self.task.t >= self.max_time
        info = {}
        if done and self.task.phase == Phase.DONE and self.task.contact_time is None:
            r -= 10.0                       # never touched the surface
        if (done or truncated) and self.task.log_enabled:
            info["metrics"] = episode_metrics(self.task.log_arrays(), F)
        return self._obs(), float(r), bool(done), bool(truncated), info
