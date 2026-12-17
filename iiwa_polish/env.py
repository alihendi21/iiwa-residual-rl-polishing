"""Gymnasium environment: residual RL on top of the classical polishing controller.

Action (4, in [-1, 1]), held for one control period (default 20 ms = 50 Hz):
    a0  extra normal-force feed-forward   (+/- 50 % of the force reference)
    a1  normal stiffness scale            (x 2**a1, i.e. 0.5 .. 2)
    a2  normal damping scale              (x 2**a2, i.e. 0.5 .. 2)
    a3  approach speed scale              (x 2**(1.5 a3), i.e. 0.35 .. 2.8; approach phase only)
    a4  tilt-alignment gain scale         (x 2**(2 a4), i.e. 0.25 .. 4; foam pad only)
An all-zero action reproduces the classical baseline exactly.

Observation (19 for the ball tool, 24 for the pad, float32): only signals a real cell would
have (F/T sensor, joint encoders, flange stroke, the nominal path) - no ground truth. The pad
adds the measured contact moment at the pad centre and the current tilt correction.

With ``flange=True`` the task uses the active contact flange; a1 and a2 then scale the
flange damping and the arm's stroke-regulation gain instead of the arm's normal impedance.
With ``residual_after_contact=True`` (hybrid mode) the residual is forced to zero until
contact is detected, so the approach is purely classical and the policy only acts on the
part.

Reward (per control step; rate-based terms are scaled by k = control_dt / 20 ms so
the weights mean the same at 50 Hz and 100 Hz):

    r = - k * w_track * mean(((F - F_ref) / F_ref)^2)   force tracking (contact phases)
        - w_spike * max(0, F_max / F_ref - 1.2)^2    force spikes (quadratic, ANY phase:
                                                      the impact peaks before contact is detected)
        - k * w_loss * (share of time without contact during the sweep)
        - k * w_time                                  while approaching (cycle time)
        - k * w_res * |a|^2                           residual size after contact
        - w_smooth * |a - a_prev|^2                   action jumps

F is the true contact force (allowed in training, never observed by the policy).
The residual penalty keeps the policy at zero where the classical controller is
already good (steady sliding) and lets it act only where that pays off
(first contact, burrs).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import dataclasses

from .metrics import episode_metrics
from .task import ParamRanges, Phase, PolishingTask, ResidualConfig, TaskParams


OBS_LIMIT = 10.0   # observations are clipped to [-10, 10] (all are normalized, so this rarely acts)


class PolishingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, ranges: ParamRanges | None = None,
                 residual_cfg: ResidualConfig | None = None,
                 fixed_params: TaskParams | None = None,
                 param_overrides: dict | None = None,
                 flange: bool = False,
                 tool: str = "pad",
                 residual_after_contact: bool = False,
                 control_hz: float = 50.0,
                 max_time: float = 15.0, log: bool = False,
                 w_spike: float = 1.0, w_loss: float = 2.0, w_smooth: float = 0.5,
                 w_time: float = 0.02, w_res: float = 0.5, spike_threshold: float = 1.2,
                 w_track: float = 10.0):
        super().__init__()
        self.flange = flange
        self.residual_after_contact = residual_after_contact
        self.task = PolishingTask(residual_cfg=residual_cfg, control_dt=1.0 / control_hz, log=log,
                                  flange=flange, tool=tool)
        self.pad = self.task.pad
        self.n_actions = self.task.n_actions
        self.k = (1.0 / control_hz) / 0.02
        self.ranges = ranges or ParamRanges()
        self.fixed_params = fixed_params
        self.param_overrides = param_overrides or {}
        self.max_time = max_time
        self.w_spike, self.w_loss, self.w_smooth = w_spike, w_loss, w_smooth
        self.w_time, self.w_res, self.spike_threshold = w_time, w_res, spike_threshold
        self.w_track = w_track
        n_obs = 12 + 3 + self.n_actions + (4 if self.pad else 0)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.n_actions,), dtype=np.float32)
        self.observation_space = spaces.Box(-OBS_LIMIT, OBS_LIMIT, shape=(n_obs,),
                                            dtype=np.float32)
        self.prev_action = np.zeros(self.n_actions)

    # ------------------------------------------------------------------ helpers
    def _obs(self) -> np.ndarray:
        t, p = self.task, self.task.params
        F = p.force_ref
        pr = t.period or {}
        phase = np.zeros(3)
        phase[min(int(t.phase), 2)] = 1.0
        progress = t.s / p.sweep_length if t.phase >= Phase.SWEEP else 0.0
        if self.pad:   # contact moment (as a centre-of-pressure offset / pad radius), tilt correction
            m_scale = F * t.pad_contact.spec.radius
            pad_obs = np.concatenate([t.m_tilt / m_scale, t.theta / t.tg.limit])
        else:
            pad_obs = np.zeros(0)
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
             progress,
             # flange stroke relative to mid-stroke, and its velocity (0 without a flange)
             (t.stroke - t.fg.stroke_target) / 0.01 if self.flange else 0.0,
             float(t.d.qvel[7]) / 0.05 if self.flange else 0.0],
            phase,
            self.prev_action,
            pad_obs,
        ]).clip(-OBS_LIMIT, OBS_LIMIT).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        params = self.fixed_params or self.ranges.sample(self.np_random)
        if self.param_overrides:
            params = dataclasses.replace(params, **self.param_overrides)
        self.task.reset(params, seed=int(self.np_random.integers(2**31)))
        self.prev_action = np.zeros(self.n_actions)
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        if self.residual_after_contact and self.task.contact_time is None:
            a = np.zeros(self.n_actions)     # hybrid mode: the classical controller approaches
        done = self.task.control_step(a)
        pr = self.task.period
        F = self.task.params.force_ref

        k = self.k
        r = 0.0
        if self.task.contact_time is None:   # still approaching: cycle-time cost
            r -= k * self.w_time
        # spikes count in every phase (the first-contact impact peaks before contact is detected)
        r -= self.w_spike * max(0.0, pr["f_true_max"] / F - self.spike_threshold) ** 2
        if pr["contact_steps"] > 0:
            r -= k * self.w_track * pr["f_true_sq_err"] / pr["steps"]
            r -= k * self.w_loss * pr["loss_steps"] / pr["steps"]
            r -= k * self.w_res * float(np.sum(a ** 2))
        r -= self.w_smooth * float(np.sum((a - self.prev_action) ** 2))
        self.prev_action = a

        truncated = (not done) and self.task.t >= self.max_time
        info = {}
        if done and self.task.phase == Phase.DONE and self.task.contact_time is None:
            r -= 10.0                       # never touched the surface
        if (done or truncated) and self.task.log_enabled:
            info["metrics"] = episode_metrics(self.task.log_arrays(), F,
                                              sweep_speed=self.task.params.sweep_speed)
        return self._obs(), float(r), bool(done), bool(truncated), info
