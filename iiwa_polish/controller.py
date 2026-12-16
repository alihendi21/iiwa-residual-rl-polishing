"""Classical control layer (runs at the simulation rate, 1 kHz).

* Cartesian impedance control with gravity/Coriolis compensation and nullspace
  posture control (joint torque interface, as on the KUKA LBR via FRI).
* Stiffness and damping are split into a tangential part and a part along the
  surface normal, so the normal behaviour can be changed independently
  (this is what the RL policy adapts later: variable impedance).
* An outer PI force loop on the measured normal contact force produces a force
  feed-forward along the normal (parallel force/position control).
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


@dataclass
class ImpedanceGains:
    k_tangential: float = 2000.0   # N/m
    d_tangential: float = 120.0    # Ns/m
    k_normal: float = 1000.0       # N/m
    d_normal: float = 60.0         # Ns/m
    k_rot: float = 150.0           # Nm/rad
    d_rot: float = 12.0            # Nms/rad
    k_null: float = 20.0           # Nm/rad (posture in the nullspace)
    d_null: float = 2.0            # Nms/rad


@dataclass
class ForceGains:
    kp: float = 0.4                # feedback gain on the force error (-)
    ki: float = 8.0                # 1/s
    integral_limit: float = 30.0   # N, anti-windup clamp of the integral term
    cutoff_hz: float = 40.0        # low-pass filter on the measured force


@dataclass
class ImpedanceTarget:
    p: np.ndarray                  # desired TCP position (world)
    R: np.ndarray                  # desired TCP orientation (world, 3x3)
    v: np.ndarray                  # desired TCP velocity (world)
    n: np.ndarray                  # unit surface normal (outward)
    f_normal: float = 0.0          # force pushed into the surface along -n [N]
    k_normal: float | None = None  # override of normal stiffness
    d_normal: float | None = None  # override of normal damping


class CartesianImpedanceController:
    def __init__(self, model: mujoco.MjModel, gains: ImpedanceGains | None = None,
                 site: str = "tcp"):
        self.m = model
        self.g = gains or ImpedanceGains()
        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site)
        self.nv = 7
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.tau_limit = model.actuator_ctrlrange[:7, 1].copy()   # arm joints only
        self.q_posture = np.zeros(self.nv)

    def compute(self, d: mujoco.MjData, t: ImpedanceTarget) -> np.ndarray:
        g = self.g
        mujoco.mj_jacSite(self.m, d, self.jacp, self.jacr, self.site_id)
        J = np.vstack([self.jacp[:, :7], self.jacr[:, :7]])
        qd = d.qvel[:7]
        p = d.site_xpos[self.site_id]
        R = d.site_xmat[self.site_id].reshape(3, 3)
        v = J[:3] @ qd
        w = J[3:] @ qd

        n = t.n
        Pn = np.outer(n, n)
        Pt = np.eye(3) - Pn
        kn = g.k_normal if t.k_normal is None else t.k_normal
        dn = g.d_normal if t.d_normal is None else t.d_normal
        K = g.k_tangential * Pt + kn * Pn
        D = g.d_tangential * Pt + dn * Pn

        force = K @ (t.p - p) + D @ (t.v - v) - n * t.f_normal
        # orientation error as rotation vector of R_d R^T
        e_rot = rotation_error(t.R, R)
        torque = g.k_rot * e_rot - g.d_rot * w

        wrench = np.concatenate([force, torque])
        tau = J.T @ wrench + d.qfrc_bias[:7]

        # nullspace posture task (keeps the redundant elbow away from limits)
        JJt = J @ J.T + 1e-4 * np.eye(6)
        J_pinv = J.T @ np.linalg.inv(JJt)
        N = np.eye(7) - J.T @ J_pinv.T
        tau += N @ (g.k_null * (self.q_posture - d.qpos[:7]) - g.d_null * qd)
        return np.clip(tau, -self.tau_limit, self.tau_limit)


class NormalForcePI:
    """Outer force loop: returns the force feed-forward along -n."""

    def __init__(self, gains: ForceGains | None = None, dt: float = 1e-3):
        self.g = gains or ForceGains()
        self.dt = dt
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.f_filt = 0.0

    def filter(self, f_meas: float) -> float:
        a = 1.0 - np.exp(-2 * np.pi * self.g.cutoff_hz * self.dt)
        self.f_filt += a * (f_meas - self.f_filt)
        return self.f_filt

    def compute(self, f_ref: float, f_filt: float, kp_scale: float = 1.0) -> float:
        e = f_ref - f_filt
        self.integral = float(np.clip(self.integral + self.g.ki * e * self.dt,
                                      -self.g.integral_limit, self.g.integral_limit))
        return max(0.0, f_ref + kp_scale * self.g.kp * e + self.integral)


def rotation_error(R_d: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotation vector that rotates R onto R_d (world frame)."""
    q_d = np.zeros(4)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q_d, R_d.flatten())
    mujoco.mju_mat2Quat(q, R.flatten())
    q_inv = np.zeros(4)
    mujoco.mju_negQuat(q_inv, q)
    q_err = np.zeros(4)
    mujoco.mju_mulQuat(q_err, q_d, q_inv)
    if q_err[0] < 0:
        q_err = -q_err
    e = np.zeros(3)
    mujoco.mju_quat2Vel(e, q_err, 1.0)
    return e
