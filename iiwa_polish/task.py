"""Polishing task: approach -> contact -> dwell -> sweep over a curved workpiece.

``PolishingTask`` owns the MuJoCo model, the classical controller and the phase
logic. It runs at 1 kHz and exposes ``control_step(residual)``, which advances
one RL control period (default 20 ms = 50 Hz) with the residual action held
constant. With ``residual=None`` it is the pure classical baseline.

The controller only knows the *nominal* workpiece geometry. The *true*
workpiece (pose offset, contact stiffness, friction) is randomized at reset and
is never shown to the controller or the policy.

Contact model
-------------
Normal contact uses MuJoCo's soft contact (condim=1) with a mass-normalized
``solref = (timeconst, dampratio)``. Sliding friction is applied as a
regularized Coulomb force at the tool tip, ``F_t = -mu * F_n * tanh(|v_t|/v_s) * v_t/|v_t|``.
MuJoCo's built-in frictional contact (condim=3) made the rigid spherical tip
bounce at ~50 Hz while sliding, which is a simulation artefact and not
something a controller should be tuned against.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import mujoco
import numpy as np

from .controller import (CartesianImpedanceController, ForceGains, ImpedanceGains,
                         ImpedanceTarget, NormalForcePI, rotation_error)
from .geometry import CylinderSurface

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "polishing_scene.xml"
TIP_RADIUS = 0.012
WORKPIECE_X = 0.60      # x of the path plane (cylinder axis is along world x)
WORKPIECE_TOP_Z = 0.25  # nominal z of the highest surface point
HALF_LENGTH = 0.08      # half length of the cylinder along its axis
FRICTION_V_SLIP = 0.002 # m/s, regularization velocity of the Coulomb friction


class Phase(IntEnum):
    APPROACH = 0
    CONTACT = 1
    SWEEP = 2
    DONE = 3


@dataclass
class TaskParams:
    """Parameters of one episode. ``ParamRanges.sample`` draws them at random."""
    radius: float = 0.5            # m, workpiece curvature radius
    offset_y: float = 0.0          # m, true workpiece pose error (unknown to controller)
    offset_z: float = 0.0          # m
    contact_timeconst: float = 0.01  # s, MuJoCo solref time constant (smaller = stiffer)
    contact_dampratio: float = 1.0   # MuJoCo solref damping ratio
    friction: float = 0.4          # sliding friction coefficient
    force_ref: float = 10.0        # N, desired normal force
    force_noise: float = 0.2       # N, std of F/T sensor noise
    sweep_speed: float = 0.05      # m/s
    sweep_length: float = 0.30     # m
    approach_speed: float = 0.02   # m/s
    approach_height: float = 0.02  # m above the nominal surface
    burr_height: float = 0.0       # m, 0 = no burr
    burr_position: float = 0.5     # where the burr sits along the sweep (0 = start, 1 = end)


@dataclass
class ParamRanges:
    radius: tuple = (0.3, 1.0)
    offset_y: tuple = (-0.005, 0.005)
    offset_z: tuple = (-0.005, 0.005)
    log10_contact_timeconst: tuple = (np.log10(0.005), np.log10(0.04))
    contact_dampratio: tuple = (0.7, 1.2)
    friction: tuple = (0.1, 0.8)
    force_ref: tuple = (10.0, 10.0)
    force_noise: tuple = (0.1, 0.4)
    burr_probability: float = 0.5
    burr_height: tuple = (0.0003, 0.0015)
    burr_position: tuple = (0.25, 0.85)

    def sample(self, rng: np.random.Generator) -> TaskParams:
        u = lambda r: float(rng.uniform(*r))
        return TaskParams(radius=u(self.radius), offset_y=u(self.offset_y),
                          offset_z=u(self.offset_z),
                          contact_timeconst=10 ** u(self.log10_contact_timeconst),
                          contact_dampratio=u(self.contact_dampratio),
                          friction=u(self.friction), force_ref=u(self.force_ref),
                          force_noise=u(self.force_noise),
                          burr_height=u(self.burr_height) if rng.random() < self.burr_probability else 0.0,
                          burr_position=u(self.burr_position))


@dataclass
class ResidualConfig:
    """How a residual action a in [-1, 1]^4 changes the classical controller."""
    force_ff_frac: float = 0.5        # a0: extra force feed-forward, +/- frac * force_ref
    log2_k_normal: float = 1.0        # a1: normal stiffness scaled by 2**(a1 * this)
    log2_d_normal: float = 1.0        # a2: normal damping scaled by 2**(a2 * this)
    log2_approach_speed: float = 1.5  # a3: approach speed scaled by 2**(a3 * this), i.e. 0.35x .. 2.8x


N_ACTIONS = 4


class PolishingTask:
    def __init__(self, imp_gains: ImpedanceGains | None = None,
                 force_gains: ForceGains | None = None,
                 residual_cfg: ResidualConfig | None = None,
                 control_dt: float = 0.02, log: bool = True):
        self.m = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
        self.d = mujoco.MjData(self.m)
        self.dt = self.m.opt.timestep
        self.substeps = int(round(control_dt / self.dt))
        self.ctrl = CartesianImpedanceController(self.m, imp_gains)
        self.fpi = NormalForcePI(force_gains, self.dt)
        self.res_cfg = residual_cfg or ResidualConfig()
        self.log_enabled = log

        mid = lambda t, n: mujoco.mj_name2id(self.m, t, n)
        self.wp_geom = mid(mujoco.mjtObj.mjOBJ_GEOM, "workpiece")
        self.burr_geom = mid(mujoco.mjtObj.mjOBJ_GEOM, "burr")
        self.tip_geom = mid(mujoco.mjtObj.mjOBJ_GEOM, "tool_tip")
        self.ft_site = mid(mujoco.mjtObj.mjOBJ_SITE, "ft_site")
        self.tcp_site = mid(mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.f_adr = self.m.sensor_adr[mid(mujoco.mjtObj.mjOBJ_SENSOR, "ft_force")]
        self._jacp = np.zeros((3, self.m.nv))
        self.rng = np.random.default_rng(0)
        self.params = TaskParams()

    # ------------------------------------------------------------------ reset
    def reset(self, params: TaskParams | None = None, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        p = self.params = params or TaskParams()
        R = p.radius
        self.nominal = CylinderSurface(WORKPIECE_X, 0.0, WORKPIECE_TOP_Z - R, R)
        self.true = CylinderSurface(WORKPIECE_X, p.offset_y,
                                    WORKPIECE_TOP_Z - R + p.offset_z, R)
        self._apply_workpiece(p)

        L = p.sweep_length
        self.phi_start = -0.5 * L / R
        self.phi_end = 0.5 * L / R

        # initial joint configuration from IK: TCP above the first path point
        n0 = self.nominal.normal(self.phi_start)
        p0 = self.nominal.point(self.phi_start) + (TIP_RADIUS + p.approach_height) * n0
        R0 = self.nominal.tool_orientation(self.phi_start)
        mujoco.mj_resetData(self.m, self.d)
        q0 = self._ik(p0, R0)
        self.d.qpos[:7] = q0
        self.d.qvel[:] = 0
        self.ctrl.q_posture = q0.copy()
        self.f_tare = self._tare()

        self.fpi.reset()
        self.phase = Phase.APPROACH
        self.t = 0.0
        self.t_phase = 0.0
        self.phi = self.phi_start
        self.s = 0.0                    # arc length travelled in the sweep
        self.normal_offset = p.approach_height
        self.f_meas = 0.0
        self.f_filt = 0.0
        self.f_cmd = 0.0
        self.f_ref = 0.0
        self.f_normal_true = 0.0
        self.contact_time = None
        self.residual = np.zeros(N_ACTIONS)
        self.v_normal = 0.0
        self.period = {}
        self.logs = {k: [] for k in ("t", "phase", "f_meas", "f_filt", "f_ref", "f_cmd",
                                     "f_true", "dist_true", "lateral_err", "path_err",
                                     "k_normal", "d_normal", "residual", "tau")}
        mujoco.mj_forward(self.m, self.d)
        return self

    def _apply_workpiece(self, p: TaskParams):
        m, g, tip = self.m, self.wp_geom, self.tip_geom
        m.geom_size[g, 0] = p.radius
        m.geom_size[g, 1] = HALF_LENGTH
        m.geom_rbound[g] = np.hypot(p.radius, HALF_LENGTH)
        if hasattr(m, "geom_aabb"):
            m.geom_aabb[g] = [0, 0, 0, p.radius, p.radius, HALF_LENGTH]
        m.geom_pos[g] = [self.true.center_x, self.true.center_y, self.true.center_z]
        for gid in (g, tip, self.burr_geom):
            m.geom_solref[gid] = [p.contact_timeconst, p.contact_dampratio]
        # burr: capsule along the cylinder axis, protruding burr_height above the surface
        b = self.burr_geom
        if p.burr_height > 0:
            r_b = m.geom_size[b, 0]
            phi_b = (p.burr_position - 0.5) * p.sweep_length / p.radius
            c = self.true.point(phi_b) + (p.burr_height - r_b) * self.true.normal(phi_b)
            m.geom_pos[b] = c
            m.geom_contype[b] = m.geom_conaffinity[b] = 2
            m.geom_rgba[b, 3] = 1.0
        else:
            m.geom_pos[b] = [WORKPIECE_X, 0.0, WORKPIECE_TOP_Z - 0.01]  # hidden inside the part
            m.geom_contype[b] = m.geom_conaffinity[b] = 0
            m.geom_rgba[b, 3] = 0.0

    def _ik(self, p_des, R_des, iters=300):
        """Damped least-squares IK for the TCP site (only used at reset)."""
        m, d = self.m, self.d
        lo, hi = 0.98 * m.jnt_range[:7, 0], 0.98 * m.jnt_range[:7, 1]
        q = np.array([0.0, 0.5, 0.0, -1.5, 0.0, 1.1, 0.0])
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            d.qpos[:7] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            err = np.concatenate([p_des - d.site_xpos[self.tcp_site],
                                  rotation_error(R_des, d.site_xmat[self.tcp_site].reshape(3, 3))])
            if np.linalg.norm(err) < 1e-8:
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, self.tcp_site)
            J = np.vstack([jacp[:, :7], jacr[:, :7]])
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err), lo, hi)
        if np.linalg.norm(err) > 1e-4:
            raise RuntimeError(f"IK did not converge (error {np.linalg.norm(err):.2e})")
        return q

    def _tare(self):
        """Free-space F/T reading in world frame under gravity compensation (tool weight)."""
        d = self.d
        mujoco.mj_forward(self.m, d)
        d.ctrl[:7] = d.qfrc_bias[:7]
        mujoco.mj_forward(self.m, d)
        return self._ft_world()

    def _ft_world(self):
        Rs = self.d.site_xmat[self.ft_site].reshape(3, 3)
        return Rs @ self.d.sensordata[self.f_adr:self.f_adr + 3]

    def _true_contact_force(self) -> float:
        """Ground-truth normal contact force on the tip (call after mj_step2)."""
        f = 0.0
        c6 = np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if self.tip_geom in (c.geom1, c.geom2):
                mujoco.mj_contactForce(self.m, self.d, i, c6)
                f += c6[0]
        return f

    def _friction_torques(self) -> np.ndarray:
        """Regularized Coulomb friction at the tip, mapped to joint torques."""
        d = self.d
        if self.f_normal_true <= 0.0:
            return np.zeros(self.m.nv)
        mujoco.mj_jacSite(self.m, d, self._jacp, None, self.tcp_site)
        tcp = d.site_xpos[self.tcp_site]
        v = self._jacp @ d.qvel
        n = self.true.normal(self.true.project(tcp))
        vt = v - n * (n @ v)
        speed = np.linalg.norm(vt)
        f_t = -self.params.friction * self.f_normal_true * np.tanh(speed / FRICTION_V_SLIP) \
            * vt / (speed + 1e-12)
        return self._jacp.T @ f_t

    # ------------------------------------------------------------------ step
    def control_step(self, residual: np.ndarray | None = None) -> bool:
        """Advance one control period. Returns True when the episode is done."""
        self.residual = np.zeros(N_ACTIONS) if residual is None else np.clip(residual, -1, 1)
        self.period = {"f_true_sq_err": 0.0, "f_true_max": 0.0, "f_filt_max": 0.0,
                       "loss_steps": 0, "steps": 0, "contact_steps": 0}
        for _ in range(self.substeps):
            self._sim_step()
            self._accumulate_period()
            if self.phase == Phase.DONE:
                return True
        return False

    def _accumulate_period(self):
        pr = self.period
        pr["steps"] += 1
        pr["f_filt_max"] = max(pr["f_filt_max"], self.f_filt)
        if self.phase in (Phase.CONTACT, Phase.SWEEP):
            pr["contact_steps"] += 1
            pr["f_true_sq_err"] += ((self.f_normal_true - self.f_ref) / self.params.force_ref) ** 2
            pr["f_true_max"] = max(pr["f_true_max"], self.f_normal_true)
            if self.phase == Phase.SWEEP and self.f_normal_true < 0.5:
                pr["loss_steps"] += 1

    def _sim_step(self):
        m, d, p = self.m, self.d, self.params
        mujoco.mj_step1(m, d)
        d.qfrc_applied[:] = self._friction_torques()

        # --- measured normal force from the wrist F/T sensor (tared, noisy)
        n_nom = self.nominal.normal(self.phi)
        f_world = self._ft_world() - self.f_tare
        self.f_meas = float(-n_nom @ f_world) + self.rng.normal(0.0, p.force_noise)
        self.f_filt = self.fpi.filter(self.f_meas)

        # --- residual action (zero = pure classical controller)
        a = self.residual
        rc = self.res_cfg
        k_n = self.ctrl.g.k_normal * 2 ** (a[1] * rc.log2_k_normal)
        d_n = self.ctrl.g.d_normal * 2 ** (a[2] * rc.log2_d_normal)
        f_res = a[0] * rc.force_ff_frac * p.force_ref

        # --- phase logic / reference generation
        f_ref = 0.0
        f_cmd = 0.0
        v_d = np.zeros(3)
        if self.phase == Phase.APPROACH:
            v_app = p.approach_speed * 2 ** (a[3] * rc.log2_approach_speed)
            self.normal_offset -= v_app * self.dt
            v_d = -v_app * n_nom
            if self.f_filt > 1.0 and self.t > 0.1:      # contact detected
                self.phase, self.t_phase = Phase.CONTACT, 0.0
                self.contact_time = self.t
            elif self.normal_offset < -0.02:          # missed the surface: stop
                self.phase = Phase.DONE
        if self.phase in (Phase.CONTACT, Phase.SWEEP):
            ramp = min(1.0, self.t_phase / 0.3) if self.phase == Phase.CONTACT else 1.0
            f_ref = ramp * p.force_ref
            f_cmd = self.fpi.compute(f_ref, self.f_filt) + f_res
            if self.phase == Phase.CONTACT and self.t_phase > 0.8:
                self.phase, self.t_phase = Phase.SWEEP, 0.0
        if self.phase == Phase.SWEEP:
            # smooth start: speed ramps up over 0.3 s
            speed = p.sweep_speed * min(1.0, self.t_phase / 0.3)
            self.s += speed * self.dt
            self.phi = self.phi_start + self.s / p.radius
            v_d = speed * self.nominal.tangent(self.phi)
            if self.phi >= self.phi_end:
                self.phase = Phase.DONE

        n_nom = self.nominal.normal(self.phi)
        target = ImpedanceTarget(
            p=self.nominal.point(self.phi) + (TIP_RADIUS + self.normal_offset) * n_nom,
            R=self.nominal.tool_orientation(self.phi), v=v_d, n=n_nom,
            f_normal=max(0.0, f_cmd), k_normal=k_n, d_normal=d_n)
        d.ctrl[:7] = self.ctrl.compute(d, target)
        self.v_normal = float(n_nom @ (self.ctrl.jacp[:, :7] @ d.qvel[:7]))
        mujoco.mj_step2(m, d)

        self.f_normal_true = self._true_contact_force()
        self.f_ref, self.f_cmd = f_ref, f_cmd
        self.t += self.dt
        self.t_phase += self.dt
        if self.log_enabled:
            self._log(f_ref, f_cmd, k_n, d_n)

    def _log(self, f_ref, f_cmd, k_n, d_n):
        tcp = self.d.site_xpos[self.tcp_site]
        phi_true = self.true.project(tcp)
        lg = self.logs
        lg["t"].append(self.t)
        lg["phase"].append(int(self.phase))
        lg["f_meas"].append(self.f_meas)
        lg["f_filt"].append(self.f_filt)
        lg["f_ref"].append(f_ref)
        lg["f_cmd"].append(f_cmd)
        lg["f_true"].append(self.f_normal_true)
        lg["dist_true"].append(self.true.signed_distance(tcp) - TIP_RADIUS)
        lg["lateral_err"].append(tcp[0] - WORKPIECE_X)        # path lies in the plane x = WORKPIECE_X
        lg["path_err"].append(self.true.radius * (phi_true - self.phi))  # along-path error
        lg["k_normal"].append(k_n)
        lg["d_normal"].append(d_n)
        lg["residual"].append(self.residual.copy())
        lg["tau"].append(self.d.ctrl[:7].copy())

    def log_arrays(self) -> dict:
        return {k: np.asarray(v) for k, v in self.logs.items()}

    def run_baseline(self, params: TaskParams | None = None, seed: int | None = None,
                     max_time: float = 15.0) -> dict:
        self.reset(params, seed)
        while not self.control_step(None) and self.t < max_time:
            pass
        return self.log_arrays()
