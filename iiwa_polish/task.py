"""Polishing task: approach -> contact -> dwell -> sweep over a curved workpiece.

``PolishingTask`` owns the MuJoCo model, the classical controller and the phase
logic. It runs at 1 kHz and exposes ``control_step(residual)``, which advances
one RL control period (default 20 ms = 50 Hz) with the residual action held
constant. With ``residual=None`` it is the pure classical baseline.

The controller only knows the *nominal* workpiece geometry. The *true*
workpiece (pose offset, contact stiffness, friction) is randomized at reset and
is never shown to the controller or the policy.

Active contact flange (``flange=True``)
---------------------------------------
A housing on the robot wrist carries a light tool head (0.3 kg) on a 25 mm slide driven by a
fast force actuator, like the compliant flanges used in industrial polishing cells. The arm
only positions the housing; the flange produces the contact force. Because the moving mass
is small, impacts and burrs cause much smaller force spikes than with a rigid tool.
* approach: the head is pushed against its outer end stop with a small preload;
* contact is detected when the stroke drops (head pushed in) or the wrist force rises;
* flange force = force command (PI loop on the wrist F/T force) + gravity compensation of the
  head - virtual damping on the stroke velocity;
* the arm slowly moves its set-point so that the head stays at mid-stroke (stroke regulation).

Foam pad (``tool="pad"``, the default)
--------------------------------------
A random-orbit sander with an 80 mm foam pad, the tool used for robotic sanding of curved
parts. The pad contact is a distributed foam model (``iiwa_polish/pad.py``). A flat pad on a
curved, possibly tilted part presses harder on one edge; the *tilt alignment* loop measures
the contact moment at the pad centre from the wrist F/T sensor and turns the tool until the
pressure is centred (moment -> rotation-rate admittance, limited to a few degrees). Material
removal is accumulated on a 2D grid on the part.

Ball tool contact model (``tool="ball"``, the earlier version)
---------------------------------------------------------------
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
from .pad import PadContact, PadSpec, RemovalMap, cross

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "polishing_scene.xml"
MODEL_PATH_FLANGE = MODEL_PATH.parent / "polishing_scene_flange.xml"
MODEL_PATHS = {("ball", False): MODEL_PATH, ("ball", True): MODEL_PATH_FLANGE,
               ("pad", False): MODEL_PATH.parent / "polishing_scene_pad.xml",
               ("pad", True): MODEL_PATH.parent / "polishing_scene_pad_flange.xml"}
TIP_RADIUS = 0.012      # ball tool: the controlled point is the ball centre
REMOVAL_DT = 0.005      # s, update period of the removal map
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
    # Two-stage approach (hand-tuned comparison controller): below `approach_slow_zone`
    # (distance above the nominal surface) the tool moves at `approach_slow_speed`.
    # approach_slow_zone = 0 disables it (constant approach speed, the default baseline).
    approach_slow_zone: float = 0.0    # m
    approach_slow_speed: float = 0.005 # m/s
    burr_height: float = 0.0       # m, 0 = no burr
    burr_position: float = 0.5     # where the burr sits along the sweep (0 = start, 1 = end)
    # pad tool only (the ball tool ignores them, which keeps its earlier results reproducible)
    tilt: float = 0.0              # rad, part tilted about world y (one side higher)
    pad_modulus: float = 40e3      # Pa, compression modulus of the foam (pad hardness / wear)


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
    tilt: tuple = (np.radians(-2.0), np.radians(2.0))
    pad_modulus: tuple = (20e3, 60e3)

    def sample(self, rng: np.random.Generator) -> TaskParams:
        u = lambda r: float(rng.uniform(*r))
        return TaskParams(radius=u(self.radius), offset_y=u(self.offset_y),
                          offset_z=u(self.offset_z),
                          contact_timeconst=10 ** u(self.log10_contact_timeconst),
                          contact_dampratio=u(self.contact_dampratio),
                          friction=u(self.friction), force_ref=u(self.force_ref),
                          force_noise=u(self.force_noise),
                          burr_height=u(self.burr_height) if rng.random() < self.burr_probability else 0.0,
                          burr_position=u(self.burr_position),
                          # drawn last so the earlier parameters of a seed stay the same
                          tilt=u(self.tilt), pad_modulus=u(self.pad_modulus))


@dataclass
class FlangeGains:
    preload: float = 2.0          # N, pushes the head against its end stop while approaching
    damping: float = 20.0         # Ns/m, virtual damping on the stroke velocity
    stroke_max: float = 0.025     # m, outer end stop
    stroke_target: float = 0.0125 # m, mid-stroke (the arm keeps the head here)
    stroke_gain: float = 3.0      # 1/s, arm set-point correction per metre of stroke error
    detect_stroke: float = 0.0005 # m, contact detected when the head is pushed in this far


@dataclass
class TiltGains:
    """Tilt alignment of the pad: rotate the tool in the direction of the contact moment."""
    enabled: bool = True
    gain: float = 0.5             # rad/s per Nm of contact moment at the pad centre
                                  # (scanned 0.25-4 on 20 parts: higher gains centre the pressure
                                  # faster but react more to burrs and raise the force error)
    limit: float = np.radians(4)  # rad, largest correction
    cutoff_hz: float = 20.0       # low-pass filter on the measured moment
    min_force: float = 0.5        # active above this share of the force reference


@dataclass
class ResidualConfig:
    """How a residual action a in [-1, 1]^4 changes the classical controller."""
    force_ff_frac: float = 0.5        # a0: extra force feed-forward, +/- frac * force_ref
    log2_k_normal: float = 1.0        # a1: normal stiffness scaled by 2**(a1 * this)
    log2_d_normal: float = 1.0        # a2: normal damping scaled by 2**(a2 * this)
    log2_approach_speed: float = 1.5  # a3: approach speed scaled by 2**(a3 * this), i.e. 0.35x .. 2.8x
    # With the flange, a1 and a2 act on the flange instead of the arm's normal impedance:
    #   a1: flange damping scaled by 2**(a1 * log2_k_normal)
    #   a2: stroke-regulation gain scaled by 2**(a2 * log2_d_normal)
    log2_tilt_gain: float = 2.0       # a4 (pad only): tilt-alignment gain scaled by 2**(a4 * this)


N_ACTIONS = 4        # ball tool
N_ACTIONS_PAD = 5    # pad tool: + tilt-alignment gain


class PolishingTask:
    def __init__(self, imp_gains: ImpedanceGains | None = None,
                 force_gains: ForceGains | None = None,
                 residual_cfg: ResidualConfig | None = None,
                 control_dt: float = 0.02, log: bool = True,
                 flange: bool = False, flange_gains: FlangeGains | None = None,
                 tool: str = "pad", tilt_gains: TiltGains | None = None,
                 pad_spec: PadSpec | None = None):
        if tool not in ("pad", "ball"):
            raise ValueError(f"unknown tool {tool!r}")
        self.flange = flange
        self.tool = tool
        self.pad = tool == "pad"
        self.fg = flange_gains or FlangeGains()
        self.tg = tilt_gains or TiltGains()
        self.m = mujoco.MjModel.from_xml_path(str(MODEL_PATHS[(tool, flange)]))
        self.d = mujoco.MjData(self.m)
        self.dt = self.m.opt.timestep
        self.substeps = int(round(control_dt / self.dt))
        # the arm controls the tip (rigid tool) or the mid-stroke tip position (flange)
        self.ctrl_site_name = "tcp_nominal" if flange else "tcp"
        self.ctrl = CartesianImpedanceController(self.m, imp_gains, site=self.ctrl_site_name)
        # extra distance of the tip beyond the controlled point while the head is fully extended
        self.ext = (self.fg.stroke_max - self.fg.stroke_target) if flange else 0.0
        self.fpi = NormalForcePI(force_gains, self.dt)
        self.res_cfg = residual_cfg or ResidualConfig()
        self.log_enabled = log

        # distance from the controlled point to the surface when touching
        self.tip_offset = 0.0 if self.pad else TIP_RADIUS
        mid = lambda t, n: mujoco.mj_name2id(self.m, t, n)
        self.wp_geom = mid(mujoco.mjtObj.mjOBJ_GEOM, "workpiece")
        self.burr_geom = mid(mujoco.mjtObj.mjOBJ_GEOM, "burr")
        self.tip_geom = mid(mujoco.mjtObj.mjOBJ_GEOM, "tool_tip")   # -1 for the pad
        self.ft_site = mid(mujoco.mjtObj.mjOBJ_SITE, "ft_site")
        self.tcp_site = mid(mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.ctrl_site = mid(mujoco.mjtObj.mjOBJ_SITE, self.ctrl_site_name)
        self.f_adr = self.m.sensor_adr[mid(mujoco.mjtObj.mjOBJ_SENSOR, "ft_force")]
        self.t_adr = self.m.sensor_adr[mid(mujoco.mjtObj.mjOBJ_SENSOR, "ft_torque")]
        self.ft_body = self.m.site_bodyid[self.ft_site]
        self.tool_body = self.m.site_bodyid[self.tcp_site]      # body that carries the pad
        self._jacp = np.zeros((3, self.m.nv))
        self._jacr = np.zeros((3, self.m.nv))
        self.pad_contact = PadContact(pad_spec) if self.pad else None
        self.n_actions = N_ACTIONS_PAD if self.pad else N_ACTIONS
        self.removal = None
        self.rng = np.random.default_rng(0)
        self.params = TaskParams()

    # ------------------------------------------------------------------ reset
    def reset(self, params: TaskParams | None = None, seed: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        p = self.params = params or TaskParams()
        R = p.radius
        self.nominal = CylinderSurface(WORKPIECE_X, 0.0, WORKPIECE_TOP_Z - R, R)
        L = p.sweep_length
        self.phi_start = -0.5 * L / R
        self.phi_end = 0.5 * L / R
        burr_phi = (p.burr_position - 0.5) * p.sweep_length / R
        # the tilt pivots about the top line of the part, so the polished strip stays at the
        # path plane (u = 0 on the removal map) and only one side of the part rises
        tilt = p.tilt if self.pad else 0.0
        self.true = CylinderSurface(WORKPIECE_X - R * np.sin(tilt), p.offset_y,
                                    WORKPIECE_TOP_Z + p.offset_z - R * np.cos(tilt), R,
                                    tilt=tilt, burr_phi=burr_phi, burr_height=p.burr_height)
        self._apply_workpiece(p)

        # initial joint configuration from IK: tip approach_height above the first path point
        # (with the flange the head starts fully extended, ext beyond the controlled point)
        n0 = self.nominal.normal(self.phi_start)
        p0 = self.nominal.point(self.phi_start) + (self.tip_offset + p.approach_height + self.ext) * n0
        R0 = self.nominal.tool_orientation(self.phi_start)
        mujoco.mj_resetData(self.m, self.d)
        q0 = self._ik(p0, R0)
        self.d.qpos[:7] = q0
        if self.flange:
            self.d.qpos[7] = self.fg.stroke_max
        self.d.qvel[:] = 0
        self.ctrl.q_posture = q0.copy()
        self.f_tare = self._tare()

        self.fpi.reset()
        self.phase = Phase.APPROACH
        self.t = 0.0
        self.t_phase = 0.0
        self.phi = self.phi_start
        self.s = 0.0                    # arc length travelled in the sweep
        self.normal_offset = p.approach_height + self.ext
        self.stroke = self.fg.stroke_max if self.flange else 0.0
        self.f_meas = 0.0
        self.f_filt = 0.0
        self.f_cmd = 0.0
        self.f_ref = 0.0
        self.f_normal_true = 0.0
        self.contact_time = None
        self.residual = np.zeros(self.n_actions)
        self.v_normal = 0.0
        self.m_tilt = np.zeros(2)       # filtered contact moment at the pad centre (tool frame)
        self.theta = np.zeros(2)        # tilt-alignment correction (rotation about tool x, y)
        self.cop = np.zeros(2)          # true centre of pressure on the pad (tool frame)
        if self.pad:
            # removal grid: the sweep plus the pad radius on both sides
            s0 = R * self.phi_start - self.pad_contact.spec.radius - 0.01
            s1 = R * self.phi_end + self.pad_contact.spec.radius + 0.01
            self.removal = RemovalMap(self.true, s0, s1, self.pad_contact.spec,
                                      p.force_ref, p.sweep_speed) if self.log_enabled else None
            self._next_removal = 0.0
        self.period = {}
        self.logs = {k: [] for k in ("t", "phase", "f_meas", "f_filt", "f_ref", "f_cmd",
                                     "f_true", "dist_true", "lateral_err", "path_err",
                                     "k_normal", "d_normal", "residual", "tau", "stroke",
                                     "phi_true", "arc_true", "m_tilt", "theta", "cop")}
        mujoco.mj_forward(self.m, self.d)
        return self

    def _apply_workpiece(self, p: TaskParams):
        m, g, tip = self.m, self.wp_geom, self.tip_geom
        # cylinder geom: its z axis onto the (possibly tilted) part axis, a rotation about y
        beta = np.pi / 2 + self.true.tilt
        m.geom_quat[g] = [np.cos(beta / 2), 0.0, np.sin(beta / 2), 0.0]
        m.geom_quat[self.burr_geom] = m.geom_quat[g]
        m.geom_size[g, 0] = p.radius
        m.geom_size[g, 1] = HALF_LENGTH
        m.geom_rbound[g] = np.hypot(p.radius, HALF_LENGTH)
        if hasattr(m, "geom_aabb"):
            m.geom_aabb[g] = [0, 0, 0, p.radius, p.radius, HALF_LENGTH]
        m.geom_pos[g] = [self.true.center_x, self.true.center_y, self.true.center_z]
        for gid in (g, tip, self.burr_geom):
            if gid >= 0:
                m.geom_solref[gid] = [p.contact_timeconst, p.contact_dampratio]
        # burr: capsule along the cylinder axis, protruding burr_height above the surface
        b = self.burr_geom
        if p.burr_height > 0:
            r_b = m.geom_size[b, 0]
            phi_b = (p.burr_position - 0.5) * p.sweep_length / p.radius
            c = self.true.point(phi_b) + (p.burr_height - r_b) * self.true.normal(phi_b)
            m.geom_pos[b] = c
            m.geom_contype[b] = m.geom_conaffinity[b] = 0 if self.pad else 2
            m.geom_rgba[b, 3] = 1.0
        else:
            m.geom_pos[b] = [WORKPIECE_X, 0.0, WORKPIECE_TOP_Z - 0.01]  # hidden inside the part
            m.geom_contype[b] = m.geom_conaffinity[b] = 0
            m.geom_rgba[b, 3] = 0.0
        if self.pad:   # the pad contact is computed by iiwa_polish.pad: part geoms are visual only
            m.geom_contype[g] = m.geom_conaffinity[g] = 0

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
            err = np.concatenate([p_des - d.site_xpos[self.ctrl_site],
                                  rotation_error(R_des, d.site_xmat[self.ctrl_site].reshape(3, 3))])
            if np.linalg.norm(err) < 1e-8:
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, self.ctrl_site)
            J = np.vstack([jacp[:, :7], jacr[:, :7]])
            q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err), lo, hi)
        if np.linalg.norm(err) > 1e-4:
            raise RuntimeError(f"IK did not converge (error {np.linalg.norm(err):.2e})")
        return q

    def _tare(self):
        """F/T reading at rest in free air, in the world frame: the weight of everything below
        the sensor. (Taring is done at rest on a real cell; evaluating it in a single
        mj_forward call would include the flange head settling against its end stop.)"""
        body = self.m.site_bodyid[self.ft_site]
        mujoco.mj_forward(self.m, self.d)
        if self.flange:                     # head held against its end stop with the preload
            self.d.ctrl[7] = self.d.act[0] = self.d.qfrc_bias[7] + self.fg.preload
        return -self.m.body_subtreemass[body] * self.m.opt.gravity

    def _tare_torque(self):
        """Static torque of the tool weight at the sensor (world frame). It depends on the tool
        orientation, so it is recomputed every step from the known tool mass and centre of
        mass, as a real cell does from its load data."""
        r = self.d.subtree_com[self.ft_body] - self.d.site_xpos[self.ft_site]
        return -cross(r, self.m.body_subtreemass[self.ft_body] * self.m.opt.gravity)

    def _ft_world(self):
        Rs = self.d.site_xmat[self.ft_site].reshape(3, 3)
        return Rs @ self.d.sensordata[self.f_adr:self.f_adr + 3]

    def _ft_torque_world(self):
        Rs = self.d.site_xmat[self.ft_site].reshape(3, 3)
        return Rs @ self.d.sensordata[self.t_adr:self.t_adr + 3]

    def _measured_pad_moment(self, f_world: np.ndarray) -> np.ndarray:
        """Contact moment about the pad centre from the wrist F/T sensor, in the tool frame
        (x, y components). f_world: tared sensor force (= minus the contact force)."""
        d = self.d
        t_world = self._ft_torque_world() - self._tare_torque()
        F_c = -f_world
        c = d.site_xpos[self.tcp_site]
        M_c = -t_world - cross(c - d.site_xpos[self.ft_site], F_c)
        Rt = d.site_xmat[self.tcp_site].reshape(3, 3)
        return (Rt.T @ M_c)[:2]

    def _pad_wrench(self):
        """Foam contact on the pad, applied to the tool body as an external wrench."""
        d, p = self.d, self.params
        mujoco.mj_jacSite(self.m, d, self._jacp, self._jacr, self.tcp_site)
        c = d.site_xpos[self.tcp_site].copy()
        Rt = d.site_xmat[self.tcp_site].reshape(3, 3)
        F, M_c, fn = self.pad_contact.compute(self.true, c, Rt, self._jacp @ d.qvel,
                                              self._jacr @ d.qvel, p.pad_modulus, p.friction)
        d.xfrc_applied[self.tool_body, :3] = F
        d.xfrc_applied[self.tool_body, 3:] = M_c + cross(c - d.xipos[self.tool_body], F)
        self.f_normal_true = fn
        if fn > 1e-9:   # true centre of pressure in the tool frame
            r = self.pad_contact.local
            self.cop = (self.pad_contact.f_point @ r) / fn
        else:
            self.cop = np.zeros(2)
        if self.removal is not None and self.t >= self._next_removal:
            if fn > 0:
                self.removal.accumulate(c, Rt, p.pad_modulus, REMOVAL_DT)
            self._next_removal += REMOVAL_DT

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
        self.residual = np.zeros(self.n_actions) if residual is None else np.clip(residual, -1, 1)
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
        # peak true force in ANY phase: the impact at first contact happens a few ms before
        # the controller detects contact, i.e. still in the approach phase
        pr["f_true_max"] = max(pr["f_true_max"], self.f_normal_true)
        if self.phase in (Phase.CONTACT, Phase.SWEEP):
            pr["contact_steps"] += 1
            pr["f_true_sq_err"] += ((self.f_normal_true - self.f_ref) / self.params.force_ref) ** 2
            if self.phase == Phase.SWEEP and self.f_normal_true < 0.5:
                pr["loss_steps"] += 1

    def _sim_step(self):
        m, d, p = self.m, self.d, self.params
        mujoco.mj_step1(m, d)
        if self.pad:
            self._pad_wrench()
        else:
            d.qfrc_applied[:] = self._friction_torques()

        # --- measured normal force from the wrist F/T sensor (tared, noisy)
        n_nom = self.nominal.normal(self.phi)
        f_world = self._ft_world() - self.f_tare
        self.f_meas = float(-n_nom @ f_world) + self.rng.normal(0.0, p.force_noise)
        self.f_filt = self.fpi.filter(self.f_meas)
        if self.pad:   # contact moment at the pad centre (noise: sensor force noise x 5 mm)
            m_meas = self._measured_pad_moment(f_world) + self.rng.normal(0.0, 0.005 * p.force_noise, 2)
            alpha = 1.0 - np.exp(-2 * np.pi * self.tg.cutoff_hz * self.dt)
            self.m_tilt += alpha * (m_meas - self.m_tilt)

        # --- residual action (zero = pure classical controller)
        a = self.residual
        rc = self.res_cfg
        fg = self.fg
        if self.flange:     # a1/a2 act on the flange; the arm keeps its normal impedance
            k_n, d_n = self.ctrl.g.k_normal, self.ctrl.g.d_normal
            d_flange = fg.damping * 2 ** (a[1] * rc.log2_k_normal)
            k_stroke = fg.stroke_gain * 2 ** (a[2] * rc.log2_d_normal)
            self.stroke, stroke_vel = float(d.qpos[7]), float(d.qvel[7])
        else:
            k_n = self.ctrl.g.k_normal * 2 ** (a[1] * rc.log2_k_normal)
            d_n = self.ctrl.g.d_normal * 2 ** (a[2] * rc.log2_d_normal)
        f_res = a[0] * rc.force_ff_frac * p.force_ref

        # --- phase logic / reference generation
        f_ref = 0.0
        f_cmd = 0.0
        v_d = np.zeros(3)
        if self.phase == Phase.APPROACH:
            slow = p.approach_slow_zone > 0 and self.normal_offset <= p.approach_slow_zone
            v_base = p.approach_slow_speed if slow else p.approach_speed
            v_app = v_base * 2 ** (a[3] * rc.log2_approach_speed)
            self.normal_offset -= v_app * self.dt
            v_d = -v_app * n_nom
            pushed_in = self.flange and self.stroke < fg.stroke_max - fg.detect_stroke
            if (self.f_filt > 1.0 or pushed_in) and self.t > 0.1:      # contact detected
                self.phase, self.t_phase = Phase.CONTACT, 0.0
                self.contact_time = self.t
            elif self.normal_offset - self.ext < -0.02:          # missed the surface: stop
                self.phase = Phase.DONE
        if self.phase in (Phase.CONTACT, Phase.SWEEP):
            ramp = min(1.0, self.t_phase / 0.3) if self.phase == Phase.CONTACT else 1.0
            f_start = fg.preload if self.flange else 0.0       # the flange already pushes the preload
            f_ref = f_start + ramp * (p.force_ref - f_start)
            f_cmd = self.fpi.compute(f_ref, self.f_filt) + f_res
            if self.flange:   # stroke regulation: the arm follows the head back to mid-stroke
                self.normal_offset += k_stroke * (fg.stroke_target - self.stroke) * self.dt
            if self.pad and self.tg.enabled and self.f_filt > self.tg.min_force * p.force_ref:
                # tilt alignment: turn the tool towards the contact moment (centres the pressure)
                k_tilt = self.tg.gain * 2 ** (a[4] * rc.log2_tilt_gain)
                self.theta = np.clip(self.theta + k_tilt * self.m_tilt * self.dt,
                                     -self.tg.limit, self.tg.limit)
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
        R_d = self.nominal.tool_orientation(self.phi)
        if self.pad and self.theta.any():
            R_d = R_d @ _rot_xy(self.theta)
        target = ImpedanceTarget(
            p=self.nominal.point(self.phi) + (self.tip_offset + self.normal_offset) * n_nom,
            R=R_d, v=v_d, n=n_nom,
            f_normal=max(0.0, f_cmd), k_normal=k_n, d_normal=d_n)
        d.ctrl[:7] = self.ctrl.compute(d, target)
        if self.flange:
            if self.phase == Phase.APPROACH or self.contact_time is None:
                f_flange = fg.preload
            else:
                f_flange = max(0.0, f_cmd) - d_flange * stroke_vel
            d.ctrl[7] = d.qfrc_bias[7] + f_flange
        self.v_normal = float(n_nom @ (self.ctrl.jacp[:, :7] @ d.qvel[:7]))
        mujoco.mj_step2(m, d)

        if not self.pad:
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
        lg["dist_true"].append(self.true.signed_distance(tcp) - self.tip_offset)
        lg["lateral_err"].append(tcp[0] - WORKPIECE_X)        # path lies in the plane x = WORKPIECE_X
        lg["path_err"].append(self.true.radius * (phi_true - self.phi))  # along-path error
        lg["k_normal"].append(k_n)
        lg["d_normal"].append(d_n)
        lg["residual"].append(self.residual.copy())
        lg["tau"].append(self.d.ctrl[:7].copy())
        lg["stroke"].append(self.stroke)
        lg["phi_true"].append(phi_true)
        lg["arc_true"].append(self.true.radius * phi_true)   # position along the surface [m]
        lg["m_tilt"].append(self.m_tilt.copy())
        lg["theta"].append(self.theta.copy())
        lg["cop"].append(self.cop.copy())

    def log_arrays(self) -> dict:
        out = {k: np.asarray(v) for k, v in self.logs.items()}
        if self.removal is not None:
            out["removal_map"] = self.removal.depth.copy()
            out["removal_s"] = self.removal.s.copy()
            out["removal_u"] = self.removal.u.copy()
            out["removal_s_range"] = np.array([self.true.radius * self.phi_start,
                                               self.true.radius * self.phi_end])
            out["removal_burr_s"] = np.array(self.true.radius * self.true.burr_phi
                                             if self.true.burr_height > 0 else np.nan)
        return out

    def run_baseline(self, params: TaskParams | None = None, seed: int | None = None,
                     max_time: float = 15.0) -> dict:
        self.reset(params, seed)
        while not self.control_step(None) and self.t < max_time:
            pass
        return self.log_arrays()


def _rot_xy(theta: np.ndarray) -> np.ndarray:
    """Rotation by theta[0] about x followed by theta[1] about y (small tilt corrections)."""
    cx, sx = np.cos(theta[0]), np.sin(theta[0])
    cy, sy = np.cos(theta[1]), np.sin(theta[1])
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    return Rx @ Ry
