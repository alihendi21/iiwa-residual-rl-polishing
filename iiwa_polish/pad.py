"""Foam polishing pad: distributed contact model and material-removal map.

The pad is an 80 mm disc of soft foam on a random-orbit sander (the tool used for robotic
sanding and polishing of curved parts). MuJoCo's rigid-contact solver is not used for it.
Instead the foam is modelled as a bed of independent springs (a *Winkler foundation*), which
is the standard model for compliant polishing pads:

* the pad face is covered by ``n`` points of equal area ``a`` (polar grid);
* a point that is pushed into the part by ``delta`` (measured along the surface normal)
  carries the force ``f = a * (E / h) * (delta + tau_d * d delta/dt)``, never pulling;
  ``E`` is the foam's compression modulus, ``h`` its thickness, ``tau_d`` its damping time;
* sliding friction acts at every point (regularized Coulomb, as for the ball tool);
* the sum of all point forces and their moments is applied to the tool body as an external
  wrench, so the wrist F/T sensor measures it exactly like a real sensor would.

Because the pad is flat and the part is curved, only part of the pad touches on tight
curves, and a pad that is tilted relative to the surface presses harder on one edge. Both
effects come out of the model by themselves.

Material removal (Preston's law) is accumulated on a 2 mm grid on the part surface:
removal rate = k_p * p * v_rel. With a random-orbit sander the relative speed is set by the
orbit and is almost constant, so the removal depth at a point is proportional to the
integral of the local pressure over time. The pressure field is evaluated with the same
foam model directly at the grid points.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import CylinderSurface

FRICTION_V_SLIP = 0.002   # m/s, regularization velocity of the Coulomb friction


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cross product of 3-vectors or (n, 3) arrays (np.cross has a large per-call overhead,
    and this runs a few times per 1 ms simulation step)."""
    a0, a1, a2 = a[..., 0], a[..., 1], a[..., 2]
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    return np.stack([a1 * b2 - a2 * b1, a2 * b0 - a0 * b2, a0 * b1 - a1 * b0], axis=-1)


@dataclass
class PadSpec:
    radius: float = 0.04       # m, 80 mm pad
    thickness: float = 0.01    # m, foam thickness h
    n_rings: int = 5           # polar grid: 6 * n_rings**2 points of equal area
    damping_time: float = 0.003  # s, foam damping time constant tau_d


def pad_points(spec: PadSpec) -> np.ndarray:
    """Equal-area polar grid on the pad face, (n, 2) in the tool x-y plane."""
    pts = []
    R, nr = spec.radius, spec.n_rings
    for j in range(1, nr + 1):
        r_in, r_out = R * (j - 1) / nr, R * j / nr
        r = np.sqrt(0.5 * (r_in ** 2 + r_out ** 2))     # area centroid radius of the ring
        n = 6 * (2 * j - 1)                              # ring area grows like 2j - 1
        ang = (np.arange(n) + 0.5 * (j % 2)) * 2 * np.pi / n
        pts.append(np.column_stack([r * np.cos(ang), r * np.sin(ang)]))
    return np.vstack(pts)


class PadContact:
    """Computes the foam contact wrench on the pad at every simulation step."""

    def __init__(self, spec: PadSpec | None = None):
        self.spec = spec or PadSpec()
        self.local = pad_points(self.spec)
        self.n = len(self.local)
        self.area = np.pi * self.spec.radius ** 2 / self.n
        self.patch = np.sqrt(self.area)          # side of the square patch a point stands for
        self.f_point = np.zeros(self.n)

    def compute(self, surf: CylinderSurface, c: np.ndarray, R: np.ndarray, v: np.ndarray,
                w: np.ndarray, modulus: float, friction: float):
        """Contact wrench on the pad.

        c, R: pad face centre and tool rotation matrix (world); v, w: linear velocity of c and
        angular velocity of the tool (world). Returns (force (3,), moment about c (3,),
        normal force sum [N]). The per-point normal forces are kept in ``self.f_point``.
        """
        s = self.spec
        if surf.signed_distance(c) > s.radius + 0.005:  # far away (approach): no contact possible
            self.f_point[:] = 0.0
            return np.zeros(3), np.zeros(3), 0.0
        r = self.local @ R[:, :2].T                    # (n, 3) offsets from the pad centre
        P = c + r
        dist, nrm = surf.contact_distance(P, smooth=self.patch)
        inside = dist < 0.0
        if not inside.any():
            self.f_point[:] = 0.0
            return np.zeros(3), np.zeros(3), 0.0
        k = modulus * self.area / s.thickness           # N/m per point
        vp = v + cross(w, r)
        ddot = -np.einsum("ij,ij->i", nrm, vp)          # compression rate
        fn = np.where(inside, k * (-dist + s.damping_time * ddot), 0.0)
        fn = np.maximum(fn, 0.0)
        vt = vp - nrm * np.einsum("ij,ij->i", nrm, vp)[:, None]
        sp = np.linalg.norm(vt, axis=1)
        ft = -(friction * fn * np.tanh(sp / FRICTION_V_SLIP) / (sp + 1e-12))[:, None] * vt
        Fi = fn[:, None] * nrm + ft
        self.f_point = fn
        return Fi.sum(axis=0), cross(r, Fi).sum(axis=0), float(fn.sum())


class RemovalMap:
    """Material removal on a grid over the part surface (Preston's law).

    Grid coordinates: ``s`` = arc length along the sweep on the true surface, ``u`` = position
    across the sweep (along the cylinder axis, measured from the path plane). A point of the
    part that the pad passes over at speed v collects (line load at its u) / v. Values are
    normalized by the pass in which the nominal force is spread evenly over the pad width
    2R:  depth_nominal = (F_ref / 2R) / v, so 1.0 = nominal removal.
    """

    def __init__(self, surf: CylinderSurface, s_lo: float, s_hi: float, spec: PadSpec,
                 force_ref: float, sweep_speed: float, cell: float = 0.002, u_half: float = 0.044):
        self.surf, self.spec, self.cell = surf, spec, cell
        self.s = np.arange(s_lo, s_hi + cell / 2, cell)
        self.u = np.arange(-u_half, u_half + cell / 2, cell)
        S, U = np.meshgrid(self.s, self.u, indexing="ij")
        phi = S / surf.radius
        rho = surf.radius
        q = np.stack([U, rho * np.sin(phi), rho * np.cos(phi)], axis=-1)    # cylinder frame
        self.P = q @ surf._Ry.T + surf._c                                   # world points
        self.depth = np.zeros(S.shape)
        self.norm = force_ref / (2 * spec.radius) / sweep_speed

    def accumulate(self, c: np.ndarray, R: np.ndarray, modulus: float, dt: float):
        """Add the removal of the pad at pose (c, R) during dt."""
        s_c = self.surf.radius * self.surf.project(c)
        i0 = max(0, int(np.floor((s_c - self.spec.radius - self.s[0]) / self.cell)) - 1)
        i1 = min(len(self.s), int(np.ceil((s_c + self.spec.radius - self.s[0]) / self.cell)) + 2)
        if i1 <= i0:
            return
        P = self.P[i0:i1].reshape(-1, 3)
        z = R[:, 2]
        Q = P - np.outer((P - c) @ z, z)          # pad-face point above each grid point
        inside = np.sum((Q - c) ** 2, axis=1) <= self.spec.radius ** 2
        if not inside.any():
            return
        dist, _ = self.surf.contact_distance(Q[inside], smooth=self.cell)
        p = modulus / self.spec.thickness * np.maximum(0.0, -dist)
        blk = self.depth[i0:i1].reshape(-1)
        blk[np.flatnonzero(inside)] += p * dt / self.norm
        self.depth[i0:i1] = blk.reshape(i1 - i0, -1)
