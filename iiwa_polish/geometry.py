"""Workpiece surface geometry: a cylinder segment with its axis (nominally) along world x.

The robot sweeps the tool sideways (along world y) over the curved surface,
which keeps the arm in a comfortable posture (mostly joint 1 moves).
The surface is parametrized by the angle ``phi`` measured from the top of the
cylinder (phi = 0 is the highest point, phi > 0 moves towards +y).

The *true* part may be tilted: its axis is rotated by ``tilt`` about world y (one side of the
part sits higher than the other), and it may carry a burr: a raised ridge along the axis at
angle ``burr_phi`` with a Gaussian cross-section. Both are unknown to the controller.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CylinderSurface:
    center_x: float   # position of the path plane along the cylinder axis
    center_y: float
    center_z: float
    radius: float
    tilt: float = 0.0          # rad, rotation of the axis about world y
    burr_phi: float = 0.0      # rad, where the burr ridge sits
    burr_height: float = 0.0   # m, 0 = no burr
    burr_sigma: float = 0.0015 # m, width (std) of the ridge cross-section

    def __post_init__(self):
        c, s = np.cos(self.tilt), np.sin(self.tilt)
        self._Ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        self._c = np.array([self.center_x, self.center_y, self.center_z], dtype=float)
        self.axis = self._Ry @ np.array([1.0, 0.0, 0.0])

    # ---------------------------------------------------------------- scalar API
    def point(self, phi: float) -> np.ndarray:
        return self._c + self._Ry @ np.array([0.0, self.radius * np.sin(phi),
                                              self.radius * np.cos(phi)])

    def normal(self, phi: float) -> np.ndarray:
        """Outward unit normal."""
        return self._Ry @ np.array([0.0, np.sin(phi), np.cos(phi)])

    def tangent(self, phi: float) -> np.ndarray:
        """Unit tangent in the direction of increasing phi (towards +y)."""
        return self._Ry @ np.array([0.0, np.cos(phi), -np.sin(phi)])

    def project(self, p: np.ndarray) -> float:
        """Angle of the surface point closest to p."""
        q = self.local(p)
        return float(np.arctan2(q[1], q[2]))

    def signed_distance(self, p: np.ndarray) -> float:
        """Distance of p from the cylinder surface (>0 outside), burr not included."""
        q = self.local(p)
        return float(np.hypot(q[1], q[2]) - self.radius)

    def tool_orientation(self, phi: float) -> np.ndarray:
        """Desired tool rotation matrix: tool z axis points into the surface (-normal),
        tool x axis is minus the cylinder axis."""
        z = -self.normal(phi)
        x = -self.axis
        y = np.cross(z, x)
        return np.column_stack([x, y, z])

    # ---------------------------------------------------------------- vectorized API
    def local(self, P: np.ndarray) -> np.ndarray:
        """Coordinates in the cylinder frame (x along the axis). P: (..., 3)."""
        return (np.asarray(P) - self._c) @ self._Ry

    def contact_distance(self, P: np.ndarray, smooth: float = 0.0):
        """Signed distance of points P (N, 3) from the surface *including the burr*, and the
        outward normals (N, 3). ``smooth`` is the size of the surface patch a point stands for:
        the burr profile is averaged over it, so a coarse grid of points sees the right burr
        volume instead of hitting or missing a ridge narrower than the grid spacing."""
        q = self.local(P)
        rho = np.hypot(q[:, 1], q[:, 2])
        dist = rho - self.radius
        if self.burr_height > 0:
            phi = np.arctan2(q[:, 1], q[:, 2])
            sig = np.hypot(self.burr_sigma, smooth / np.sqrt(12.0))
            u = self.radius * (phi - self.burr_phi)
            dist = dist - self.burr_height * self.burr_sigma / sig * np.exp(-0.5 * (u / sig) ** 2)
        n_loc = np.column_stack([np.zeros_like(rho), q[:, 1] / rho, q[:, 2] / rho])
        return dist, n_loc @ self._Ry.T
