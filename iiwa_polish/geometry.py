"""Workpiece surface geometry: a cylinder segment with its axis along world x.

The robot sweeps the tool sideways (along world y) over the curved surface,
which keeps the arm in a comfortable posture (mostly joint 1 moves).
The surface is parametrized by the angle ``phi`` measured from the top of the
cylinder (phi = 0 is the highest point, phi > 0 moves towards +y).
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

    def point(self, phi: float) -> np.ndarray:
        return np.array([self.center_x, self.center_y + self.radius * np.sin(phi),
                         self.center_z + self.radius * np.cos(phi)])

    def normal(self, phi: float) -> np.ndarray:
        """Outward unit normal."""
        return np.array([0.0, np.sin(phi), np.cos(phi)])

    def tangent(self, phi: float) -> np.ndarray:
        """Unit tangent in the direction of increasing phi (towards +y)."""
        return np.array([0.0, np.cos(phi), -np.sin(phi)])

    def project(self, p: np.ndarray) -> float:
        """Angle of the surface point closest to p (in the y-z plane)."""
        return float(np.arctan2(p[1] - self.center_y, p[2] - self.center_z))

    def signed_distance(self, p: np.ndarray) -> float:
        """Distance of p from the surface in the y-z plane (>0 outside)."""
        return float(np.hypot(p[1] - self.center_y, p[2] - self.center_z) - self.radius)

    def tool_orientation(self, phi: float) -> np.ndarray:
        """Desired tool rotation matrix: tool z axis points into the surface (-normal),
        tool x axis is -world x (along the cylinder axis)."""
        z = -self.normal(phi)
        x = np.array([-1.0, 0.0, 0.0])
        y = np.cross(z, x)
        return np.column_stack([x, y, z])
