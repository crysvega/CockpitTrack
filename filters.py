"""Smoothing, deadzone, gain and recenter for 6DoF head pose."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

AXES = ("x", "y", "z", "yaw", "pitch", "roll")
ROTATION_AXES = ("yaw", "pitch", "roll")


def _alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-6))
    return 1.0 / (1.0 + tau / max(dt, 1e-6))


class OneEuroFilter:
    """One Euro filter (Casiez, Roussel, Vogel) for one scalar signal."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.02, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: float | None = None
        self._dx_prev = 0.0
        self._t_prev: float | None = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None

    def __call__(self, value: float, timestamp: float) -> float:
        value = float(value)
        if self._x_prev is None or self._t_prev is None:
            self._x_prev = value
            self._t_prev = timestamp
            self._dx_prev = 0.0
            return value
        dt = timestamp - self._t_prev
        if dt <= 0.0:
            dt = 1e-3
        dx = (value - self._x_prev) / dt
        a_d = _alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = _alpha(cutoff, dt)
        x_hat = a * value + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = timestamp
        return x_hat


def smoothing_to_cutoff(smoothing: float) -> float:
    """Map a 0..100 smoothing slider to the One Euro min cutoff.

    0 is responsive, 100 is very smooth.
    """
    s = min(100.0, max(0.0, float(smoothing)))
    return 3.0 * (0.12 / 3.0) ** (s / 100.0)


def _soft_deadzone(value: float, deadzone: float) -> float:
    if deadzone <= 0.0:
        return value
    magnitude = abs(value)
    if magnitude <= deadzone:
        return 0.0
    return math.copysign(magnitude - deadzone, value)


def _wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0



def rotation_x(tilt_deg: float) -> np.ndarray:
    """Rotation about the camera X axis, in degrees."""
    angle = math.radians(float(tilt_deg))
    c = math.cos(angle)
    s = math.sin(angle)
    return np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, -s],
            [0.0, s, c],
        ],
        dtype=np.float64,
    )


def compensate_camera_tilt(rotation: np.ndarray, tilt_deg: float) -> np.ndarray:
    """Level a head rotation measured by a camera tilted about X.

    Premultiplies R_x(tilt_deg) @ rotation.

    Positive tilt is for a camera mounted above the monitor and angled down
    toward the user. Negative tilt is for a camera mounted below the monitor
    and angled up. Apply this before rotation_matrix_to_euler and before the
    relative recenter, so a pure head yaw does not leak into roll.
    """
    r = np.asarray(rotation, dtype=np.float64)
    if abs(float(tilt_deg)) < 1e-12:
        return np.array(r, dtype=np.float64, copy=True)
    return rotation_x(tilt_deg) @ r


def rotation_matrix_to_euler(rotation: np.ndarray) -> tuple[float, float, float]:
    """Return yaw, pitch, roll in degrees from a 3x3 rotation matrix."""
    r = np.asarray(rotation, dtype=np.float64)
    norms = np.linalg.norm(r, axis=0)
    norms[norms < 1e-9] = 1.0
    r = r / norms

    sy = math.sqrt(r[0, 0] ** 2 + r[1, 0] ** 2)
    if sy > 1e-6:
        pitch = math.atan2(r[2, 1], r[2, 2])
        yaw = math.atan2(-r[2, 0], sy)
        roll = math.atan2(r[1, 0], r[0, 0])
    else:
        pitch = math.atan2(-r[1, 2], r[1, 1])
        yaw = math.atan2(-r[2, 0], sy)
        roll = 0.0
    # Convencion OpenTrack / DCS: mirar arriba = +pitch, mirar derecha = +yaw (izquierda = -yaw)
    return -math.degrees(yaw), -math.degrees(pitch), math.degrees(roll)


@dataclass
class PoseFilter:
    smoothing: float = 25.0
    deadzone_deg: float = 0.35
    deadzone_cm: float = 0.12
    gain: dict = field(default_factory=lambda: {axis: 1.0 for axis in AXES})
    invert: dict = field(default_factory=lambda: {axis: False for axis in AXES})
    camera_tilt_deg: float = 0.0
    _filters: dict = field(default_factory=dict, init=False, repr=False)
    _center: dict | None = field(default=None, init=False, repr=False)
    _center_rotation: np.ndarray | None = field(default=None, init=False, repr=False)
    _pending_center: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self._rebuild()

    def _rebuild(self) -> None:
        cutoff = smoothing_to_cutoff(self.smoothing)
        self._filters = {
            axis: OneEuroFilter(min_cutoff=cutoff, beta=0.06 if axis in ROTATION_AXES else 0.08)
            for axis in AXES
        }

    def set_smoothing(self, smoothing: float) -> None:
        self.smoothing = float(smoothing)
        self._rebuild()

    def request_recenter(self) -> None:
        self._pending_center = True

    def clear_center(self) -> None:
        self._center = None
        self._center_rotation = None
        self._pending_center = False

    @property
    def centered(self) -> bool:
        return self._center is not None

    def reset_filters(self) -> None:
        for filt in self._filters.values():
            filt.reset()

    def apply(self, raw: dict, timestamp: float, rotation: np.ndarray | None = None) -> dict:
        raw = dict(raw)
        leveled = None
        if rotation is not None:
            # Level the camera frame before Euler extraction and before recenter.
            leveled = compensate_camera_tilt(rotation, self.camera_tilt_deg)
            yaw, pitch, roll = rotation_matrix_to_euler(leveled)
            raw["yaw"] = yaw
            raw["pitch"] = pitch
            raw["roll"] = roll

        filtered = {axis: self._filters[axis](float(raw[axis]), timestamp) for axis in AXES}

        if self._pending_center:
            self._center = dict(filtered)
            # Store the raw camera rotation so a live tilt change re-levels the center too.
            self._center_rotation = None if rotation is None else np.array(rotation, dtype=np.float64, copy=True)
            self._pending_center = False

        relative = dict(filtered)
        if self._center is not None:
            for axis in ("x", "y", "z"):
                relative[axis] = filtered[axis] - self._center[axis]
            if leveled is not None and self._center_rotation is not None:
                leveled_center = compensate_camera_tilt(self._center_rotation, self.camera_tilt_deg)
                rel_r = leveled_center.T @ leveled
                yaw, pitch, roll = rotation_matrix_to_euler(rel_r)
                relative["yaw"] = yaw
                relative["pitch"] = pitch
                relative["roll"] = roll
            else:
                for axis in ROTATION_AXES:
                    relative[axis] = _wrap_deg(filtered[axis] - self._center[axis])

        out = {}
        for axis in AXES:
            deadzone = self.deadzone_deg if axis in ROTATION_AXES else self.deadzone_cm
            value = _soft_deadzone(relative[axis], deadzone)
            value *= float(self.gain.get(axis, 1.0))
            if self.invert.get(axis, False):
                value = -value
            out[axis] = value
        return out
