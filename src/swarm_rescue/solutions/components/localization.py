"""Pose estimate for GNSS/compass-denied zones (odometry dead reckoning).

The engine disables the GPS *and* the compass inside a ``NO_GPS_ZONE``. Until
now a missing fix was read as a missing sensor: ``Motion.command`` braked and
the drone stayed parked for the rest of the round, which on the semifinal maps
means giving up ~28-48% of the wall length the map score is built from.

The odometer keeps working there and gives, for every physics step:

    dist_travel  displacement length, px per step, sigma = 0.2 px
    alpha        travel direction relative to the *previous* body frame, sigma = 8 deg
    theta        heading change of this step, sigma = 1 deg

so a pose can be integrated:

    psi_t     = heading_{t-1} + alpha_t
    p_t       = p_{t-1} + dist_t * [cos psi_t, sin psi_t]
    heading_t = heading_{t-1} + theta_t

Design rules:

* While a fix exists this class is a pass-through, returning the measured
  values untouched, so behaviour on GPS maps is bit-for-bit unchanged.
* The first odometer sample of an episode is garbage (``alpha`` is measured
  against a ``prev_angle`` initialised to the current angle), so the very first
  step after a fix is never integrated.
* Integration only starts once the fix disappears; every re-acquisition records
  the residual ``|estimate - fix|`` so drift is *measured* instead of assumed.

Nothing here reads ground truth: only ``measured_gps_position()``,
``measured_compass_angle()`` and ``odometer_values()``.
"""
import math

import numpy as np

from swarm_rescue.solutions.experiment_mapping import wrap


class PoseEstimator:
    """Anchored odometry integration, used only where a fix is unavailable."""

    def __init__(self, parameters=None):
        self.p = parameters
        self.position = None
        self.heading = None
        self.velocity = None
        self.coasting = False
        self.coast_steps = 0
        self.coast_total = 0
        self.fixes = 0
        self.recoveries = 0
        self.odometry_steps = 0
        self.path_length = 0.0
        self.residual = None
        self.max_residual = 0.0
        self.rejected_steps = 0
        self._prev_fix = None

    # ------------------------------------------------------------------ utils
    def _step_clip(self):
        return float(getattr(self.p, 'odometry_step_clip', 12.0))

    @staticmethod
    def _finite(values, size):
        if values is None:
            return None
        array = np.asarray(values, dtype=float)
        if array.shape != (size,) or not np.all(np.isfinite(array)):
            return None
        return array

    def _heading_from_motion(self, position, odo):
        """Recover attitude from two consecutive fixes plus ``alpha``.

        Only used when the compass dies while the GPS still answers: the travel
        direction of the step is observable, and ``alpha`` is the offset between
        that direction and the previous body frame.
        """
        if self._prev_fix is None or odo is None:
            return None
        delta = position - self._prev_fix
        if float(np.linalg.norm(delta)) < 1e-6:
            return None
        return wrap(math.atan2(delta[1], delta[0]) - float(odo[1]))

    # ----------------------------------------------------------------- update
    def resolve(self, position, heading, velocity, odometer):
        """Return the pose the controller should use for this step."""
        odo = self._finite(odometer, 3)
        fix = self._finite(position, 2)
        heading = None if heading is None or not math.isfinite(float(heading)) else float(heading)

        if fix is not None:
            self._anchor(fix, heading, velocity, odo)
            return (None if self.position is None else self.position.copy(),
                    self.heading,
                    None if velocity is None else np.asarray(velocity, dtype=float).copy())

        # No fix: only the attitude can still be observed directly.
        if heading is not None:
            self.heading = heading
        if self.position is None:
            # Never anchored once: the odometer has no origin to integrate from.
            return None, None, None
        self._propagate(odo)
        return (self.position.copy(), self.heading,
                None if self.velocity is None else self.velocity.copy())

    def _anchor(self, fix, heading, velocity, odo):
        if heading is None:
            heading = self._heading_from_motion(fix, odo)
        if heading is None:
            # Position known, attitude unknown: keep the last attitude if any and
            # let the propagated frame stand; do not invent a heading.
            if self.position is not None:
                self.position = fix.copy()
                self._prev_fix = fix.copy()
                self.fixes += 1
            return
        if self.position is None or self.coasting:
            if self.position is not None:
                self.residual = float(np.linalg.norm(self.position - fix))
                self.max_residual = max(self.max_residual, self.residual)
                self.recoveries += 1
            self.position = fix.copy()
            self.heading = float(heading)
            self.coasting = False
            self.coast_steps = 0
            self.path_length = 0.0
        else:
            self.position = fix.copy()
            self.heading = float(heading)
        self.fixes += 1
        self._prev_fix = fix.copy()
        if velocity is not None:
            self.velocity = np.asarray(velocity, dtype=float).copy()

    def _propagate(self, odo):
        self.coasting = True
        self.coast_steps += 1
        self.coast_total += 1
        if odo is None or self.position is None or self.heading is None:
            return
        step = float(odo[0])
        if not math.isfinite(step) or step < 0.0:
            self.rejected_steps += 1
            return
        clip = self._step_clip()
        if step > clip:
            # A single step cannot physically travel that far: sensor glitch.
            step = clip
            self.rejected_steps += 1
        psi = wrap(self.heading + float(odo[1]))
        self.position = self.position + step * np.array([math.cos(psi), math.sin(psi)])
        self.heading = wrap(self.heading + float(odo[2]))
        self.velocity = step * np.array([math.cos(psi), math.sin(psi)])
        self.path_length += step
        self.odometry_steps += 1

    # ------------------------------------------------------------ diagnostics
    def summary(self):
        return dict(fixes=self.fixes, recoveries=self.recoveries,
                    coast_total=self.coast_total, coast_run=self.coast_steps,
                    coasting=bool(self.coasting), odometry_steps=self.odometry_steps,
                    path_length=round(self.path_length, 1),
                    rejected_steps=self.rejected_steps,
                    last_residual=None if self.residual is None else round(self.residual, 2),
                    max_residual=round(self.max_residual, 2))
