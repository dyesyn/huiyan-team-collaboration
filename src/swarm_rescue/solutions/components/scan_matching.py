"""Scan-to-map alignment for the pose prior produced by ``PoseEstimator``.

Dead reckoning alone is not enough inside a ``NO_GPS_ZONE``: the odometer adds
white noise of 1 deg per step to the heading, so the cross-track error grows
like the travelled distance times the accumulated heading error. Measured on
the real noise model: 600 steps of straight travel (1500 px) end up ~410 px
off, i.e. 27% of the path -- unusable.

The lidar is *not* disabled in that zone, so the map the team already built can
serve as the reference frame. This matcher refines the prior against the wall
cells the grid already holds, inside a window small enough that the prior
decides which local minimum we land in. It cannot recover a globally drifted
frame, but it stops the drift from compounding while walls remain in view.

Cost control: at most ``max_points`` endpoints, a coarse then fine window, and
the wall likelihood is cached until the grid actually gains wall cells.
"""
import math

import numpy as np

from swarm_rescue.solutions.experiment_mapping import WALL


class ScanMatcher:
    """Small-window correlative matcher against the team's own wall map."""

    def __init__(self, parameters=None):
        self.p = parameters
        self.attempts = 0
        self.accepted = 0
        self.rejected = 0
        self.skipped = 0
        self.shift_total = 0.0
        self.max_shift = 0.0
        self.last_score = None
        self._cache_key = None
        self._likelihood = None

    # ------------------------------------------------------------- likelihood
    def _field(self, grid):
        """Chamfer distance transform of the wall cells, negated into a score.

        A plain "is this cell a wall" mask is flat over ±1 cell, so it cannot
        resolve shifts finer than the grid resolution and the search has no
        gradient to follow. The distance transform gives a smooth slope:
        +1 on a wall, decaying linearly to -0.5 three cells away, which also
        punishes hypotheses that drag the endpoints into free space.

        Cached because it only changes when the grid gains wall cells.
        """
        key = (int(grid.wall_changes), int(grid.known_count), grid.state.shape)
        if self._cache_key == key and self._likelihood is not None:
            return self._likelihood
        wall = (grid.state == WALL)
        # Pad before propagating: np.roll wraps around, and a wrapped border
        # manufactures a wall ring along the map edge that any offset pose can
        # "match", which is exactly the failure mode we must not have.
        distance = np.pad(np.where(wall, 0.0, 999.0).astype(np.float32), 1, constant_values=999.0)
        for _ in range(3):
            for axis in (0, 1):
                distance = np.minimum(distance, np.roll(distance, 1, axis=axis) + 1.0)
                distance = np.minimum(distance, np.roll(distance, -1, axis=axis) + 1.0)
        distance = distance[1:-1, 1:-1]
        slope = np.clip(1.5 - distance / 2.0, -0.5, 1.5).astype(np.float32)
        # Unknown cells stay neutral: they neither support nor contradict the
        # scan, which is what keeps a half-explored map usable.
        field = np.where(grid.state != 0, slope, 0.0).astype(np.float32)
        self._cache_key = key
        self._likelihood = field
        return self._likelihood

    # ----------------------------------------------------------------- window
    def _endpoints(self, ranges, angles, grid):
        span = float(getattr(grid, 'ray_range', self.p.lidar_range))
        margin = float(self.p.no_hit_margin)
        valid = np.isfinite(ranges) & (ranges > 1.0) & (ranges < span - margin)
        index = np.flatnonzero(valid)
        limit = int(getattr(self.p, 'match_max_points', 64))
        if len(index) > limit:
            index = index[np.linspace(0, len(index) - 1, limit).astype(int)]
        if len(index) < int(getattr(self.p, 'match_min_points', 8)):
            return None
        distance = ranges[index]
        angle = angles[index]
        return np.column_stack((distance * np.cos(angle), distance * np.sin(angle)))

    def _score(self, grid, field, points, position, heading):
        """Bilinear sample of the likelihood at every endpoint.

        Sampling cell centres would quantise the answer to the 8 px grid; the
        interpolation is what makes a 1-2 px correction observable at all.
        """
        c, s = math.cos(heading), math.sin(heading)
        x = position[0] + c * points[:, 0] - s * points[:, 1]
        y = position[1] + s * points[:, 0] + c * points[:, 1]
        res = float(grid.p.resolution)
        col = (x + grid.width / 2.0) / res - 0.5
        row = (grid.height / 2.0 - y) / res - 0.5
        inside = (col >= 0) & (col <= grid.cols - 2) & (row >= 0) & (row <= grid.rows - 2)
        if float(np.count_nonzero(inside)) < float(getattr(self.p, 'match_min_inside', 0.8)) * len(points):
            # Most of the scan falls off the map: the pose is not plausible.
            return None
        c0 = np.floor(col[inside]).astype(int)
        r0 = np.floor(row[inside]).astype(int)
        fc = (col[inside] - c0).astype(np.float32)
        fr = (row[inside] - r0).astype(np.float32)
        value = (field[r0, c0] * (1 - fr) * (1 - fc) + field[r0, c0 + 1] * (1 - fr) * fc
                 + field[r0 + 1, c0] * fr * (1 - fc) + field[r0 + 1, c0 + 1] * fr * fc)
        return float(value.sum() / len(points))

    def _search(self, grid, field, points, position, heading, offsets, angle_offsets):
        """Return every evaluated hypothesis as (adjusted score, pose, raw score)."""
        results = []
        penalty = float(getattr(self.p, 'match_shift_penalty', 0.002))
        for ox, oy in offsets:
            shifted = position if not (ox or oy) else position + np.array([ox, oy])
            for delta in angle_offsets:
                score = self._score(grid, field, points, shifted, heading + delta)
                if score is None:
                    continue
                results.append((score - penalty * (abs(ox) + abs(oy)), shifted, heading + delta, score))
        return results

    # ------------------------------------------------------------------- main
    def correct(self, grid, position, heading, ranges, angles):
        """Return a refined ``(position, heading)`` or ``None`` to keep the prior."""
        if grid is None or position is None or heading is None or ranges is None:
            return None
        points = self._endpoints(np.asarray(ranges, float), np.asarray(angles, float), grid)
        if points is None:
            self.skipped += 1
            return None
        field = self._field(grid)
        self.attempts += 1
        coarse = float(getattr(self.p, 'match_coarse_shift', 6.0))
        fine = float(getattr(self.p, 'match_fine_shift', 1.5))
        coarse_angle = math.radians(float(getattr(self.p, 'match_coarse_angle_deg', 2.0)))
        fine_angle = math.radians(float(getattr(self.p, 'match_fine_angle_deg', 1.0)))
        grid_offsets = [(ox, oy) for ox in np.arange(-coarse, coarse + 0.1, coarse / 2.0)
                        for oy in np.arange(-coarse, coarse + 0.1, coarse / 2.0)]
        angle_offsets = (-coarse_angle, 0.0, coarse_angle)
        candidates = self._search(grid, field, points, position, heading, grid_offsets, angle_offsets)
        if not candidates:
            self.skipped += 1
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        score, refined_position, refined_heading, _ = candidates[0]
        # A scan that matches nowhere scores the same everywhere; only trust a
        # correction when the winner stands out from the rest of the window and
        # is supported by real wall hits rather than neutral unknown cells.
        contrast = score - float(np.median([item[0] for item in candidates]))
        if score < float(getattr(self.p, 'match_min_score', 0.15)) or contrast < float(getattr(self.p, 'match_min_contrast', 0.03)):
            self.rejected += 1
            self.last_score = score
            return None
        around = [(-fine, 0.0), (0.0, 0.0), (fine, 0.0), (0.0, -fine), (0.0, fine)]
        finer = self._search(grid, field, points, refined_position, refined_heading,
                              around, (-fine_angle, 0.0, fine_angle))
        if finer:
            finer.sort(key=lambda item: item[0], reverse=True)
            if finer[0][0] > score:
                score, refined_position, refined_heading = finer[0][0], finer[0][1], finer[0][2]
        shift = float(np.linalg.norm(refined_position - position))
        self.last_score = score
        if shift > float(getattr(self.p, 'match_max_shift', 10.0)):
            # A jump this large means the match locked onto another structure.
            self.rejected += 1
            return None
        self.accepted += 1
        self.shift_total += shift
        self.max_shift = max(self.max_shift, shift)
        return refined_position, refined_heading

    def summary(self):
        mean = self.shift_total / self.accepted if self.accepted else 0.0
        return dict(attempts=self.attempts, accepted=self.accepted, rejected=self.rejected,
                    skipped=self.skipped, mean_shift=round(mean, 2),
                    max_shift=round(self.max_shift, 2),
                    score=None if self.last_score is None else round(self.last_score, 3))
