"""Decision-independent radar API (legacy integration is in radar_adapter).

Inputs: measured pose, lidar, semantic returns, timestamp and legally known
transient positions. Outputs: immutable map/evidence snapshots. No goals,
frontiers, bomb choices, actions, evaluation truth or controller imports.

Probability values are bounded inverse-model evidence, NOT calibrated semantic
posteriors. Peer classifications never count as independent local evidence.
"""
from dataclasses import dataclass, fields
import math
from types import SimpleNamespace
from typing import Optional, Sequence

import cv2
import numpy as np

from swarm_rescue.solutions.components.probability_mapping import ProbabilityMapping
from swarm_rescue.solutions.components.radar_frontend import BoundedScanMatcher, local_lines


@dataclass(frozen=True)
class RadarConfig:
    resolution: int = 8
    lidar_range: float = 300.
    no_hit_margin: float = 8.
    ray_free_margin: float = 8.
    semantic_angle_margin: float = .13
    semantic_distance_margin: float = 20.
    semantic_distance_scale: float = .05
    disposal_angle_margin: float = .19
    disposal_distance_margin: float = 60.
    disposal_distance_scale: float = .15
    known_bomb_mask_radius: float = 18.
    tile_size: int = 8
    packet_tiles: int = 6
    low_gain_window: int = 180
    submission_padding: int = 0
    denoise: bool = False
    registration: bool = False
    wall_evidence: float = .9
    free_evidence: float = -.35

    def __post_init__(self):
        sizes = (self.resolution, self.tile_size, self.packet_tiles, self.low_gain_window)
        if any(not isinstance(v, (int, np.integer)) or v <= 0 for v in sizes):
            raise ValueError('Positive integer grid, packet and window sizes required')
        values = [getattr(self, f.name) for f in fields(self)]
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError('Finite radar parameters required')
        if not 0 < self.no_hit_margin < self.lidar_range or self.ray_free_margin < 0:
            raise ValueError('Invalid range margins')
        if self.wall_evidence <= 0 or self.free_evidence >= 0:
            raise ValueError('Invalid evidence signs')


# Selected using sensor-identical Map01/Map04 replay; broader validation is
# documented separately. Standalone/default production behavior is not changed.
HIGH_RECALL_CONFIG = RadarConfig(wall_evidence=1.35, free_evidence=-.20)


@dataclass(frozen=True)
class SemanticReturn:
    """Public measured surface return, not a simulator entity or true pose."""
    kind: str
    distance: float
    angle: float


@dataclass(frozen=True)
class RadarFrame:
    """World xy (px, y up); heading/relative ray angles (radians); monotone step."""
    position: Optional[Sequence[float]]
    heading: Optional[float]
    ranges: Optional[Sequence[float]]
    angles: Optional[Sequence[float]]
    step: int
    source: int
    semantic: tuple = ()
    known_transients: tuple = ()
    active: bool = True


@dataclass(frozen=True)
class RadarState:
    """Read-only owned arrays, row down/column right, UNKNOWN/FREE/WALL/OTHER.

    local_wall_probability is sigmoid(local log odds); external classifications
    can exist with neutral .5 local evidence. Do not interpret it as calibrated
    global confidence. traversable conservatively treats UNKNOWN as blocked.
    """
    state: np.ndarray
    free: np.ndarray
    traversable: np.ndarray
    local_wall_probability: np.ndarray
    observed: np.ndarray
    stamp: np.ndarray
    source: np.ndarray
    resolution: int
    size: tuple


def _owned_readonly(array):
    out = np.array(array, copy=True)
    out.flags.writeable = False
    return out


class _RadarGrid(ProbabilityMapping):
    """Private evidence engine retaining the existing four-state wire contract."""
    def __init__(self, size, config=RadarConfig()):
        super().__init__(size, config)
        self.WALL_EVIDENCE = config.wall_evidence
        self.FREE_EVIDENCE = config.free_evidence
        self.matcher = BoundedScanMatcher() if config.registration else None
        self.invalid_frames = 0
        self.last_frame_step = -1

    def update_frame(self, frame):
        if not frame.active:
            return 0
        semantic = tuple(SimpleNamespace(entity_type=SimpleNamespace(name=s.kind),
                                         distance=s.distance, angle=s.angle) for s in frame.semantic)
        return self.observe(frame.position, frame.heading, frame.ranges, frame.angles,
                            semantic, frame.step, frame.source, frame.known_transients)

    def observe(self, position, heading, lidar, angles, semantic, now, source, known_bombs=()):
        # Reject a whole invalid pose/frame before semantic processing or casts.
        if position is None or heading is None or lidar is None or angles is None:
            self.invalid_frames += 1
            return 0
        position, lidar, angles = (np.asarray(v, dtype=float) for v in (position, lidar, angles))
        if (position.shape != (2,) or not np.isfinite(position).all() or not math.isfinite(heading)
                or lidar.ndim != 1 or angles.shape != lidar.shape or not np.isfinite(angles).all()
                or not isinstance(now, (int, np.integer)) or now < 0 or now <= self.last_frame_step
                or not isinstance(source, (int, np.integer)) or not 0 <= source < 32767):
            self.invalid_frames += 1
            return 0
        self.last_frame_step = now
        if self.p.denoise or self.matcher is not None:
            scan = local_lines(lidar, angles, self.p.lidar_range-self.p.no_hit_margin)
            lidar = scan.ranges
            if self.matcher is not None:
                excluded = np.zeros(len(lidar), dtype=bool)
                for obj in semantic or ():
                    if (obj.entity_type.name in ('DRONE','BOMB','DISPOSAL_CENTER','OTHER')
                            and math.isfinite(obj.angle) and math.isfinite(obj.distance)):
                        gap = np.abs((angles-obj.angle+math.pi) % (2*math.pi)-math.pi)
                        excluded |= (gap < .20) & (np.abs(lidar-obj.distance) < 60.+.15*obj.distance)
                position, heading = self.matcher.correct(position, heading, scan, now, excluded)
        # Invalid ranges are ignored ray-wise by the existing inverse model.
        return super().observe(position, heading, lidar, angles, semantic, now, source, known_bombs)

    def snapshot(self, clearance_px=0.):
        if not math.isfinite(clearance_px) or clearance_px < 0:
            raise ValueError('clearance_px must be finite and nonnegative')
        free = self.state == 1
        if clearance_px:
            # Account for both occupied-cell extent and position within a free
            # cell; this is geometric clearance, not a navigation policy.
            radius_cells = clearance_px/self.p.resolution + math.sqrt(2.)
            radius = int(math.ceil(radius_cells))
            yy, xx = np.mgrid[-radius:radius+1, -radius:radius+1]
            kernel = (xx*xx+yy*yy <= radius_cells*radius_cells).astype(np.uint8)
            walkable = cv2.erode(free.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0) != 0
        else:
            walkable = free
        return RadarState(*map(_owned_readonly, (self.state, free, walkable,
            1./(1.+np.exp(-self.log_odds)), self.state != 0, self.stamp, self.source)),
            self.p.resolution, (self.width, self.height))

    def probability_diagnostics(self):
        result = super().probability_diagnostics()
        result['radar'] = dict(denoise=self.p.denoise, registration=self.p.registration,
            invalid_frames=self.invalid_frames, registration_counts={} if self.matcher is None else dict(self.matcher.counts))
        return result


class RadarLayer:
    """Standalone facade: sensor input, environment output, no legacy decisions.

    Composition deliberately does not expose the old grid's direction_scores,
    mutable arrays, or evidence-dependent build_submission compatibility hook.
    Communication may pass only actually received four-state tiles to merge().
    """
    def __init__(self, size, config=RadarConfig()):
        self._grid = _RadarGrid(size, config)

    def update_frame(self, frame):
        return self._grid.update_frame(frame)

    def snapshot(self, clearance_px=0.):
        return self._grid.snapshot(clearance_px)

    def submission(self):
        return self._grid.submission()

    def packet(self):
        return self._grid.packet()

    def merge(self, tiles, now):
        return self._grid.merge(tiles, now)

    def diagnostics(self):
        return self._grid.probability_diagnostics()
