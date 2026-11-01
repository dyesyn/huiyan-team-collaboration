"""Legacy MAP_CLASS integration; deliberately outside the standalone radar API.

Baseline's old grid mixes perception and direction selection. This adapter
keeps that callback behavior unchanged, without putting its decision parameter
into RadarConfig or exposing it through RadarLayer. No controller is modified.
"""
from dataclasses import fields
import math
import numpy as np

from swarm_rescue.solutions.components.radar_layer import HIGH_RECALL_CONFIG, RadarConfig, _RadarGrid


class RadarMappingAdapter(_RadarGrid):
    """Four-state packets and legacy update/build_submission remain compatible."""
    OPTIONS = {}

    def __init__(self, size, parameters):
        names = {f.name for f in fields(RadarConfig)}-{'denoise','registration','wall_evidence','free_evidence'}
        values = {name:getattr(parameters, name) for name in names if hasattr(parameters, name)}
        super().__init__(size, RadarConfig(**(values | self.OPTIONS)))
        self._legacy_teammate_penalty = getattr(parameters, 'teammate_penalty_fraction', .025)

    def direction_scores(self, position, angle, teammates):
        """Unchanged old half-plane callback, isolated to compatibility glue."""
        cross = math.cos(angle)*(self.cy-position[1])-math.sin(angle)*(self.cx-position[0])
        unknown = self.state == 0
        left = float(np.count_nonzero(unknown & (cross > 1e-9)))
        right = float(np.count_nonzero(unknown & (cross < -1e-9)))
        line = np.count_nonzero(unknown & (np.abs(cross) <= 1e-9))
        left += line/2
        right += line/2
        penalty = self._legacy_teammate_penalty*self.cell_count
        for peer in teammates:
            side = math.cos(angle)*(peer[1]-position[1])-math.sin(angle)*(peer[0]-position[0])
            if side > 0:left -= penalty
            elif side < 0:right -= penalty
        return left, right


class DenoisedRadarMapping(RadarMappingAdapter):
    OPTIONS = dict(denoise=True)


class RegisteredRadarMapping(RadarMappingAdapter):
    OPTIONS = dict(denoise=True, registration=True)


class StrongEvidenceRadarMapping(RadarMappingAdapter):
    OPTIONS = dict(wall_evidence=1.35)


class DenoisedStrongRadarMapping(RadarMappingAdapter):
    OPTIONS = dict(denoise=True, wall_evidence=1.35)


class HighRecallRadarMapping(RadarMappingAdapter):
    """Higher official-score/recall candidate, NOT improved exact-pixel precision.

    Geometry, semantic protection and radio remain unchanged. See the measured
    precision/recall tradeoff before selecting this instead of the default.
    """
    OPTIONS = dict(wall_evidence=HIGH_RECALL_CONFIG.wall_evidence,
                   free_evidence=HIGH_RECALL_CONFIG.free_evidence)


MAPPERS = dict(raw=RadarMappingAdapter, denoise=DenoisedRadarMapping,
               registered=RegisteredRadarMapping, strong=StrongEvidenceRadarMapping,
               denoise_strong=DenoisedStrongRadarMapping, high_recall=HighRecallRadarMapping)
