"""Integrated team delivery: v11c + frozen A + measured review + soft regions."""
from swarm_rescue.solutions.baseline_v1 import BaselineV1Drone
from swarm_rescue.solutions.components.submission_output import submission_grid
from swarm_rescue.solutions.components.wall_review import Review, ReviewNavigation
from swarm_rescue.solutions.components.regional_guidance import RegionalPlanner, RegionalPotential
from swarm_rescue.solutions.components.fused_v5_navigation import SemanticTaskPlanner
from swarm_rescue.solutions.components.mission_navigation import FrontierTaskSource
from swarm_rescue.solutions.components.opportunity_portfolio import PixelWallValue
from swarm_rescue.solutions.components.radar_adapter import (
    HighRecallRadarMapping,
    StrongEvidenceRadarMapping,
    DenoisedRadarMapping,
    DenoisedStrongRadarMapping,
    RegisteredRadarMapping,
)

BASELINE_VERSION = 'baseline-v2-integrated'


class ReviewedTaskPlanner(ReviewNavigation, SemanticTaskPlanner):
    pass


class GuidedWallValue(PixelWallValue):
    def refresh(self, grid, obs, events, now):
        super().refresh(grid, obs, events, now)
        self.regional.refresh(grid, obs, events, now)


class BaselineV2Drone(BaselineV1Drone):
    """One policy for every map; no evaluator or experiment-directory inputs."""
    REGIONAL_HYPOTHESES = True
    DILATION_RADIUS = 6

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.wall_review = Review(self)
        self.wall_value = GuidedWallValue(self.intents, self.verification)
        self.regional = RegionalPotential(self.wall_value, self.REGIONAL_HYPOTHESES)
        self.wall_value.regional = self.regional
        self.planner = RegionalPlanner(int(self.identifier), self.wall_value,
                                      self.PLANNER_PARAMETERS, self._direction_preference)
        self.planner.review = self.wall_review
        self.planner.regional = self.regional
        self.frontiers = FrontierTaskSource(self.planner)
        self.router.navigator = ReviewedTaskPlanner(int(self.identifier), self.PLANNER_PARAMETERS)
        self.router.navigator.review = self.wall_review

    def _motion_command(self, obs, now, angles, sites):
        self.wall_review.observe(obs, angles, now)
        return super()._motion_command(obs, now, angles, sites)

    def _build_submission_grid(self):
        return submission_grid(self.grid, self.DILATION_RADIUS)

    def diagnostics(self):
        result = super().diagnostics()
        result['baseline'] = dict(version=BASELINE_VERSION, candidate='integrated-v11c',
                                  positive_evidence_factor=1.0)
        result['integration'] = dict(review=dict(self.wall_review.counts),
                                     regions=dict(self.regional.counts),
                                     hypotheses=self.regional.hypotheses,
                                     review_events=list(self.wall_review.events),
                                     region_events=list(self.regional.events))
        return result


class BaselineV2HighRecallDrone(BaselineV2Drone):
    MAP_CLASS = HighRecallRadarMapping


class BaselineV2HighRecallDil4Drone(BaselineV2Drone):
    MAP_CLASS = HighRecallRadarMapping
    DILATION_RADIUS = 4


class BaselineV2HighRecallDil3Drone(BaselineV2Drone):
    MAP_CLASS = HighRecallRadarMapping
    DILATION_RADIUS = 3


class BaselineV2StrongEvidenceDrone(BaselineV2Drone):
    MAP_CLASS = StrongEvidenceRadarMapping


class BaselineV2DenoisedDrone(BaselineV2Drone):
    MAP_CLASS = DenoisedRadarMapping


class BaselineV2DenoisedStrongDrone(BaselineV2Drone):
    MAP_CLASS = DenoisedStrongRadarMapping


class BaselineV2RegisteredDrone(BaselineV2Drone):
    MAP_CLASS = RegisteredRadarMapping


V2_RADAR_VARIANTS = {
    'control': BaselineV2Drone,
    'high_recall': BaselineV2HighRecallDrone,
    'high_recall_dil4': BaselineV2HighRecallDil4Drone,
    'high_recall_dil3': BaselineV2HighRecallDil3Drone,
    'strong': BaselineV2StrongEvidenceDrone,
    'denoise': BaselineV2DenoisedDrone,
    'denoise_strong': BaselineV2DenoisedStrongDrone,
    'registered': BaselineV2RegisteredDrone,
}
