"""Integrated team delivery: v11c + frozen A + measured review + soft regions."""
import numpy as np

from swarm_rescue.solutions.baseline_v1 import BaselineV1Drone
from swarm_rescue.solutions.components.submission_output import submission_grid
from swarm_rescue.solutions.components.wall_review import Review, ReviewNavigation
from swarm_rescue.solutions.components.regional_guidance import RegionalPlanner, RegionalPotential
from swarm_rescue.solutions.components.fused_v5_navigation import SemanticTaskPlanner
from swarm_rescue.solutions.components.mission_navigation import FrontierTaskSource
from swarm_rescue.solutions.components.opportunity_portfolio import PixelWallValue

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
        # Live state, not the accumulated wall set: replaying mem06b showed the
        # memory is 78 % phantom (only 21.9 % of its pixels sit on a truth
        # wall), so reporting it costs more in phantom charge than it earns in
        # credit for every drone -- see doc/复赛-我方改动记录.md §15.2.
        return submission_grid(self.grid)

    def diagnostics(self):
        result = super().diagnostics()
        result['baseline'] = dict(version=BASELINE_VERSION, candidate='integrated-v11c',
                                  positive_evidence_factor=1.0)
        result['integration'] = dict(review=dict(self.wall_review.counts),
                                     regions=dict(self.regional.counts),
                                     hypotheses=self.regional.hypotheses,
                                     review_events=list(self.wall_review.events),
                                     region_events=list(self.regional.events),
                                     # How much of the reported wall set is
                                     # memory-only (observed, then destroyed).
                                     walls=dict(
                                         live=int(np.count_nonzero(self.grid.state == 2)),
                                         memory=int(np.count_nonzero(getattr(
                                             self.grid, 'wall_memory', self.grid.state == 2)))
                                     ))
        return result
