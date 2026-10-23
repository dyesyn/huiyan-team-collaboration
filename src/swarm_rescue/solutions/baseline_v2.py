"""Integrated team delivery: v11c + frozen A + measured review + soft regions."""
from swarm_rescue.solutions.baseline_v1 import BaselineV1Drone
from swarm_rescue.solutions.components.submission_output import submission_grid
from swarm_rescue.solutions.components.wall_review import Review, ReviewNavigation
from swarm_rescue.solutions.components.regional_guidance import RegionalPlanner, RegionalPotential
from swarm_rescue.solutions.components.fused_v5_navigation import SemanticTaskPlanner
from swarm_rescue.solutions.components.mission_navigation import FrontierTaskSource
from swarm_rescue.solutions.components.adaptive_submission import AdaptiveSubmission
from swarm_rescue.solutions.components.opportunity_portfolio import PixelWallValue
from swarm_rescue.solutions.components.radar_adapter import (
    RadarMappingAdapter,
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


class BaselineV2DenoisedP1Drone(BaselineV2Drone):
    """v2 + TLS denoise + 0.98 minimum submission ratio."""
    MAP_CLASS = DenoisedRadarMapping

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.qualified_submission.minimum_ratio = 0.98
        self.qualified_submission.required = int(0.98 * self.qualified_submission.total)


class FusedRadarMapping(RadarMappingAdapter):
    """Principled multi-scale perception: TLS line denoise + scan-matching
    registration on all arenas.
    H06 (local round 5): registration was gated to min dimension >= 1200;
    paired tests show small arenas gain just as much (pose-drift correction
    puts wall evidence in the right cells). 4-seed paired: +42.43 total.
    """
    def __init__(self, size, parameters):
        self.OPTIONS = dict(denoise=True, registration=True)
        super().__init__(size, parameters)


class StrictStockSubmission(AdaptiveSubmission):
    """Enforces official red-team constraint: never submit before all bombs are placed,
    unless reaching the hard deadline fallback. Always calls super().decide to update policy.last.
    """
    def decide(self, now, known, peers=(), requested=True, hard=False, urgent=False,
               own_inventory=0, team_empty=False, task_busy=False,
               wall_patches=0, correction_patches=0, remote_new=0):
        orig_grace = self.stock_grace_steps
        if not (hard or urgent) and not team_empty:
            self.stock_grace_steps = 10000000

        try:
            res = super().decide(now, known, peers=peers, requested=requested, hard=hard, urgent=urgent,
                                 own_inventory=own_inventory, team_empty=team_empty, task_busy=task_busy,
                                 wall_patches=wall_patches, correction_patches=correction_patches,
                                 remote_new=remote_new)
            if not (hard or urgent) and not team_empty and res is not None:
                self.attempted = False
                return None
            return res
        finally:
            self.stock_grace_steps = orig_grace


class BaselineV2FusionDrone(BaselineV2Drone):
    """Baseline v2 + Fused Perception (TLS denoise & scale-adaptive registration) + Strict Bomb Clearance."""
    MAP_CLASS = FusedRadarMapping

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        width, height = self.grid.width, self.grid.height
        self.qualified_submission = StrictStockSubmission(
            int(self.identifier), self._team_size, width, height, self.p.resolution,
            step_limit=self._misc_data.max_timestep_limit, cruise_speed=self.p.cruise_speed
        )


from swarm_rescue.solutions.components.cooperative_placement import BaselineV2CoopPlacementDrone


class BaselineV2CoopRoleDrone(BaselineV2CoopPlacementDrone):
    """Baseline v2 Fusion + Cooperative Bomb Placement & Role Specialization.
    Guarantees zero-interference exploration (untouched RegionalPlanner) while
    deconflicting team bomb targets, shielding perimeters, and prioritizing interior junctions.
    """
    pass



class BaselineV2NBVFusionDrone(BaselineV2FusionDrone):
    """Baseline v2 Fusion + NBV Cross-Junction Guidance & High-Yield Portfolio Timing."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        from swarm_rescue.solutions.components.nbv_wall_guidance import (
            JunctionAwareRegionalPotential,
            NBVRegionalPlanner,
            JunctionPortfolioTiming,
        )
        self.regional = JunctionAwareRegionalPotential(self.wall_value, self.REGIONAL_HYPOTHESES)
        self.wall_value.regional = self.regional
        self.planner = NBVRegionalPlanner(int(self.identifier), self.wall_value,
                                          self.PLANNER_PARAMETERS, self._direction_preference)
        self.planner.review = self.wall_review
        self.planner.regional = self.regional
        self.frontiers = FrontierTaskSource(self.planner)
        self.opportunity = JunctionPortfolioTiming()


class BaselineV2NBVCoopDrone(BaselineV2CoopPlacementDrone):
    """Stacked candidate: Coop placement + NBV junction guidance (untested combo)."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        from swarm_rescue.solutions.components.nbv_wall_guidance import (
            JunctionAwareRegionalPotential,
            NBVRegionalPlanner,
            JunctionPortfolioTiming,
            BigArenaPickTiming,
        )
        self.regional = JunctionAwareRegionalPotential(self.wall_value, self.REGIONAL_HYPOTHESES)
        self.wall_value.regional = self.regional
        self.planner = NBVRegionalPlanner(int(self.identifier), self.wall_value,
                                          self.PLANNER_PARAMETERS, self._direction_preference)
        self.planner.review = self.wall_review
        self.planner.regional = self.regional
        self.frontiers = FrontierTaskSource(self.planner)
        self.opportunity = BigArenaPickTiming()
        # Round 1 (exception acceptance): submission eligibility 0.98 -> 0.96.
        self.qualified_submission.minimum_ratio = 0.96
        self.qualified_submission.required = int(0.96 * self.qualified_submission.total)


















V2_RADAR_VARIANTS = {
    'control': BaselineV2Drone,
    'high_recall': BaselineV2HighRecallDrone,
    'high_recall_dil4': BaselineV2HighRecallDil4Drone,
    'high_recall_dil3': BaselineV2HighRecallDil3Drone,
    'strong': BaselineV2StrongEvidenceDrone,
    'denoise': BaselineV2DenoisedDrone,
    'denoise_strong': BaselineV2DenoisedStrongDrone,
    'registered': BaselineV2RegisteredDrone,
    'denoise_p1': BaselineV2DenoisedP1Drone,
    'fusion': BaselineV2FusionDrone,
    'coop_roles': BaselineV2CoopRoleDrone,
    'nbv_fusion': BaselineV2NBVFusionDrone,
    'nbv_coop': BaselineV2NBVCoopDrone,
}
