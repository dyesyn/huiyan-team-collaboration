"""Integrated team delivery: v11c + frozen A + measured review + soft regions."""
from dataclasses import replace as _dc_replace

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



















class BaselineV2NBVWideDrone(BaselineV2NBVCoopDrone):
    """Campaign-2 round 1: champion with widened regional comparability gates
    (WideRegionalPlanner). Everything else identical to BaselineV2NBVCoopDrone."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        from swarm_rescue.solutions.components.nbv_wall_guidance import WideRegionalPlanner
        self.planner = WideRegionalPlanner(int(self.identifier), self.wall_value,
                                           self.PLANNER_PARAMETERS, self._direction_preference)
        self.planner.review = self.wall_review
        self.planner.regional = self.regional
        self.frontiers = FrontierTaskSource(self.planner)


class BaselineV2NBVAWideDrone(BaselineV2NBVCoopDrone):
    """Campaign-2 round 2: champion with coverage-scaled regional gates
    (AdaptiveWidePlanner). Everything else identical to the champion."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        from swarm_rescue.solutions.components.nbv_wall_guidance import AdaptiveWidePlanner
        self.planner = AdaptiveWidePlanner(int(self.identifier), self.wall_value,
                                           self.PLANNER_PARAMETERS, self._direction_preference)
        self.planner.review = self.wall_review
        self.planner.regional = self.regional
        self.frontiers = FrontierTaskSource(self.planner)


class BaselineV2NBVFastRadioDrone(BaselineV2NBVCoopDrone):
    """Campaign-2 round 3: champion + faster evidence delivery.

    On deadline-bound maps the submitted map is only the submitter's grid:
    21% of the team's wall evidence never reached the champion's submitter
    on Map07 s02 (39% for the wide variant). The epidemic radio re-snapshots
    whole events on a 120-step period with 256/24-cell triggers and ships
    6 tiles per burst. This variant only widens that pipe: 24 tiles per
    burst, 45-step event period, 96/12 triggers. Exploration, placement and
    submission are the champion's, untouched."""
    PARAMETERS = _dc_replace(BaselineV2NBVCoopDrone.PARAMETERS,
                             packet_tiles=24, event_period=45,
                             event_known_trigger=96, event_wall_trigger=12)


class BaselineV2NBVSprintDrone(BaselineV2NBVCoopDrone):
    """Campaign-2 round 4: champion + deadline delivery sprint.

    Round 3 (nbv_fast) proved the delivery mechanism (Map07 s01 gap
    36% -> 15%, information age down an order of magnitude) but netted
    ~zero across 14 episodes: a full-run fast radio also perturbs the
    tuned exploration choreography on episodes where delivery was never
    the bottleneck (Map01 s02 -7.02). This variant keeps the champion's
    radio for the whole run, then swaps ONLY the radio's parameters to
    a sprint profile once a big arena (step limit >= 4000, the same
    threshold BigArenaPickTiming uses) passes 40% of its step limit --
    the submission order on such maps lands around 50-68% of the limit,
    so the sprint gets several hundred steps to flush wall evidence to
    every grid before the order, with zero exploration-side change."""
    SPRINT_MIN_LIMIT = 4000
    SPRINT_FRACTION = 0.40

    def control(self):
        if not getattr(self, '_sprint_engaged', False) and self.radio is not None and self.grid is not None:
            misc = getattr(self, '_misc_data', None)
            limit = getattr(misc, 'max_timestep_limit', 0) or 0
            if limit >= self.SPRINT_MIN_LIMIT and int(self.elapsed_timestep) >= self.SPRINT_FRACTION * limit:
                self.radio.p = _dc_replace(self.radio.p, packet_tiles=32, event_period=30,
                                           event_known_trigger=64, event_wall_trigger=8)
                self._sprint_engaged = True
        return super().control()


class BaselineV2NBVElectDrone(BaselineV2NBVCoopDrone):
    """Campaign-2 round 5: deadline submission goes to the best-informed drone.

    At the framework deadline the decider fires on a 10-step slot lottery,
    blind to knowledge: champ07 s03 was submitted by drone1 (known 19,872,
    67.8%) while drones 0 and 4 held 26.7k (91.2%). The candidate election
    cannot fix this -- candidate_ttl is 120 steps, and at the deadline the
    scattered team is mutually stale, so every drone's candidate is itself.
    This override touches only the hard path: when the deadline first
    fires, a drone that can see (from peer states up to 900 steps old --
    endgame knowledge rankings move slowly, and the s03 deficit was
    ~6,900 cells) a peer ahead by a clear margin defers up to ELECT_GRACE
    steps so the better-informed drone's slot fires instead. Being best,
    stale standings, or grace expiry all reproduce today's behavior."""
    ELECT_GRACE = 50
    ELECT_STATE_AGE = 900

    def _maybe_submit(self, now):
        if self.removed or self.grid is None or getattr(self, 'submission_budget', None) is not None:
            return super()._maybe_submit(now)
        misc = self._misc_data
        if misc is None:
            return super()._maybe_submit(now)
        reserve = max(self.p.walltime_reserve, self.p.walltime_reserve_fraction * (misc.max_walltime_limit or 0))
        hard = ((misc.max_timestep_limit is not None and now >= self.p.emergency_step_fraction * misc.max_timestep_limit)
                or (misc.max_walltime_limit is not None and self.elapsed_walltime >= misc.max_walltime_limit - reserve))
        if hard:
            if getattr(self, '_elect_hard_since', None) is None:
                self._elect_hard_since = now
            if now - self._elect_hard_since < self.ELECT_GRACE:
                mine = self.grid.known_count
                margin = max(200., 0.015 * self.grid.cell_count)
                best_peer = 0
                for r in self.radio.peers.values():
                    if r[5] and 0 <= now - r[1] <= self.ELECT_STATE_AGE:
                        best_peer = max(best_peer, r[4])
                if best_peer > mine + margin:
                    return
        return super()._maybe_submit(now)


class BaselineV2NBVElect2Drone(BaselineV2NBVElectDrone):
    """Campaign-2 round 6: elect with a longer standings memory.

    On the official framework, Map07 s01's elect submitter was 6,527
    known cells behind the best drone and still submitted: it held no
    peer state younger than the 900-step window (tail isolation), so the
    deferral never engaged. Endgame knowledge deficits of that size do
    not close in 1,500 steps, so older standings stay informative; a
    false deferral (peer was ahead long ago, since overtaken) is bounded
    by the grace and by the peer's own slot still firing. Grace widens
    50 -> 80 steps to match the longer memory."""
    ELECT_GRACE = 80
    ELECT_STATE_AGE = 1500


class BaselineV2NBVConvoyDrone(BaselineV2NBVElect2Drone):
    """Campaign-2 round 7: wake the dormant rendezvous machinery.

    TeamBehavior IS wired into the coop chain and consulted every cruise
    step, yet rendezvous_started is 0 in every recorded episode: the
    trigger needs an unacknowledged event aged >= rendezvous_age (300),
    but any single neighbour's acknowledgement clears the debt, so the
    age rarely matures mid-run -- the trigger measures first-ack latency,
    not team-wide convergence, while the submitter starves on inbound
    evidence. This probe keeps elect2 and only lowers the rendezvous
    trigger age 300 -> 90 (cooldown 240 -> 150) for the whole run: the
    cheapest possible test of whether physical convergence closes the
    residual ~20% best-drone delivery gap. If eager rendezvous cannot
    move Map07 even full-run, the mechanism is dead; if it helps, a
    windowed version follows."""
    PARAMETERS = _dc_replace(BaselineV2NBVElect2Drone.PARAMETERS,
                             rendezvous_age=90, rendezvous_cooldown=150)


class GlobalMissionDrone(BaselineV2NBVCoopDrone):
    """Stage A probe: global placement missions.

    The champion only queries the marginal wall-value field at its current
    position or within a 112 px local portfolio. This variant periodically
    reads the field's global peak (already maintained by MarginalWallValue:
    blast-convolved marginal mass, confirmed + intent coverage deducted),
    and offers a standard 'placement' NavigationTask toward it when the
    exact marginal gain clears the portfolio timing threshold and beats
    the current position by 25%, with travel priced at the local utility
    rate (1.5 / px). Tracking/cancellation mirrors the v11 local mission:
    value collapse, disproved footprint, no measured progress, or lost
    inventory cancels the mission.
    """
    GLOBAL_EVAL_PERIOD = 48
    GLOBAL_MIN_SEPARATION = 160.
    GLOBAL_BAR_MULT = 1.25
    GLOBAL_TRAVEL_PRICE = 1.5
    GLOBAL_PROGRESS_WINDOW = 48
    GLOBAL_CANCEL_COOLDOWN = 60
    GLOBAL_ATTEMPT_MULT = 3

    def _global_claim_tick(self, obs, now, record):
        pass

    def _global_claim_release(self, now, target):
        pass

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.global_key = None
        self.global_sequence = 0
        self.global_next = 0
        self.global_attempts = 0
        self.global_spent = 0
        self.last_global_eval = -10000
        self.global_progress = None
        self.global_offer_gain = 0.
        self.global_counts = {}

    def _global_count(self, name):
        self.global_counts[name] = self.global_counts.get(name, 0) + 1

    def _global_best_site(self, obs, events, now):
        import math
        import numpy as np
        field = self.wall_value
        remaining = getattr(field, 'remaining', None)
        if remaining is None or obs.position is None:
            return None
        grid = self.grid
        px, py = obs.position
        dist = np.hypot(grid.cx - px, grid.cy - py)
        scores = np.where(dist >= self.GLOBAL_MIN_SEPARATION, remaining, -1.)
        flat = int(np.argmax(scores))
        if scores.flat[flat] <= 0:
            return None
        r, c = np.unravel_index(flat, scores.shape)
        target = (float(grid.cx[r, c]), float(grid.cy[r, c]))
        # Snap the peak to a nearby traversable cell (peak may sit in a wall).
        from swarm_rescue.solutions.components.frontier_planner import GridSnapshot, traversable
        from swarm_rescue.solutions.components.nonwall_semantics import NavigationView
        snapshot = GridSnapshot.from_grid(NavigationView(grid))
        safe = traversable(snapshot, self.approach_planner_parameters)
        res = snapshot.resolution
        best_cell, best_d = None, None
        reach = int(math.ceil(36 / res))
        for dr in range(-reach, reach + 1):
            for dc in range(-reach, reach + 1):
                rr, cc = r + dr, c + dc
                if 0 <= rr < safe.shape[0] and 0 <= cc < safe.shape[1] and safe[rr, cc]:
                    d = math.hypot(dr, dc)
                    if best_d is None or d < best_d:
                        best_cell, best_d = (rr, cc), d
        if best_cell is None:
            return None
        target = snapshot.world(best_cell)
        gain = field.final(grid, obs, events, now, target)
        return target, float(gain['remaining']), float(math.dist(obs.position, target))

    def _placement_task_impl(self, obs, now):
        import math
        tasks = super()._placement_task_impl(obs, now)
        if tasks:
            return tasks
        from swarm_rescue.solutions.components.mission_manager import TERMINAL
        events = tuple(self.radio.bombs.values())
        record = self.missions.records.get(self.global_key) if self.global_key else None
        if record is not None and record.status in TERMINAL:
            self._global_claim_release(now, record.task.target)
            self.global_spent += record.active_steps
            self.global_key = None
            self.global_progress = None
            self.global_next = max(self.global_next, now + self.GLOBAL_CANCEL_COOLDOWN)
            record = None
        if record is not None:
            if self.missions.active is record:
                self._global_claim_tick(obs, now, record)
            inventory = self.carried_bombs_count()
            gain = self.wall_value.final(self.grid, obs, events, now, record.task.target)
            reason = None
            if inventory <= 0:
                reason = 'resource_settlement'
            elif self.wall_value.disproved(gain) or gain['remaining'] < .55 * self.global_offer_gain:
                reason = 'target_value_changed'
            if reason is None and self.missions.active is record and obs.position is not None:
                distance = math.dist(obs.position, record.task.target)
                if self.global_progress is None:
                    self.global_progress = (now, distance)
                stamp, old = self.global_progress
                if distance < old - 8:
                    self.global_progress = (now, distance)
                elif distance > 18 and now - stamp >= self.GLOBAL_PROGRESS_WINDOW:
                    reason = 'measured_approach_no_progress'
            if reason:
                self._global_claim_release(now, record.task.target)
                self.missions.cancel(self.global_key, now, reason)
                self._global_count('cancel_' + reason)
                self.global_key = None
                self.global_progress = None
                self.global_next = now + self.GLOBAL_CANCEL_COOLDOWN
            return ()
        if (now < self.global_next or now - self.last_global_eval < self.GLOBAL_EVAL_PERIOD
                or obs.position is None or self.carried_bombs_count() <= 0
                or self.global_attempts >= self.GLOBAL_ATTEMPT_MULT * max(1, self.opportunity.initial_inventory or 2)):
            return ()
        self.last_global_eval = now
        found = self._global_best_site(obs, events, now)
        if found is None:
            return ()
        target, gain, dist = found
        current = self.wall_value.final(self.grid, obs, events, now)['remaining']
        threshold, reserve = self.opportunity.threshold(
            now, self.carried_bombs_count(), self.remaining_budget, self.wall_value.scale, current)
        if gain < max(threshold, self.GLOBAL_BAR_MULT * current) or gain - self.GLOBAL_TRAVEL_PRICE * dist <= 0:
            self._global_count('below_bar')
            return ()
        self.global_sequence += 1
        self.global_attempts += 1
        self.global_key = f'global-portfolio:{self.identifier}:{self.global_sequence}'
        self.global_offer_gain = gain
        self.global_progress = None
        budget = int(min(480, max(120, dist / 1.4 + 72)))
        self._global_count('offered')
        from swarm_rescue.solutions.components.mission_manager import NavigationTask
        return (NavigationTask(self.global_key, 'global-portfolio', 'placement', target,
                                min(300., gain / 8), dist, now, now + budget, now + budget,
                                max_active=budget, min_hold=8, radius=14., speed_limit=1.8,
                                success_event='placement-confirmed'),)

    def _choose_bomb_site(self, obs, now):
        active = self.missions.active
        if (active is not None and self.global_key is not None
                and active.task.key == self.global_key):
            saved = self.local_key
            self.local_key = self.global_key
            try:
                return super()._choose_bomb_site(obs, now)
            finally:
                self.local_key = saved
        return super()._choose_bomb_site(obs, now)

    def diagnostics(self):
        result = super().diagnostics()
        result['global_mission'] = dict(counts=dict(self.global_counts),
                                        attempts=self.global_attempts,
                                        spent=self.global_spent)
        return result


class GlobalMissionClaimDrone(GlobalMissionDrone):
    """Stage A probe v2: claim the target through the existing intent channel.

    v1 lost 6.22: 180 offers, ~70% cancelled mid-flight — drones chased the
    same peaks with no shared claim, and every activation preempted
    exploration. v2 declares a placement intent at the target when its
    global mission activates (teammates' value fields deduct claimed sites
    as 'planned', so their peak-pickers skip it), refreshes it inside its
    72-step TTL, and releases it on cancel/terminal. Bars are stricter:
    gain >= 1.6x current, travel priced 2.5/px, 96-step progress window,
    240-step post-cancel cooldown, at most 2 attempts per initial bomb.
    """
    GLOBAL_BAR_MULT = 1.6
    GLOBAL_TRAVEL_PRICE = 2.5
    GLOBAL_PROGRESS_WINDOW = 96
    GLOBAL_CANCEL_COOLDOWN = 240
    GLOBAL_ATTEMPT_MULT = 2

    def _global_claim_tick(self, obs, now, record):
        import math
        own = self.intents.own
        target = record.task.target
        if own is not None and own[6] == 'active':
            if math.dist(own[4], target) > 40:
                return  # own intent belongs to a local drop flow; leave it
            if now - own[2] < 60:
                return  # still fresh
        self.intents.declare(target, now)
        self._global_count('claimed')

    def _global_claim_release(self, now, target):
        import math
        own = self.intents.own
        if own is not None and own[6] == 'active' and math.dist(own[4], target) <= 40:
            self.intents.finish('cancelled', now)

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
    'nbv_wide': BaselineV2NBVWideDrone,
    'nbv_awide': BaselineV2NBVAWideDrone,
    'nbv_fast': BaselineV2NBVFastRadioDrone,
    'nbv_sprint': BaselineV2NBVSprintDrone,
    'nbv_elect': BaselineV2NBVElectDrone,
    'nbv_elect2': BaselineV2NBVElect2Drone,
    'nbv_convoy': BaselineV2NBVConvoyDrone,
    'g1_global': GlobalMissionDrone,
    'g2_global': GlobalMissionClaimDrone,
}
