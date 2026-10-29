"""Experimental PR11/PR10 finish fusion. Production entry stays unchanged.

Small arenas execute the exact PR11 policy object and inherited submission
chain. On large arenas FINISH_CLASS is replaceable, with strict stock clearance,
real novelty updates and the original bounded hard-deadline election intact.
"""
import math

from swarm_rescue.solutions.baseline_v2 import BaselineV2NBVElect2Drone
from swarm_rescue.solutions.components.safe_finish import (
    CoverageFinish, Coverage92Finish, MarginalFinish,
    EvidenceStockFinish, EvidenceCoverageFinish, complete_bomb_ledger, BudgetedFinish,
    ProtectedBudgetedFinish,
)


class SafeFusionDrone(BaselineV2NBVElect2Drone):
    FINISH_CLASS = ProtectedBudgetedFinish
    MIN_ARENA_SCALE = 1200.0

    PRESSURE_FRACTION = 0.60

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._large_finish = math.sqrt(self.grid.width * self.grid.height) >= self.MIN_ARENA_SCALE
        if self._large_finish:
            self.qualified_submission = self.FINISH_CLASS(
                int(self.identifier), self._team_size, self.grid.width,
                self.grid.height, self.p.resolution,
                step_limit=self._misc_data.max_timestep_limit,
                cruise_speed=self.p.cruise_speed,
            )
            if isinstance(self.qualified_submission, BudgetedFinish):
                self.qualified_submission.PRESSURE_FRACTION = self.PRESSURE_FRACTION

    def _maybe_submit(self, now):
        if self._large_finish:
            # Only actually received state. Never inspect other drone objects.
            self.qualified_submission.peer_best_known = max(
                (r[4] for r in self.radio.peers.values() if r[5]), default=0,
            )
        return super()._maybe_submit(now)


class SafeCoverage88Drone(SafeFusionDrone):
    FINISH_CLASS = CoverageFinish


class SafeCoverage92Drone(SafeFusionDrone):
    FINISH_CLASS = Coverage92Finish


class SafeMarginalDrone(SafeFusionDrone):
    FINISH_CLASS = MarginalFinish


class SafeBudgetedDrone(SafeFusionDrone):
    FINISH_CLASS = BudgetedFinish


class SafeProtectedDrone(SafeFusionDrone):
    FINISH_CLASS = ProtectedBudgetedFinish


class SafePressure70Drone(SafeProtectedDrone):
    """Same protected logic, later time-pressure trigger (70% of step budget).

    PR11 already settles before 70% on some episodes; there the alternative
    path cannot preempt it, so such episodes become exact ties instead of
    marginal trades of map quality for time. Deadline-bound episodes still
    gain, just later.
    """
    PRESSURE_FRACTION = 0.70


class SafeEvidenceDrone(SafeFusionDrone):
    """Separate ablation: complete event-ledger proof, never partial inventory.

    Unlike the conservative safe variants, this deliberately changes the stock
    settlement proof on small arenas too. It must pass paired regression tests
    independently and is NOT the conservative default.
    """
    FINISH_CLASS = EvidenceCoverageFinish

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if not self._large_finish:
            self.qualified_submission = EvidenceStockFinish(
                int(self.identifier), self._team_size, self.grid.width,
                self.grid.height, self.p.resolution,
                step_limit=self._misc_data.max_timestep_limit,
                cruise_speed=self.p.cruise_speed,
            )
            self.qualified_submission.minimum_ratio = 0.96
            self.qualified_submission.required = math.ceil(0.96 * self.qualified_submission.total)

    def _maybe_submit(self, now):
        self.qualified_submission.proven_team_empty = complete_bomb_ledger(
            self.radio.bombs, self._team_size, self._initial_inventory,
        )
        return super()._maybe_submit(now)
