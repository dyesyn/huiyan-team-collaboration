"""Opt-in large-arena finish strategies; inherit the PR11 stock/task contract.

Known-cell coverage and wall novelty are proxies, NOT official map accuracy.
No truth, map IDs, environment variables or evaluator state enter decisions.
"""
import math

from swarm_rescue.solutions.baseline_v2 import StrictStockSubmission


def complete_bomb_ledger(bombs, team_size, initial_stock):
    """Proof of clearance under the official uniform per-drone initial stock.

    Check every source/sequence, not len(bombs) >= a magic constant. The official
    launcher assigns initial_bombs_per_drone uniformly before the first control.
    Disable this alternative if a future framework permits heterogeneous stock.
    """
    return (isinstance(initial_stock, int) and initial_stock > 0
            and team_size > 0
            and all((source, number) in bombs
                    for source in range(team_size)
                    for number in range(1, initial_stock + 1)))


class EvidenceStockFinish(StrictStockSubmission):
    """Equivalent strict clearance proof from received inventory-delta events."""
    proven_team_empty = False

    def decide(self, now, known, *args, **kwargs):
        if kwargs.get('own_inventory', 0) <= 0 and self.proven_team_empty:
            kwargs['team_empty'] = True
        return super().decide(now, known, *args, **kwargs)


class CoverageFinish(StrictStockSubmission):
    """A single eligibility change; novelty, stock, task and slot logic inherited."""
    MINIMUM_RATIO = 0.88

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.minimum_ratio = self.MINIMUM_RATIO
        self.required = math.ceil(self.minimum_ratio * self.total)
        self.peer_best_known = 0

    def decide(self, now, known, *args, **kwargs):
        reason = super().decide(now, known, *args, **kwargs)
        hard = kwargs.get('hard', False) or kwargs.get('urgent', False)
        # Received historical known counts are monotone lower bounds, as in
        # PR10 MarginalFinish. Never block the inherited deadline fallback.
        if reason and not hard and self.peer_best_known > known:
            self.attempted = False
            self.last['decision'] = 'better_informed_received_peer'
            return None
        return reason


class EvidenceCoverageFinish(EvidenceStockFinish, CoverageFinish):
    pass


class BudgetedFinish(StrictStockSubmission):
    """Preserve PR11's normal decisions; add a time-pressure-only alternative.

    Two independent policy states avoid lowering the original gate's history.
    PR11 can always finish normally, including before time pressure. The lower
    gate may only add a decision once at least 20% of the ten-point time bonus
    is already lost (60% of step budget elapsed). Not a map-specific switch.
    """
    PRESSURE_FRACTION = 0.60

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.minimum_ratio = 0.96
        self.required = int(0.96 * self.total)  # bit-for-bit PR11 eligibility
        self.early = CoverageFinish(*args, **kwargs)
        self.peer_best_known = 0

    def allow_alternative(self, known):
        return True

    def decide(self, now, known, *args, **kwargs):
        reason = super().decide(now, known, *args, **kwargs)
        if reason or self.attempted:
            return reason
        self.early.peer_best_known = self.peer_best_known
        early_reason = self.early.decide(now, known, *args, **kwargs)
        pressure = self.step_limit and now >= self.PRESSURE_FRACTION * self.step_limit
        if early_reason:
            if pressure and self.allow_alternative(known):
                self.attempted = True
                self.last = dict(self.early.last, decision='time_pressure_alternative')
                return 'time pressure: ' + early_reason
            self.early.attempted = False
        return None


class ProtectedBudgetedFinish(BudgetedFinish):
    """Do not steal a completion already eligible for PR11's settlement.

    Lower-threshold history must never bypass the original novelty/settlement
    window once 96% is attained. A received peer already above that threshold
    also suppresses the fallback, without inventing globally shared knowledge.
    """
    def allow_alternative(self, known):
        return not self.eligible(known) and self.peer_best_known < self.required


class Coverage92Finish(CoverageFinish):
    MINIMUM_RATIO = 0.92


class MarginalFinish(CoverageFinish):
    """PR10's gain/cost idea without accepting a forced low-coverage delay cap.

    Below PR11's original 96% threshold require two quiet gain windows. Above
    it retain PR11's bounded settlement. Unlike the old fusion, update actual
    MapNovelty through the unchanged drone _maybe_submit chain, and require
    strict team inventory clearance in both cases.
    """
    def decide(self, now, known, *args, **kwargs):
        old_cap = self.max_delay
        if known < math.ceil(0.96 * self.total):
            self.max_delay = 10**12
        try:
            return super().decide(now, known, *args, **kwargs)
        finally:
            self.max_delay = old_cap
