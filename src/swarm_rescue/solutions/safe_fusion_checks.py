"""Deterministic contract tests for experimental finish strategies (no physics)."""
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from swarm_rescue.solutions.baseline_v2 import BaselineV2NBVElect2Drone, StrictStockSubmission
from swarm_rescue.solutions.safe_fusion_drone import (
    SafeCoverage88Drone, SafeCoverage92Drone, SafeMarginalDrone, SafeBudgetedDrone,
    SafeProtectedDrone, SafePressure70Drone,
)
from swarm_rescue.solutions.components.safe_finish import (
    CoverageFinish, Coverage92Finish, MarginalFinish, EvidenceStockFinish,
    EvidenceCoverageFinish, complete_bomb_ledger, BudgetedFinish, ProtectedBudgetedFinish,
)


def policy(cls=CoverageFinish):
    return cls(0, 5, 1660, 1122, 8, step_limit=5400)


class FinishChecks(unittest.TestCase):
    def test_protected_never_steals_original_settlement_window(self):
        p = policy(ProtectedBudgetedFinish)
        # Lower gate has long since saturated, but the original gate has only
        # just become eligible. It must get its own window, not be preempted.
        for now in range(0, 3500, 10):
            p.decide(now, p.early.required, own_inventory=0, team_empty=False)
        self.assertIsNone(p.decide(3500, p.required, own_inventory=0, team_empty=True))
        self.assertFalse(p.attempted)
        self.assertIsNone(p.decide(3510, p.required, own_inventory=0, team_empty=True))

    def test_protected_received_eligible_peer_disables_fallback(self):
        p = policy(ProtectedBudgetedFinish)
        p.peer_best_known = p.required
        self.assertFalse(p.allow_alternative(p.early.required))
        p.peer_best_known = 0
        self.assertTrue(p.allow_alternative(p.early.required))
        self.assertFalse(p.allow_alternative(p.required))

    def test_budgeted_does_not_early_exit_before_pressure(self):
        p = policy(BudgetedFinish)
        for now in range(0, 3240, 10):
            self.assertIsNone(p.decide(now, p.early.required, own_inventory=0, team_empty=True))
        self.assertFalse(p.attempted)
        self.assertIsNotNone(p.decide(3240, p.early.required, own_inventory=0, team_empty=True))

    def test_budgeted_keeps_original_decisions_before_pressure(self):
        p = policy(BudgetedFinish)
        original = policy(StrictStockSubmission)
        original.minimum_ratio = .96
        original.required = int(.96 * original.total)
        for now in range(0, 3240):
            kwargs = dict(own_inventory=0, team_empty=True)
            expected = original.decide(now, original.total, **kwargs)
            self.assertEqual(expected, p.decide(now, p.total, **kwargs))

    def test_pressure70_uses_later_gate(self):
        self.assertEqual(BudgetedFinish.PRESSURE_FRACTION, 0.60)
        self.assertEqual(SafePressure70Drone.PRESSURE_FRACTION, 0.70)

    def test_ledger_requires_every_source_and_sequence(self):
        bombs = {(source, number): () for source in range(5) for number in (1, 2)}
        self.assertTrue(complete_bomb_ledger(bombs, 5, 2))
        del bombs[4, 2]
        self.assertFalse(complete_bomb_ledger(bombs, 5, 2))
        bombs[0, 100] = ()  # len == 10 is not proof
        self.assertFalse(complete_bomb_ledger(bombs, 5, 2))
        self.assertFalse(complete_bomb_ledger(bombs, 5, None))

    def test_ledger_not_fixed_to_ten_bombs(self):
        for team_size, stock in ((1, 1), (3, 4), (7, 2)):
            bombs = {(s,n): () for s in range(team_size) for n in range(1,stock+1)}
            self.assertTrue(complete_bomb_ledger(bombs, team_size, stock))
            del bombs[team_size-1,stock]
            self.assertFalse(complete_bomb_ledger(bombs, team_size, stock))

    def test_evidence_stock_proof_does_not_relax_partial_or_own_stock(self):
        for cls in (EvidenceStockFinish, EvidenceCoverageFinish):
            p = policy(cls)
            for now in range(0, 1000, 10):
                self.assertIsNone(p.decide(now, p.total, own_inventory=0, team_empty=False))
            p.proven_team_empty = True
            self.assertIsNone(p.decide(1000, p.total, own_inventory=1, team_empty=False))
            self.assertIsNotNone(p.decide(1010, p.total, own_inventory=0, team_empty=False))

    def test_threshold_rounds_up(self):
        for cls in (CoverageFinish, Coverage92Finish, MarginalFinish):
            p = policy(cls)
            self.assertEqual(p.required, math.ceil(p.minimum_ratio * p.total))

    def test_partial_inventory_never_soft_submits(self):
        for cls in (CoverageFinish, Coverage92Finish, MarginalFinish):
            p = policy(cls)
            for now in range(0, 10000, 10):
                self.assertIsNone(p.decide(now, p.total, own_inventory=0, team_empty=False))

    def test_own_inventory_also_blocks(self):
        for cls in (CoverageFinish, Coverage92Finish, MarginalFinish):
            p = policy(cls)
            # team_empty is radio's monotone history, not a substitute for own stock.
            for now in range(0, 1000, 10):
                self.assertIsNone(p.decide(now, p.total, own_inventory=1, team_empty=False))

    def test_deadline_never_blocked_by_stock_or_peer(self):
        for cls in (CoverageFinish, Coverage92Finish, MarginalFinish):
            p = policy(cls)
            p.peer_best_known = p.total
            self.assertIsNotNone(p.decide(5030, 1, hard=True, own_inventory=2))
            self.assertIsNone(p.decide(5040, 1, hard=True))

    def test_peer_deferral_does_not_consume_attempt(self):
        p = policy()
        known = p.required
        p.peer_best_known = known + 1
        p.decide(3000, known, own_inventory=0, team_empty=True)
        self.assertIsNone(p.decide(4000, known, own_inventory=0, team_empty=True))
        self.assertFalse(p.attempted)
        p.peer_best_known = known
        self.assertIsNotNone(p.decide(4010, known, own_inventory=0, team_empty=True))

    def test_marginal_has_no_low_coverage_forced_cap(self):
        p = policy(MarginalFinish)
        known = p.required
        # Keep generating new wall patches, so information gain exceeds time cost.
        for now in range(3000, 4500, 10):
            self.assertIsNone(p.decide(now, known, own_inventory=0, team_empty=True,
                                     wall_patches=now * 10))
        self.assertLess(p.max_delay, 10000)

    def test_marginal_quiet_windows_can_stop(self):
        p = policy(MarginalFinish)
        reasons = [p.decide(now, p.required, own_inventory=0, team_empty=True)
                   for now in range(3000, 4000, 10)]
        self.assertEqual(sum(r is not None for r in reasons), 1)
        self.assertIn('saturation', next(r for r in reasons if r))

    def test_small_arenas_keep_exact_original_policy(self):
        for cls in (SafeCoverage88Drone, SafeCoverage92Drone, SafeMarginalDrone, SafeBudgetedDrone, SafeProtectedDrone):
            for width, height in ((1250,800), (1113,750), (1200,1199)):
                original = object()
                def fake_init(self, **kwargs):
                    self.grid = SimpleNamespace(width=width, height=height)
                    self.qualified_submission = original
                with patch.object(BaselineV2NBVElect2Drone, '__init__', fake_init):
                    d = cls()
                self.assertIs(d.qualified_submission, original)
                self.assertFalse(d._large_finish)
                with patch.object(BaselineV2NBVElect2Drone, '_maybe_submit', return_value='original') as call:
                    self.assertEqual(d._maybe_submit(123), 'original')
                    call.assert_called_once_with(123)

    def test_large_arenas_inject_strategy(self):
        for cls in (SafeCoverage88Drone, SafeCoverage92Drone, SafeMarginalDrone, SafeBudgetedDrone, SafeProtectedDrone):
            def fake_init(self, **kwargs):
                self.grid = SimpleNamespace(width=1660, height=1122)
                self.identifier = 0
                self._team_size = 5
                self.p = SimpleNamespace(resolution=8, cruise_speed=2.8)
                self._misc_data = SimpleNamespace(max_timestep_limit=5400)
                self.qualified_submission = None
            with patch.object(BaselineV2NBVElect2Drone, '__init__', fake_init):
                d = cls()
            self.assertIsInstance(d.qualified_submission, cls.FINISH_CLASS)
            self.assertTrue(d._large_finish)


if __name__ == '__main__':
    unittest.main()
