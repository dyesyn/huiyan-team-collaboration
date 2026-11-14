"""Counterexamples for site geometry, invalidated history and motion identity."""
from collections import Counter, deque
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np
from swarm_rescue.solutions.task_consistent_drone import TaskConsistentDrone, release_geometry
from swarm_rescue.solutions.components.task_consistency import (
    ConsistentBoundaryPlanner, SpatialProgressExecutor, EligibleOpportunityTiming,
)
from swarm_rescue.solutions.components.frontier_planner import frontier_mask
from swarm_rescue.solutions.components.placement_intents import PlacementIntents
from swarm_rescue.solutions.components.mission_manager import MissionManager, NavigationTask
from swarm_rescue.solutions.experiment_parameters import Parameters
from swarm_rescue.solutions.observed_exchange_checks import make_grid


class ConsistencyChecks(unittest.TestCase):
    def test_surface_center_geometry_has_the_same_standoff_in_each_direction(self):
        for direction in [np.array([1., 0.]), np.array([0., -1.])]:
            target, center = release_geometry(np.zeros(2), 100. * direction)
            np.testing.assert_array_equal(center, 82. * direction)
            np.testing.assert_array_equal(target, 98. * direction)
            self.assertEqual(np.linalg.norm(target - center), 16.)

    def test_finish_accepted_wall_speckle_not_a_task_but_real_unknown_remains(self):
        s = np.ones((60, 90), np.uint8)
        s[12:38, 12:38] = 2;s[16:34, 16:34] = 0;s[16, 20:25] = 1
        s[:, 80:] = 0
        before = s.copy();grid = SimpleNamespace(state=s, p=SimpleNamespace(resolution=8))
        planner = ConsistentBoundaryPlanner(0);mask = planner.frontier_candidates(grid)
        self.assertTrue(frontier_mask(s)[16, 22])
        self.assertFalse(mask[16, 22]);self.assertTrue(mask[:, 79].any())
        np.testing.assert_array_equal(s, before)

    def test_forty_pixel_opening_retains_tasks(self):
        s = np.ones((50, 70), np.uint8);s[:, 35:] = 0;s[:, 34] = 2;s[22:27, 31:39] = 1
        grid = SimpleNamespace(state=s, p=SimpleNamespace(resolution=8))
        self.assertTrue(ConsistentBoundaryPlanner(0).frontier_candidates(grid).any())

    def test_replanning_same_goal_keeps_stall_detection(self):
        executor = SpatialProgressExecutor(0, 5, Parameters());first = None
        for now in range(60):
            executor.command(np.zeros(5), [[0., 0.], [100., 0.]], now, f'plan:{now // 15}')
            if executor.failure and first is None:first = now
        self.assertEqual(first, 23)

    def test_meaningful_new_goal_gets_its_own_progress_window(self):
        executor = SpatialProgressExecutor(0, 5, Parameters())
        for now in range(20):executor.command(np.zeros(5), [[0., 0.], [100., 0.]], now, 'a')
        executor.command(np.zeros(5), [[0., 0.], [200., 0.]], 20, 'b')
        self.assertFalse(executor.failure);self.assertEqual(len(executor.progress), 1)

    def test_illegal_site_is_not_an_artificial_zero_sample(self):
        legal = {0: True}
        timing = EligibleOpportunityTiming(lambda p, now:legal[0], lambda:[0., 0.], lambda:(), lambda p, now:1000.)
        timing.threshold(100, 2, 1000, 1000, 1000.)
        self.assertEqual(list(timing.history), [1000.])
        legal[0] = False
        for now in [124, 148, 172]:timing.threshold(now, 2, 1000, 1000, 0.)
        self.assertEqual(list(timing.history), [])
        self.assertEqual(timing.counts['ineligible_history_removed'], 1)
        self.assertEqual(timing.last['historical'], 0.)

    def test_confirmed_coverage_cannot_leave_an_old_high_value_threshold(self):
        token = [0];marginal = [3000.]
        timing = EligibleOpportunityTiming(lambda p, now:True, lambda:[0., 0.],
            lambda:token[0], lambda p, now:marginal[0])
        timing.threshold(100, 2, 1000, 1000, 3000.)
        token[0] = 1;marginal[0] = 0.
        timing.threshold(124, 1, 500, 1000, 200.)
        self.assertEqual(list(timing.history), [200.])

    def test_invalidated_contact_releases_actual_intent(self):
        manager = MissionManager();task = NavigationTask('a', 'test', 'placement', [100., 0.], 200., 100., 1, 200, 200)
        record = manager.offer(task, 1);manager.tick(1)
        intents = PlacementIntents(0, 5);intents.declare([82., 0.], 2)
        owner = SimpleNamespace(direct_targets={'a':dict(release_center=[82., 0.])}, intents=intents,
            _close_local=lambda now, reason:manager.cancel('a', now, reason), rejected_sites=[],
            consistency_counts=Counter(), consistency_events=deque())
        TaskConsistentDrone._cancel_contact(owner, record, 3, 'release_site_invalidated')
        self.assertEqual(record.status, 'cancelled')
        self.assertEqual(intents.own[6], 'cancelled');self.assertFalse(intents.active(3))
        self.assertTrue(owner.consistency_events[-1]['had_active_intent'])

    def test_old_invalidated_attempt_totals_do_not_disable_new_bounded_legal_task(self):
        grid = make_grid();r, c, _ = grid.indices(100., 0.)
        grid.classify([int(r) * grid.cols + int(c)], 2, 10, 0)
        gain = dict(remaining=2000., confirmed_remaining=2000., total=2000.)
        obs = SimpleNamespace(position=np.zeros(2), heading=0., lidar=np.array([100.]))
        timing = EligibleOpportunityTiming(lambda p, now:True, lambda:[82., 0.], lambda:(), lambda p, now:2000.)
        owner = SimpleNamespace(placement_obs=None, carried_bombs_count=lambda:2, opportunity=timing,
            _misc_data=SimpleNamespace(max_timestep_limit=2000), rejected_sites=[], missions=MissionManager(),
            local_key=None, resource_critical=False, remaining_budget=1000, local_next=0, last_portfolio=0,
            grid=grid, radio=SimpleNamespace(bombs={}), p=SimpleNamespace(lidar_range=230., no_hit_margin=6.),
            portfolio_angles=np.array([0.]), _site_allowed=lambda p, now:True,
            consistency_counts=Counter(), consistency_events=deque(),
            wall_value=SimpleNamespace(value=lambda p:2000., final=lambda *a:dict(gain), scale=1000.),
            local_attempts=99, local_spent=9999, local_sequence=0, identifier=0,
            direct_targets={}, direct_counts=Counter(), direct_events=deque())
        tasks = TaskConsistentDrone._placement_task_impl(owner, obs, 100)
        self.assertEqual(len(tasks), 1);self.assertEqual(tasks[0].max_active, 160)
        self.assertEqual(tasks[0].deadline, 312)
        self.assertEqual(owner.direct_targets[owner.local_key]['release_center'], (82., 0.))


if __name__ == '__main__':unittest.main()
