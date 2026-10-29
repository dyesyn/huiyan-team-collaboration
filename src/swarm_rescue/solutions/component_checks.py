"""Regression checks against preserved baseline methods, without a display."""
import ast
from dataclasses import replace
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from swarm_rescue.solutions.components.mapping import RadarMapping
from swarm_rescue.solutions.components.placement import AlongRoutePlacement, BombDeployment
from swarm_rescue.solutions.components.submission import SubmissionPolicy
from swarm_rescue.solutions.experiment_mapping import ExplorationMap
from swarm_rescue.solutions.experiment_motion import Measurements
from swarm_rescue.solutions.team_parameters import DEFAULTS
from swarm_rescue.solutions.team_evidence import WallEvidence


def baseline_method(name):
    """Execute the actual old method, avoiding physics/UI module imports."""
    path = Path(__file__).with_name('my_place_drone.py')
    cls = next(node for node in ast.parse(path.read_text()).body
               if isinstance(node, ast.ClassDef) and node.name == 'MyPlaceDrone')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == name)
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    namespace = {'math': math, 'np': np}
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace[name]


class Checks(unittest.TestCase):
    def test_radar_updates_match_baseline_with_noise_and_missing_values(self):
        old = ExplorationMap((813, 617), DEFAULTS)
        new = RadarMapping((813, 617), DEFAULTS)
        rng = np.random.default_rng(341)
        angles = np.linspace(-math.pi, math.pi, 181)
        for now in range(3, 123, 3):
            lidar = rng.uniform(15, 320, len(angles))
            lidar[:4] = (np.nan, np.inf, -1, 0)
            obs = Measurements(rng.uniform(-100, 100, 2), float(rng.uniform(-math.pi, math.pi)),
                               np.zeros(2), None, lidar, [])
            old.observe(obs.position, obs.heading, obs.lidar, angles, [], now, 0)
            new.update(obs, angles, now, 0)
        for field in ('state', 'stamp', 'source'):
            np.testing.assert_array_equal(getattr(old, field), getattr(new, field))
        #self.assertEqual(old.known_count, new.known_count)
        evidence = WallEvidence(0, new, DEFAULTS, 5)
        np.testing.assert_array_equal(old.submission(), new.build_submission(123, evidence))
        new.update(Measurements(), angles, 126, 0)
        np.testing.assert_array_equal(old.state, new.state)

    def test_placement_decision_matches_actual_old_method(self):
        rng = np.random.default_rng(622)
        old = SimpleNamespace(p=DEFAULTS, radio=SimpleNamespace(bombs={}))
        choose = baseline_method('_choose_bomb_site')
        strategy = AlongRoutePlacement()
        for now in range(180):
            known = [tuple(rng.uniform(-150, 150, 2)) for _ in range(now % 4)]
            old.radio.bombs = {i: (0, i, now, p) for i, p in enumerate(known)}
            lidar = rng.uniform(25 if now % 3 else 35, 320, 181)
            if now % 5 == 0:
                lidar[:60] = np.nan
            obs = Measurements(rng.uniform(-150, 150, 2), .4,
                               rng.uniform(-4, 4, 2), None, lidar, [])
            if now % 7 == 0:
                obs.position = None
            if now % 11 == 0:
                obs.semantic = [SimpleNamespace(distance=30., angle=.3,
                                  entity_type=SimpleNamespace(name='BOMB'))]
            self.assertEqual(choose(old, obs, now), strategy.choose_site(obs, now, DEFAULTS, known))

    def test_pulses_events_retries_and_counts_match_baseline(self):
        p = replace(DEFAULTS, bomb_retry_steps=2)
        inventory = [2]
        old = SimpleNamespace(p=p, identifier=2, _prev_place_cmd=0, _last_attempt=-10000,
                              _attempt=None, _initial_inventory=None, _inventory=None,
                              bomb_attempts=0, bomb_successes=0,
                              radio=SimpleNamespace(bombs={}, zero_inventory=set()),
                              carried_bombs_count=lambda: inventory[0], grasped_bombs=lambda: [],
                              _choose_bomb_site=lambda obs, now: True)
        deploy = BombDeployment(2, p)
        confirm, apply = baseline_method('_confirm_placement'), baseline_method('_try_place_bomb')
        events = {}
        obs = Measurements(position=np.array([10., 20.]))
        for now in range(20):
            if now in (8, 14):
                inventory[0] -= 1
            confirm(old, now)
            event = deploy.confirm(inventory[0])
            if event:
                events[event[0], event[1]] = event
            old_cmd, new_cmd = {'place_bomb': 0}, {'place_bomb': 0}
            apply(old, old_cmd, obs, now)
            deploy.apply(new_cmd, obs, now, inventory[0], [], old._choose_bomb_site)
            self.assertEqual(old_cmd, new_cmd)
            self.assertEqual(old.bomb_attempts, deploy.attempts)
            self.assertEqual(old.bomb_successes, deploy.successes)
            self.assertEqual(old.radio.bombs, events)
        self.assertEqual(deploy.successes, 2)

    def reason(self, **changes):
        args = dict(p=DEFAULTS, now=1000, step_limit=2000, wall_limit=90.,
                    elapsed_walltime=1., all_bombs=True, known_count=900,
                    cell_count=1000, recent_gain=20, elected=True, rendezvous_until=0)
        args.update(changes)
        return SubmissionPolicy.reason(**args)

    def test_coverage_waits_for_time_inventory_and_handoff(self):
        self.assertEqual(self.reason(), 'coverage threshold')
        for values in ({'now': 999}, {'all_bombs': False}, {'elected': False}, {'rendezvous_until': 1100}):
            self.assertIsNone(self.reason(**values))

    def test_stagnation_has_coverage_floor(self):
        self.assertIsNone(self.reason(known_count=649, recent_gain=0))
        #self.assertEqual(self.reason(known_count=650, recent_gain=0), 'low recent exploration gain')

    def test_hard_limits_do_not_wait_for_inventory_or_coordination(self):
        self.assertEqual(self.reason(now=1860, elected=False, all_bombs=False), 'timestep emergency fallback')
        self.assertEqual(self.reason(now=1720, all_bombs=False), 'coordinated timestep fallback')
        self.assertEqual(self.reason(elapsed_walltime=81, elected=False, all_bombs=False), 'walltime emergency reserve')


if __name__ == '__main__':
    unittest.main(verbosity=2)
