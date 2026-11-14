"""Single-sample promotion keeps correlation, hysteresis and semantic guards."""
import unittest
import numpy as np
from swarm_rescue.solutions.observed_exchange_checks import make_grid


def lowered_grid():
    grid = make_grid()
    grid.WALL_THRESHOLD = grid.WALL_EVIDENCE
    grid.FREE_THRESHOLD = grid.FREE_EVIDENCE
    return grid


class LowObservationChecks(unittest.TestCase):
    def sample(self, grid, cell, value, now):
        return grid.accumulate([cell], [value], np.zeros(2), 0., now, 0)

    def test_single_local_ray_promotes_both_fact_and_source(self):
        for value in [1, 2]:
            old, low = make_grid(), lowered_grid()
            self.sample(old, 120, value, 20)
            self.sample(low, 120, value, 20)
            self.assertEqual(old.state.ravel()[120], 0)
            self.assertEqual(low.state.ravel()[120], value)
            self.assertEqual(low.origin_support.values[0].ravel()[120], value)
            self.assertEqual(low.origin_support.clocks[0].ravel()[120], 20)
            self.assertEqual(low.known_count, 1)
            self.assertEqual(old.WALL_THRESHOLD, 1.25)

    def test_correlated_ray_does_not_add_sample_or_version(self):
        g = lowered_grid();self.sample(g, 120, 1, 20)
        odds = float(g.log_odds.ravel()[120]);version = g.origin_support.local_version
        self.sample(g, 120, 1, 21)
        self.assertEqual(float(g.log_odds.ravel()[120]), odds)
        self.assertEqual(g.origin_support.local_version, version)
        self.assertEqual(g.known_count, 1)

    def test_reversal_still_requires_accumulated_contradiction(self):
        g = lowered_grid();self.sample(g, 120, 2, 20)
        self.sample(g, 120, 1, 40)
        self.assertEqual(g.state.ravel()[120], 2)
        for now in [60, 80, 100]:self.sample(g, 120, 1, now)
        self.assertEqual(g.state.ravel()[120], 1)

    def test_explicit_nonwall_obstacle_is_protected(self):
        g = lowered_grid();g.classify([120], 3, 20, 0)
        for now in range(40, 200, 20):self.sample(g, 120, 1, now)
        self.assertEqual(g.state.ravel()[120], 3)


if __name__ == '__main__':unittest.main()
