"""A negative visibility result must never authorize an occupied release cell."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np
from swarm_rescue.solutions.free_site_task_drone import FreeSiteTaskDrone
from swarm_rescue.solutions.observed_exchange_checks import make_grid


class Probe(FreeSiteTaskDrone):
    def __init__(self):
        self.grid = make_grid()
        self.station_gate = SimpleNamespace(forbidden=Mock(return_value=False))
        self.radio = SimpleNamespace(bombs={})
        self.intents = SimpleNamespace(blocking=lambda now:())
        self.rejected_sites = []
        self.consistency_counts = Counter()


class FreeSiteChecks(unittest.TestCase):
    def test_only_free_and_not_visible_is_an_eligible_center(self):
        d = Probe();r, c, _ = d.grid.indices(0., 0.)
        for value in [0, 2, 3]:
            d.grid.state[int(r), int(c)] = value
            self.assertFalse(d._site_allowed([0., 0.], 20))
        d.grid.state[int(r), int(c)] = 1
        self.assertTrue(d._site_allowed([0., 0.], 20))
        d.station_gate.forbidden.return_value = True
        self.assertFalse(d._site_allowed([0., 0.], 20))

    def test_uncertified_current_cell_never_reaches_the_pulse_pipeline(self):
        d = Probe();before = d.grid.state.copy()
        obs = SimpleNamespace(position=np.zeros(2))
        self.assertFalse(d._choose_bomb_site(obs, 20))
        self.assertEqual(d.consistency_counts['uncertified_actual_release_blocked'], 1)
        d.station_gate.forbidden.assert_not_called()
        np.testing.assert_array_equal(d.grid.state, before)


if __name__ == '__main__':unittest.main()
