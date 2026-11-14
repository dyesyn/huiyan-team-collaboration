"""Station placement gates remain active through both controller compositions."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np
from swarm_rescue.solutions.station_zone_drone import StationZoneMixin, StationZoneDrone
from swarm_rescue.solutions.station_scheduled_drone import StationScheduledDrone
from swarm_rescue.solutions.scheduled_full_exchange_drone import ScheduledLowObservationDrone
from swarm_rescue.solutions.station_zone_checks import grid_for


class Host:
    def __init__(self):
        state = np.ones((20, 40), np.uint8);state[8:11, 2:5] = 3
        self.grid = grid_for(state)
        self.wall_value = SimpleNamespace(final=lambda *a, **k:dict(remaining=50., total=50.))
        self.local_key = 'a';self.missions = SimpleNamespace(records={})
        self.intents = SimpleNamespace(finish=Mock())
        self.closed = [];self.pulse_queries = 0
    def _close_local(self, now, reason):self.closed.append((now, reason))
    def _placement_task_impl(self, obs, now):return ['base producer']
    def _choose_bomb_site(self, obs, now):self.pulse_queries += 1;return True
    def diagnostics(self):return dict(base=True)


class Probe(StationZoneMixin, Host):pass


class CompositionChecks(unittest.TestCase):
    def test_real_compositions_keep_the_same_gate_and_new_policy(self):
        self.assertTrue(issubclass(StationZoneDrone, StationZoneMixin))
        self.assertTrue(issubclass(StationScheduledDrone, ScheduledLowObservationDrone))
        self.assertIs(StationScheduledDrone._choose_bomb_site, StationZoneMixin._choose_bomb_site)

    def test_visible_site_has_no_value_and_cannot_reach_pulse_decision(self):
        d = Probe();obs = SimpleNamespace(position=np.array([0., 0.]))
        before = d.grid.state.copy()
        self.assertEqual(d.wall_value.final(d.grid, obs, (), 20)['remaining'], 0.)
        self.assertFalse(d._choose_bomb_site(obs, 20))
        self.assertEqual(d.pulse_queries, 0)
        np.testing.assert_array_equal(d.grid.state, before)

    def test_active_visible_task_is_cancelled_and_intent_released(self):
        d = Probe();d.missions.records['a'] = SimpleNamespace(status='active', task=SimpleNamespace(target=[0., 0.]))
        obs = SimpleNamespace(position=np.array([0., 0.]))
        self.assertEqual(d._placement_task_impl(obs, 20), ['base producer'])
        self.assertEqual(d.closed, [(20, 'station_visibility_veto')])
        d.intents.finish.assert_called_once_with('cancelled', 20)

    def test_occluded_site_preserves_value_and_original_release_decision(self):
        d = Probe();d.grid.state[:, 18] = 2
        obs = SimpleNamespace(position=np.array([0., 0.]))
        self.assertEqual(d.wall_value.final(d.grid, obs, (), 20)['remaining'], 50.)
        self.assertTrue(d._choose_bomb_site(obs, 20))
        self.assertEqual(d.pulse_queries, 1)


if __name__ == '__main__':unittest.main()
