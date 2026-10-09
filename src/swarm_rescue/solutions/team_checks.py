"""Critical provenance, event termination and safety checks; no physics setup."""
import unittest
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
from swarm_rescue.solutions.experiment_mapping import ExplorationMap, WALL
from swarm_rescue.solutions.team_parameters import DEFAULTS
from swarm_rescue.solutions.team_radio import TeamRadio
from swarm_rescue.solutions.team_evidence import WallEvidence
from swarm_rescue.solutions.team_behavior import TeamBehavior


class Checks(unittest.TestCase):
    def radios(self, count=4):
        result = []
        for sid in range(count):
            grid = ExplorationMap((800, 600), DEFAULTS)
            evidence = WallEvidence(sid, grid, DEFAULTS, count)
            result.append(TeamRadio(sid, grid, DEFAULTS, evidence, count))
        return result

    def pump(self, radios, start, stop, neighbors):
        for now in range(start, stop):
            packets = [r.message() for r in radios]
            for sid, radio in enumerate(radios):
                radio.receive([(None, packets[peer]) for peer in neighbors[sid]], now)
                radio.prepare(now, (sid * 200., 0.), 0, velocity=(1., 0.))

    def observe(self, radio, now=10):
        radio.grid.observe((0., 0.), 0., np.array([80., 100.]), np.array([0., .5]), [], now, radio.identifier)
        radio.evidence.record(now)

    def test_chain_cycle_complete_and_stop(self):
        radios = self.radios()
        self.observe(radios[0])
        radios[0]._originate(10)
        self.pump(radios, 10, 220, [[1, 3], [0, 2], [1, 3], [0, 2]])
        for radio in radios:
            self.assertEqual(radio.grid.known_count, radios[0].grid.known_count)
            self.assertFalse(radio.pending)
        previous = sum(r.sent_tiles for r in radios)
        self.pump(radios, 220, 300, [[1, 3], [0, 2], [1, 3], [0, 2]])
        self.assertEqual(previous, sum(r.sent_tiles for r in radios))
        self.assertIsNone(radios[0].debt_since)

    def test_reconnection_repairs_history(self):
        radios = self.radios(2)
        self.observe(radios[0])
        radios[0]._originate(10)
        self.pump(radios, 10, 90, [[], []])
        self.assertEqual(radios[1].grid.known_count, 0)
        self.pump(radios, 90, 210, [[1], [0]])
        self.assertEqual(radios[1].grid.known_count, radios[0].grid.known_count)
        self.assertIsNone(radios[0].debt_since)

    def test_superseding_event_keeps_information_age_and_rejects_old_ack(self):
        radios = self.radios(2)
        source, peer = radios
        self.observe(source)
        source._originate(10)
        old = source.events[0]
        source._originate(130)
        self.assertEqual(source.debt_since, 10)
        peer.events[0] = old
        peer.prepare(130, (0., 0.), 0)
        source.receive([(None, peer.message())], 131)
        self.assertEqual(source.debt_since, 10)
        self.pump(radios, 132, 230, [[1], [0]])
        self.assertIsNone(source.debt_since)
        self.assertLessEqual(len(source.events), 2)

    def test_snapshot_bytes_are_stable(self):
        source = self.radios(2)[0]
        self.observe(source)
        source._originate(10)
        payload = next(iter(source.events[0][2].values()))
        raw = payload[1]
        source.grid.state[:] = 0
        self.assertEqual(payload[1], raw)
        self.assertTrue(any(raw))

    def test_relay_does_not_add_independent_wall_evidence(self):
        a, b, c = self.radios(3)
        self.observe(a)
        original = a.evidence.packet(10)
        b.evidence.merge(original, 11)
        c.evidence.merge(b.evidence.packet(11), 12)
        c.evidence.merge(original, 13)
        self.assertFalse(np.any(c.evidence.confirmed_mask(13)))
        self.observe(b, 14)
        c.evidence.merge(b.evidence.packet(14), 15)
        self.assertTrue(np.any(c.evidence.confirmed_mask(15)))
        self.assertEqual({source for source, _ in c.evidence.blocks}, {0, 1})

    def test_single_drone_does_not_wait_for_ack(self):
        source = self.radios(1)[0]
        self.observe(source)
        source.prepare(10, (0., 0.), 0)
        self.assertIsNone(source.debt_since)

    def test_emergency_and_missing_sensor_cannot_be_overridden(self):
        team = TeamBehavior(0, DEFAULTS)
        ordinary = {'forward': -.5, 'lateral': 0., 'rotation': 0., 'grasper': 0, 'place_bomb': 0}
        for mode in ('emergency', 'escape', 'avoid', 'sensor_missing'):
            result = team.command(None, None, None, None, 500, None, (), ordinary, mode)
            self.assertIs(result, ordinary)

    def test_only_small_unsupported_wall_islands_are_filtered(self):
        source = self.radios(2)[0]
        source.evidence.p = replace(DEFAULTS, island_filter_enabled=True)
        grid = source.grid
        grid.state[3, 3] = WALL
        grid.state[20, 20:28] = WALL
        result = source.evidence.submission(10)
        self.assertFalse(result[24:32, 24:32].any())
        self.assertTrue(result[160:168, 160:224].any())
        self.assertEqual(result.shape, (600, 800))
        self.assertEqual(set(np.unique(result)), {0, 1})


if __name__ == '__main__':
    unittest.main(verbosity=2)
