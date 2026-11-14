"""Meaningful migration contracts; run python -m ...boundary_checks."""
import json
import pickle
from types import SimpleNamespace
import unittest

import numpy as np

from swarm_rescue.solutions.components.boundary_reactive import (
    BoundaryPlanner, BoundaryProtocol, BoundaryWire, measured_free_cells, observed_boundary,
)
from swarm_rescue.solutions.components.frontier_planner import GridSnapshot, line_is_clear
from swarm_rescue.solutions.components.placement import BombDeployment
from swarm_rescue.solutions.experiment_parameters import Parameters


class BoundaryContracts(unittest.TestCase):
    def test_isolated_and_unreachable_debt_prevents_closure(self):
        state = np.full((20, 20), 2, np.uint8)
        state[2:5, 2:5] = 1
        self.assertTrue(observed_boundary(state)['complete'])
        state[15, 15] = 1
        state[15, 16] = 0
        cert = observed_boundary(state)
        self.assertFalse(cert['complete'])
        self.assertEqual(cert['open_edges'], 1)
        state[15, 16] = 3
        self.assertTrue(observed_boundary(state)['complete'])
        self.assertFalse(observed_boundary(np.zeros_like(state))['complete'])

    def test_max_range_never_invents_navigation_beyond_sensor(self):
        state = np.zeros((100, 100), np.uint8)
        snapshot = GridSnapshot(state, 8., 800, 800)
        cells = measured_free_cells(snapshot, [0., 0.], 0., np.linspace(-np.pi, np.pi, 181),
                                    np.full(181, 230.))
        points = np.array([snapshot.world(divmod(int(c), 100)) for c in cells])
        self.assertLess(np.linalg.norm(points, axis=1).max(), 230.)
        self.assertEqual(np.count_nonzero(state), 0)

    def test_claims_and_failed_visits_preserve_last_boundary(self):
        state = np.full((60, 60), 2, np.uint8)
        state[10:50, 10:50] = 1
        state[15:45, 48:50] = 0
        grid = SimpleNamespace(state=state, width=480, height=480,
                               p=SimpleNamespace(resolution=8, lidar_range=230.))
        # Non-finite scan: paths must rely only on the provided known map.
        obs = SimpleNamespace(lidar=np.full(181, np.nan))
        review = SimpleNamespace(mask=np.zeros_like(state, bool))
        planner = BoundaryPlanner(2)
        craft = np.array([0., 0., 0., 0., 0.])
        claims = [dict(id=0, target=[136., 0.])]
        before = state.copy()
        path = planner.plan(grid, craft, obs, np.linspace(-np.pi,np.pi,181), 120, review,
                            claims=claims)
        self.assertTrue(path)
        self.assertGreater(planner.certificate['open_edges'], 0)
        edges = planner.certificate['open_edges']
        planner.invalidate(121, 'no_motion_progress')
        self.assertTrue(planner.plan(grid, craft, obs, np.linspace(-np.pi,np.pi,181), 122,
                                     review, claims=claims))
        self.assertEqual(planner.certificate['open_edges'], edges)
        np.testing.assert_array_equal(state, before)

    def test_route_never_cuts_known_corner(self):
        state = np.ones((5,5), bool)
        state[1,2] = False
        self.assertFalse(line_is_clear(state, (1,1), (2,2)))

    def test_relay_keeps_source_clock_and_lease_expires(self):
        d = SimpleNamespace(identifier=1, _team_size=5)
        protocol = BoundaryProtocol(d)
        row = dict(id=0, stamp=10, position=[0.,0.], velocity=[1.,0.],
                   known=7, inventory=2, target=[30.,0.], kind='explore', expires=100)
        protocol.receive(dict(nodes=[row]), 2, 20)
        protocol.receive(dict(nodes=[row]), 3, 99)
        self.assertEqual(protocol.nodes[0]['stamp'], 10)
        self.assertEqual(len(protocol.claims(99)), 1)
        self.assertEqual(len(protocol.claims(101)), 0)
        self.assertEqual(protocol.counts['reports_received'], 1)
        # Historical pose still available, without pretending it is fresh.
        self.assertIn(0, protocol.nodes)

    def test_wire_snapshots_are_bounded_and_not_repeated(self):
        class Native:
            received_packets = 0
            def prepare(self, *a, **kw): self.outgoing = ('native', 0)
            def message(self): return self.outgoing
            def receive(self, messages, now): self.received_packets += 1
        protocol = BoundaryProtocol(SimpleNamespace(identifier=0,_team_size=5))
        protocol.nodes[0] = dict(id=0, stamp=10, position=[0,0], velocity=[0,0],
            known=1, target=None, expires=100, inventory=2, closed=False, kind='hold')
        wire = BoundaryWire(Native(), protocol)
        wire.prepare(10)
        message = wire.message()
        saved = pickle.dumps(message)
        protocol.nodes[0]['position'][0] = 99
        self.assertEqual(pickle.dumps(message), saved)
        self.assertLessEqual(len(saved), 32768)
        self.assertEqual(wire.message()[0], 'boundary-idle')

    def test_placement_requires_inventory_confirmation_and_low_pulse(self):
        deploy = BombDeployment(0, Parameters())
        obs = SimpleNamespace(position=np.array([1.,2.]))
        self.assertIsNone(deploy.confirm(2))
        command = dict(place_bomb=0)
        deploy.apply(command, obs, 100, 2, False, lambda *_: True)
        self.assertEqual(command['place_bomb'], 1)
        self.assertIsNone(deploy.confirm(2))
        self.assertEqual(deploy.successes, 0)
        command = dict(place_bomb=0)
        deploy.apply(command, obs, 101, 2, False, lambda *_: True)
        self.assertEqual(command['place_bomb'], 0)
        self.assertEqual(deploy.confirm(1), (0,1,100,(1.,2.)))
        self.assertEqual(deploy.successes, 1)


if __name__ == '__main__':
    unittest.main()
