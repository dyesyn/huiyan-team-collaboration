"""Scheduled full messages keep immutable content without collect-time work."""
from types import SimpleNamespace
import unittest
import numpy as np
from swarm_rescue.solutions.observed_exchange_checks import make_grid
from swarm_rescue.solutions.components.full_exchange import merge_full
from swarm_rescue.solutions.scheduled_full_exchange_drone import ScheduledFullExchangeWire


class ScheduledChecks(unittest.TestCase):
    def test_one_prepare_yields_one_complete_message_and_no_collect_work(self):
        a, b = make_grid(0), make_grid(1)
        a.classify(np.arange(100, 800), 1, 20, 0)
        class Native:
            calls = 0
            def prepare(self, *args, **kwargs):self.calls += 1
            def message(self):return ('team-v2', 0, self.calls, (), (), (), (), (), (), ())
        native = Native()
        owner = SimpleNamespace(identifier=0, _team_size=5, grid=a)
        protocol = SimpleNamespace(packet=lambda now:dict(nodes=[]))
        wire = ScheduledFullExchangeWire(native, protocol, owner)
        self.assertEqual(wire.message()[0], 'full-exchange-idle')
        wire.prepare(24)
        old = wire.message()
        a.classify([920], 2, 26, 0)
        self.assertEqual(wire.message()[0], 'full-exchange-idle')
        self.assertEqual(native.calls, 1)
        self.assertEqual(merge_full(b, old[5], old[6], 27, 5, 0)[0], 700)
        self.assertEqual(b.state.ravel()[920], 0)
        wire.prepare(28)
        current = wire.message()
        self.assertEqual(merge_full(b, current[5], current[6], 29, 5, 0)[0], 1)
        self.assertEqual(b.state.ravel()[920], 2)
        self.assertEqual(native.calls, 2)


if __name__ == '__main__':unittest.main()
