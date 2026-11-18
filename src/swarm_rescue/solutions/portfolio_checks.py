"""Checks for the bomb release window.

The window is the only part of the portfolio policy that is about *when* rather
than *where*, so it is worth pinning with numbers: the recorded replays show a
bomb spent on a young map is worth a fraction of the same bomb spent later
(Map06 40.1/100 reachable at step 300 against 83.4 at 2400; Map08 8.7 against
69.1), and the old policy spent its stock inside the first 400 steps because
the gate was relative to the field maximum of that moment.
"""
import math
import unittest
from types import SimpleNamespace

from swarm_rescue.solutions.components.opportunity_portfolio import PortfolioTiming


def timing(knowledge=0., now=0, remaining=2000.):
    subject = PortfolioTiming()
    subject.field = SimpleNamespace(known_fraction=knowledge, remaining=None)
    subject.initial_inventory = 2
    subject.limit = 5400
    return subject


class Checks(unittest.TestCase):
    def test_a_young_map_does_not_allow_release(self):
        # 300 of a 2160-step usable round: the ceiling at that moment is 40/100
        # on Map06 and 8.7/100 on Map08, both far below what the same bombs are
        # worth once the map is known.
        subject = timing(knowledge=.10)
        self.assertFalse(subject.release_open(300, 1860))
        self.assertLess(subject.release_progress(300, 1860), 1.)

    def test_knowledge_alone_opens_the_window(self):
        subject = timing(knowledge=PortfolioTiming.RELEASE_KNOWLEDGE)
        # Only 7 % of the budget spent, yet the map is known well enough that a
        # bomb's value is measured against the map rather than against a corner.
        self.assertTrue(subject.release_open(400, 5000))

    def test_budget_alone_opens_the_window(self):
        # A map that stays poorly known must still get its bombs spent; the
        # budget reaching its tail is the fallback signal.
        subject = timing(knowledge=.05)
        self.assertTrue(subject.release_open(900, 200))
        self.assertFalse(subject.release_open(700, 900))

    def test_an_unknown_horizon_never_gates(self):
        # No step or wall-clock limit: gating would be a guess, so do not gate.
        self.assertTrue(timing(knowledge=0.).release_open(10, math.inf))

    def test_an_unknown_horizon_never_counts_as_the_tail(self):
        # math.inf <= .22*(now+inf) is True, so the tail rule needs an explicit
        # finiteness guard or it fires on the very first frame.
        subject = timing(knowledge=0.)
        subject.decide(12, 2, math.inf, 2112., 5000., 5000., True)
        self.assertNotEqual(subject.last.get('reason'), 'tail_spend')

    def test_the_drop_itself_is_gated_not_just_the_offer(self):
        # Map06 released eight of ten bombs at step 108-264 through the
        # standing-spot path even after the offer path was gated, so the window
        # has to sit on ``decide`` -- the call that actually lowers the edge.
        subject = timing(knowledge=.10)
        self.assertFalse(subject.decide(200, 2, 1940., 2112., 5000., 5000., True))
        self.assertEqual(subject.last['reason'], 'release_window')
        # ... and it opens on its own once the budget is far enough along.
        subject = timing(knowledge=.10)
        self.assertTrue(subject.decide(1260, 2, 880., 2112., 5000., 5000., True))

    def test_a_field_that_cannot_report_knowledge_is_not_gated(self):
        # Older policies share this timing object through a different field;
        # they must keep their old behaviour rather than silently stop bombing.
        subject = PortfolioTiming()
        self.assertTrue(subject.decide(300, 2, 1900., 2112., 5000., 5000., True))

    def test_the_window_opens_once_and_stays_open(self):
        # Remaining budget shrinks with the step counter, the way a real round
        # reports it; the transition must be a single step and must not revert.
        subject = timing(knowledge=.10)
        states = []
        for now in range(0, 2100, 25):
            states.append(subject.release_open(now, max(0., 2160.-now)))
        opened = [i for i, state in enumerate(states) if state]
        self.assertTrue(opened, 'the window never opened inside the round')
        self.assertTrue(all(states[i] for i in range(opened[0], len(states))))
        earliest = 25*opened[0]
        self.assertGreater(earliest, 1000, 'released before half the budget was gone')
        self.assertLess(earliest, 1600, 'released too late to spend two bombs')


class IntentChecks(unittest.TestCase):
    def test_a_silent_drone_still_releases(self):
        # Inside a NO_COM_ZONE no packet leaves the drone, so ``broadcasts`` stays
        # at 0 forever. Requiring two of them held four of Map06's five drones
        # for the whole round without placing a single bomb.
        from swarm_rescue.solutions.components.placement_intents import PlacementIntents

        intents = PlacementIntents(0, 5)
        intents.declare((0., 0.), 100)
        self.assertEqual(intents.broadcasts, 0)
        self.assertFalse(intents.ready(104), 'released before any grace at all')
        self.assertFalse(intents.ready(110), 'silent grace is two settle windows')
        self.assertTrue(intents.ready(116), 'a silent drone never got to release')
        self.assertFalse(intents.ready(200), 'released on an expired intent')

    def test_a_heard_drone_keeps_the_short_rule(self):
        from swarm_rescue.solutions.components.placement_intents import PlacementIntents

        intents = PlacementIntents(0, 5)
        intents.declare((0., 0.), 100)
        intents.broadcasts = 2
        self.assertFalse(intents.ready(104))
        self.assertTrue(intents.ready(108), 'two broadcasts should be enough after 8 steps')


if __name__ == '__main__':
    unittest.main(verbosity=2)