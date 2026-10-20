"""Delivery seams: fact/output isolation, measured waivers and discovery value."""
import types
import unittest
import numpy as np

from swarm_rescue.solutions.components.probability_mapping import ProbabilityMapping
from swarm_rescue.solutions.components.wall_review import Review
from swarm_rescue.solutions.components.submission_output import submission_grid
from swarm_rescue.solutions.components.regional_guidance import RegionalPotential
from swarm_rescue.solutions.components.opportunity_portfolio import PixelWallValue
from swarm_rescue.solutions.team_parameters import DEFAULTS


class IntegrationChecks(unittest.TestCase):
    def test_output_expansion_keeps_fact_map_and_excludes_nonwall(self):
        grid = ProbabilityMapping((320, 320), DEFAULTS)
        grid.state[20, 20] = 2
        grid.state[20, 21] = 3
        before = grid.state.copy()
        output = submission_grid(grid)
        self.assertEqual(output.shape, (320, 320))
        self.assertTrue(np.isin(output, [0, 1]).all())
        self.assertTrue(output[:7].all())
        self.assertFalse(output[160:168, 168:176].any())
        self.assertTrue(output[155, 160:168].any())
        np.testing.assert_array_equal(grid.state, before)

    def test_same_pose_does_not_accumulate_clear_proof_and_nonwall_is_never_waived(self):
        grid = ProbabilityMapping((320, 320), DEFAULTS)
        grid.identifier = 0
        grid.state[:] = 1
        grid.known_count = grid.cell_count
        cell = (20, 24)
        grid.state[cell], grid.log_odds[cell] = 2, .9
        review = Review(types.SimpleNamespace(grid=grid, identifier=0))
        angles = np.linspace(-np.pi, np.pi, 180, endpoint=False)
        obs = lambda x: types.SimpleNamespace(position=np.array([x, 0.]), heading=0., lidar=np.full(180, 300.))
        review.observe(obs(0), angles, 6)
        review.observe(obs(0), angles, 12)
        self.assertEqual(review.records[cell]['score'], -1)
        review.observe(obs(-16), angles, 18)
        self.assertTrue(review.mask[cell])
        self.assertEqual(review.view(grid).state[cell], 1)
        self.assertEqual(grid.state[cell], 2)
        grid.state[cell] = 3
        review.observe(obs(-32), angles, 24)
        self.assertFalse(review.mask[cell])
        self.assertEqual(review.view(grid).state[cell], 3)

    def test_discovery_hypotheses_do_not_increase_deployment_gain(self):
        grid = ProbabilityMapping((320, 320), DEFAULTS)
        grid.state[10:13, 5:30] = 2
        ledger = types.SimpleNamespace(records={}, blocking=lambda now: ())
        verification = types.SimpleNamespace(revision=0, weights=lambda: np.ones(grid.state.shape))
        field = PixelWallValue(ledger, verification)
        obs = types.SimpleNamespace(position=np.array([0., 0.]), heading=0., semantic=())
        field.refresh(grid, obs, (), 1)
        gain = field.final(grid, obs, (), 1)
        before = grid.state.copy()
        model = RegionalPotential(field, True)
        model.refresh(grid, obs, (), 1)
        self.assertGreater(model.counts['hypothesis_updates'], 0)
        self.assertTrue(model.regions)
        self.assertEqual(field.final(grid, obs, (), 1), gain)
        np.testing.assert_array_equal(grid.state, before)


if __name__ == '__main__':
    unittest.main()
