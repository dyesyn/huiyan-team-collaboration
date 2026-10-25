"""Current delivery wiring and preserved v1 contracts; no simulator window."""
import ast
from pathlib import Path
import unittest
from swarm_rescue.solutions import fused_v6_checks,fused_v8_checks,fused_v9_checks,fused_v10_checks,fused_v11_checks

class ReleaseWiring(unittest.TestCase):
    def test_public_factory_selects_the_baseline_and_keeps_blue_entry(self):
        root=Path(__file__).parent
        tree=ast.parse((root/'my_drone_eval.py').read_text())
        value=next(n.value for n in tree.body if isinstance(n,ast.Assign)
                   and any(isinstance(t,ast.Name) and t.id=='PLACE_DRONE_CLASS' for t in n.targets))
        self.assertIsInstance(value,ast.Name);self.assertEqual(value.id,'ControlExplorationADrone')
        self.assertTrue(any(isinstance(n,ast.ImportFrom) and n.module.endswith('my_drone_rescue_example') for n in tree.body))
        baseline=ast.parse((root/'baseline_v1.py').read_text())
        cls=next(n for n in baseline.body if isinstance(n,ast.ClassDef))
        self.assertEqual(cls.bases[0].id,'FusedV11PlaceDrone')
        self.assertEqual([n.name for n in cls.body if isinstance(n,ast.FunctionDef)],['diagnostics'])


def load_tests(loader,standard,pattern):
    suite=unittest.TestSuite([standard])
    for module in (fused_v6_checks,fused_v8_checks,fused_v9_checks,fused_v10_checks):
        suite.addTests(loader.loadTestsFromModule(module))
    # These test the actual local evaluator components without importing a
    # graphical DroneAbstract. Full execution is covered by official rounds.
    names=['test_pair_deducts_wall_overlap_and_preserves_a_disjoint_second',
           'test_exact_pixel_frame_nonwall_and_confirmed_coverage',
           'test_free_circle_overlap_has_no_penalty',
           'test_two_ray_support_and_obstruction_feedback',
           'test_stock_deadline_relaxes_but_zero_value_never_releases',
           'test_arrived_valid_mission_can_settle_without_chasing_a_new_ideal']
    suite.addTests(fused_v11_checks.Checks(name) for name in names)
    return suite

if __name__=='__main__':unittest.main()
