"""Headless radar-only contracts; run with python -m ...solutions.radar_checks."""
import ast
from dataclasses import replace
import importlib
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from swarm_rescue.solutions.components.probability_mapping import ProbabilityMapping
from swarm_rescue.solutions.components.radar_frontend import local_lines, BoundedScanMatcher
from swarm_rescue.solutions.components.radar_layer import (
    HIGH_RECALL_CONFIG, RadarConfig, RadarFrame, RadarLayer, SemanticReturn,
)
from swarm_rescue.solutions.components.radar_adapter import MAPPERS


class RadarChecks(unittest.TestCase):
    def setUp(self):
        self.angles = np.linspace(-math.pi, math.pi, 181)
        self.config = RadarConfig()

    def frame(self, step=0, ranges=None, **kwargs):
        return RadarFrame(np.zeros(2), 0., np.full(181, 300.) if ranges is None else ranges,
                          self.angles, step, 0, **kwargs)

    def test_raw_adapter_matches_baseline(self):
        p = self.config
        baseline = ProbabilityMapping((321, 255), p)
        raw = MAPPERS['raw']((321, 255), p)
        rng = np.random.default_rng(318)
        for step in range(0, 90, 3):
            distance = np.clip(rng.normal(100., 3., 181), 1., 300.)
            distance[::13] = np.nan
            args = (np.array([step*.3, 0.]), step*.01, distance, self.angles, (), step, 2)
            baseline.observe(*args)
            raw.observe(*args)
        for name in ('state', 'stamp', 'source', 'semantic_stamp', 'log_odds'):
            np.testing.assert_array_equal(getattr(baseline, name), getattr(raw, name))
        self.assertEqual(raw.known_count, baseline.known_count)
        np.testing.assert_array_equal(raw.submission(), baseline.submission())
        self.assertEqual(raw.packet(), baseline.packet())

    def test_high_recall_standalone_and_legacy_adapter_are_identical(self):
        radar = RadarLayer((321, 255), HIGH_RECALL_CONFIG)
        adapter = MAPPERS['high_recall']((321, 255), self.config)
        rng = np.random.default_rng(274)
        for step in range(0, 120, 3):
            frame = self.frame(step, rng.normal(80., 2.5, 181))
            radar.update_frame(frame)
            adapter.observe(frame.position, frame.heading, frame.ranges, frame.angles, (), step, 0)
        np.testing.assert_array_equal(radar.snapshot().state, adapter.state)
        np.testing.assert_array_equal(radar.submission(), adapter.submission())
        np.testing.assert_array_equal(radar.snapshot().local_wall_probability, 1./(1.+np.exp(-adapter.log_odds)))
        self.assertEqual(adapter.WALL_EVIDENCE, 1.35)
        self.assertEqual(adapter.FREE_EVIDENCE, -.20)

    def test_legacy_direction_callback_matches_without_polluting_radar_config(self):
        from swarm_rescue.solutions.team_parameters import DEFAULTS
        base = ProbabilityMapping((321, 255), DEFAULTS)
        raw = MAPPERS['raw']((321, 255), DEFAULTS)
        for angle in (0., .1, 1.2, -3.14):
            self.assertEqual(base.direction_scores((4., -12.), angle, [(10., 30.),(-20.,10.)]),
                             raw.direction_scores((4., -12.), angle, [(10., 30.),(-20.,10.)]))
        self.assertFalse(hasattr(raw.p, 'teammate_penalty_fraction'))

    def test_no_return_never_becomes_wall(self):
        for name, cls in MAPPERS.items():
            with self.subTest(name=name):
                grid = cls((640, 480), self.config)
                for step in range(0, 90, 12):grid.update_frame(self.frame(step))
                self.assertFalse(np.any(grid.state == 2))
                self.assertGreater(grid.known_count, 0)
                self.assertFalse(grid.submission().any())

    def test_invalid_pose_has_no_side_effect(self):
        grid = MAPPERS['raw']((200, 200), self.config)
        for frame in (replace(self.frame(),position=np.array([np.nan,0.])),
                      replace(self.frame(),heading=float('inf')),
                      replace(self.frame(),position=np.zeros(3)),
                      replace(self.frame(),angles=np.zeros(2)),
                      replace(self.frame(),ranges=None)):
            grid.update_frame(frame)
        self.assertEqual(grid.known_count, 0)
        self.assertEqual(grid.last_frame_step, -1)
        self.assertEqual(grid.invalid_frames, 5)

    def test_duplicate_and_stale_frames_do_not_accumulate(self):
        grid = MAPPERS['raw']((400, 400), self.config)
        grid.update_frame(self.frame(20, np.full(181, 80.)))
        odds = grid.log_odds.copy()
        grid.update_frame(self.frame(20, np.full(181, 80.)))
        grid.update_frame(self.frame(19, np.full(181, 80.)))
        np.testing.assert_array_equal(odds, grid.log_odds)

    def test_partial_dropout_and_range_limit(self):
        ranges = np.full(181, 300.)
        ranges[0:4] = [np.nan, np.inf, 0., -1.]
        grid = MAPPERS['raw']((800, 800), self.config)
        for step in range(0, 100, 12):grid.update_frame(self.frame(step, ranges))
        self.assertFalse(grid.submission().any())
        self.assertFalse(np.any(grid.state[0:4]))  # cannot see beyond 300px

    def test_snapshot_is_owned_and_conservative(self):
        grid = MAPPERS['raw']((200, 200), self.config)
        grid.state[5:20, 5:20] = 1
        grid.state[12, 12] = 3
        snapshot = grid.snapshot(clearance_px=12.)
        self.assertFalse(snapshot.traversable[12, 12])
        self.assertTrue(np.all(~snapshot.traversable | snapshot.free))
        self.assertTrue(np.all((snapshot.local_wall_probability > 0) & (snapshot.local_wall_probability < 1)))
        with self.assertRaises(ValueError):snapshot.state[0, 0] = 2
        grid.state[:] = 0
        self.assertEqual(snapshot.state[12, 12], 3)
        with self.assertRaises(ValueError):grid.snapshot(-1)

    def test_nonwall_proof_and_peer_relay_are_preserved(self):
        source = MAPPERS['raw']((128, 128), self.config)
        source.classify([50], 3, 12, 1)
        packet = source.packet()
        receiver = MAPPERS['raw']((128, 128), self.config)
        receiver.merge(packet, 15)
        before = receiver.log_odds.copy()
        receiver.merge(packet, 15)
        self.assertEqual(receiver.state.ravel()[50], 3)
        self.assertEqual(receiver.known_count, 1)
        np.testing.assert_array_equal(before, receiver.log_odds)
        receiver.accumulate([50], [2], np.zeros(2), 0., 20, 0)
        self.assertEqual(receiver.state.ravel()[50], 3)
        self.assertFalse(receiver.submission().any())

    def test_tls_reduces_flat_surface_noise(self):
        angles = np.linspace(-.7, .7, 41)
        truth = 100./np.cos(angles)
        rng = np.random.default_rng(194)
        ranges = truth+rng.normal(0., 2.5, len(angles))
        scan = local_lines(ranges, angles)
        self.assertGreater(scan.reliable.sum(), 20)
        self.assertLess(np.mean((scan.ranges[2:-2]-truth[2:-2])**2), np.mean((ranges[2:-2]-truth[2:-2])**2))
        np.testing.assert_array_equal(ranges[:2], scan.ranges[:2])

    def test_tls_does_not_bridge_a_door_or_fill_missing_ray(self):
        ranges = np.full(181, 100.)
        ranges[80:100] = 300.
        ranges[20] = np.nan
        scan = local_lines(ranges, self.angles)
        np.testing.assert_array_equal(scan.ranges[78:102], ranges[78:102])
        self.assertTrue(np.isnan(scan.ranges[20]))
        self.assertFalse(scan.reliable[18:23].any())

    def test_scan_matcher_reduces_small_pose_error_on_observed_geometry(self):
        ranges = 100./np.maximum(np.abs(np.cos(self.angles)), np.abs(np.sin(self.angles)))
        scan = local_lines(ranges, self.angles)
        matcher = BoundedScanMatcher()
        matcher.correct(np.zeros(2), 0., scan, 0)
        position, heading = matcher.correct(np.array([5., -3.]), .03, scan, 12)
        self.assertLess(np.linalg.norm(position), math.sqrt(34.))
        self.assertLess(abs(heading), .03)
        self.assertEqual(matcher.counts['accepted'], 1)

    def test_short_scans_are_supported(self):
        for n in (0, 1, 4):
            scan = local_lines(np.full(n, 300.), np.zeros(n))
            self.assertFalse(scan.reliable.any())

    def test_standalone_has_no_legacy_decision_surface(self):
        radar = RadarLayer((128, 128))
        for name in ('direction_scores', 'build_submission', 'state', 'p', 'control', 'update'):
            self.assertFalse(hasattr(radar, name))
        for step in range(0, 100, 12):radar.update_frame(self.frame(step))
        self.assertTrue(radar.snapshot().observed.any())
        self.assertFalse(radar.submission().any())

    def test_plain_semantic_values_need_no_simulator_objects(self):
        radar = RadarLayer((128, 128))
        radar.update_frame(self.frame(0, semantic=(SemanticReturn('DISPOSAL_CENTER', 40., 0.),)))
        self.assertTrue((radar.snapshot().state == 3).any())
        self.assertFalse(radar.submission().any())

    def test_inactive_frames_do_not_use_frozen_sensors(self):
        radar = RadarLayer((128, 128))
        for step in range(0, 100, 12):radar.update_frame(replace(self.frame(step), active=False))
        self.assertFalse(radar.snapshot().observed.any())

    def test_invalid_config_and_clocks_are_rejected(self):
        for values in (dict(resolution=1.5), dict(wall_evidence=0.), dict(free_evidence=.2),
                       dict(lidar_range=float('nan')), dict(no_hit_margin=301.)):
            with self.assertRaises(ValueError):RadarConfig(**values)
        radar = RadarLayer((128, 128))
        for f in (replace(self.frame(),step=-1),replace(self.frame(),step=1.5),replace(self.frame(),source=32767)):
            radar.update_frame(f)
        self.assertFalse(radar.snapshot().observed.any())

    def test_no_decision_or_evaluator_dependencies(self):
        # Traverse the radar's solution import closure, not just top-level text.
        seen = set()
        def visit(module):
            if module in seen:return
            seen.add(module)
            tree = ast.parse(Path(importlib.import_module(module).__file__).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):self.assertFalse(node.attr.startswith('true_'))
                if isinstance(node, ast.ImportFrom):
                    name = node.module or ''
                    self.assertFalse(any(word in name for word in ('planner','placement','drone','launcher','scoring','team_behavior')))
                    if name.startswith('swarm_rescue.solutions.'):visit(name)
        visit('swarm_rescue.solutions.components.radar_layer')
        self.assertGreater(len(seen), 5)


if __name__ == '__main__':unittest.main(verbosity=2)
