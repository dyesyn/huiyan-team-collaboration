"""Mapping teammate's entry: measured rays in, shared coarse map out.

Storage, coordinates and radio tile format retain ExplorationMap's contract.
Override observe() here to research ray processing; override submission() or
build_submission() here to research final wall reconstruction.
"""
from swarm_rescue.solutions.experiment_mapping import ExplorationMap


class RadarMapping(ExplorationMap):
    def update(self, measurements, ray_angles, now, identifier, known_bombs=()):
        self.observe(measurements.position, measurements.heading,
                     measurements.lidar, ray_angles, measurements.semantic,
                     now, identifier, known_bombs)

    def build_submission(self, now, evidence):
        # WallEvidence delegates to self.submission() with filtering off.
        # Keeping the optional experiment here preserves previous behavior.
        return evidence.submission(now)
