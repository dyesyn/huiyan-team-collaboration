"""Team Baseline v1: the measured v11c stack, with no strategy recombination.

The original exp001 +0.90/-0.35 local evidence is retained. Later evidence
gains, regional guidance and structure reconstruction are research candidates.
"""
from swarm_rescue.solutions.fused_v11_place_drone import FusedV11PlaceDrone

BASELINE_VERSION = 'baseline-v1'


class BaselineV1Drone(FusedV11PlaceDrone):
    """Stable public name for the unchanged v11c decisions and execution."""

    def diagnostics(self):
        result = super().diagnostics()
        result['baseline'] = dict(version=BASELINE_VERSION, candidate='fused-v11c',
                                  positive_evidence_factor=1.0)
        return result
