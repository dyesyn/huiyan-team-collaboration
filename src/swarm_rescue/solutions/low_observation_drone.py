"""Single accepted sensor sample promotes an initially unknown coarse cell.

The original bounded odds accumulator, correlated-sample filter, semantic
protection, source versions and ray geometry remain in use. This lowers both
local facts and their original-source support at the same per-instance gate;
incoming classifications still never count as fresh sensor samples.
"""
from swarm_rescue.solutions.full_exchange_drone import ObservedFinishFullExchangeDrone


class LowObservationFullExchangeDrone(ObservedFinishFullExchangeDrone):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.grid.WALL_THRESHOLD = self.grid.WALL_EVIDENCE
        self.grid.FREE_THRESHOLD = self.grid.FREE_EVIDENCE

    def diagnostics(self):
        result = super().diagnostics()
        result['version'] = 'single-observation-full-exchange-v1'
        result['observation_thresholds'] = dict(
            wall=self.grid.WALL_THRESHOLD, free=self.grid.FREE_THRESHOLD,
            wall_evidence=self.grid.WALL_EVIDENCE, free_evidence=self.grid.FREE_EVIDENCE)
        return result
