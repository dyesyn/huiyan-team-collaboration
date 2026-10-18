"""Independent v9: exp001 local filtering, unchanged v8 control and finish."""
from swarm_rescue.solutions.fused_v8_place_drone import FusedV8PlaceDrone
from swarm_rescue.solutions.components.probability_mapping import ProbabilityMapping


class FusedV9PlaceDrone(FusedV8PlaceDrone):
    MAP_CLASS = ProbabilityMapping

    def diagnostics(self):
        result = super().diagnostics()
        result['fusion_v9'] = self.grid.probability_diagnostics()
        return result
