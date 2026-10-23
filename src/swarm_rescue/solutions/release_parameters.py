"""S2_01 configuration: one shared set for all official maps.

These are the existing Frontier ranking and DeliveryFlow scheduling weights.
Mapping, physical control, stock confirmation and S1 decisions are unchanged.
"""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ReleaseParameters:
    divergence: float = 5.656854
    return_strength: float = 0.176777

    def values(self):
        d, r = self.divergence, self.return_strength
        return dict(planner=dict(
            heading_weight=45*math.sqrt(d),
            peer_separation_weight=.6*d,
            novelty_weight=85*math.sqrt(d),
            revisit_weight=70*d,
            crowding_weight=38*d,
            cycle_penalty_weight=120*d),
            flow=dict(return_lead_scale=r, delivery_value_weight=50*r,
                      occupation_weight=1/r))

    def apply(self, drone):
        for group, values in self.values().items():
            owner = drone.planner if group == 'planner' else drone.return_flow
            for name, value in values.items():
                setattr(owner, name, value)


RELEASE_PARAMETERS = ReleaseParameters()
