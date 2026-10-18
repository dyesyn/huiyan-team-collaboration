"""V10: fix measured map-event starvation, preserve v9 filtering and finish."""
from swarm_rescue.solutions.fused_v9_place_drone import FusedV9PlaceDrone
from swarm_rescue.solutions.components.fair_map_radio import FairMapRadio


class FusedV10PlaceDrone(FusedV9PlaceDrone):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.radio = FairMapRadio(int(self.identifier),self.grid,self.p,self.evidence,self._team_size)
        self.intents = self.radio.intents
        # The value/planner hold the intent registry, not the radio itself.
        self.wall_value.ledger = self.intents

    def diagnostics(self):
        result = super().diagnostics()
        result['fusion_v10'] = dict(scheduler=dict(self.radio.scheduler_counts),
            own_event_first_sent=list(self.radio.own_first_delay),
            adaptation='bounded map source service; v9 filter and v8 submission unchanged')
        return result
