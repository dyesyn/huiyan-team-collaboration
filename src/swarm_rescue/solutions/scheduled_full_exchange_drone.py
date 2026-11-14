"""Complete snapshots at the existing four-step preparation cadence.

Every non-idle message contains the complete held coarse snapshot from its
preparation epoch. No per-control duplicate preparation during collection;
no assumption that all teammates were in range or acknowledged it.
"""
from swarm_rescue.solutions.components.full_exchange import FullExchangeWire
from swarm_rescue.solutions.low_observation_drone import LowObservationFullExchangeDrone


class ScheduledFullExchangeWire(FullExchangeWire):
    def message(self):
        packet = self.outgoing
        self.outgoing = ('full-exchange-idle', self.id)
        return packet


class ScheduledLowObservationDrone(LowObservationFullExchangeDrone):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.radio = ScheduledFullExchangeWire(self.radio.base, self.swarm, self)

    def diagnostics(self):
        result = super().diagnostics()
        result['version'] = 'single-observation-scheduled-full-v1'
        result['exchange_schedule'] = dict(preparation_period_steps=4,
            delivery='complete immutable snapshot on each non-idle broadcast',
            one_step_encounter_guaranteed=False)
        return result
