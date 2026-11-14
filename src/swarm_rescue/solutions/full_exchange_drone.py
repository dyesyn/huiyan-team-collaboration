"""Independent full coarse exchange and its combination with observed finish."""
from swarm_rescue.solutions.boundary_reactive_drone import BoundaryReactiveDrone
from swarm_rescue.solutions.observed_finish_drone import ObservedFinishDrone
from swarm_rescue.solutions.components.full_exchange import FullExchangeWire


class FullExchangeDrone(BoundaryReactiveDrone):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.radio=FullExchangeWire(self.radio.base,self.swarm,self)

    def diagnostics(self):
        result=super().diagnostics()
        result['version']='full-coarse-exchange-v1'
        result['full_exchange']=dict(counts=dict(self.radio.counts),events=list(self.radio.events))
        return result


class ObservedFinishFullExchangeDrone(ObservedFinishDrone):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.radio=FullExchangeWire(self.radio.base,self.swarm,self)

    def diagnostics(self):
        result=super().diagnostics()
        result['version']='observed-finish-full-exchange-v1'
        result['full_exchange']=dict(counts=dict(self.radio.counts),events=list(self.radio.events))
        return result
