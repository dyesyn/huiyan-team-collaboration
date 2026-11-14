"""Independent S1 + ACKed time-ordered collection plans. Default is untouched."""
from swarm_rescue.solutions.s1_autoreturn_drone import S1AutonomousReturnDrone
from swarm_rescue.solutions.components.delivery_repair import DeliveryNetwork as CollectionNetwork,DeliveryRadio as CollectionRadio,DeliveryFlow as CollectionFlow

class InformationConsistentDrone(S1AutonomousReturnDrone):
    def __init__(self,**kw):
        super().__init__(**kw)
        self.source_network=CollectionNetwork(self)
        self.radio=CollectionRadio(self.radio.base,self.source_network)
        self.return_flow=CollectionFlow(self,self.source_network)
        self.source_coord=self.return_flow
        self.missions.flow=self.return_flow
