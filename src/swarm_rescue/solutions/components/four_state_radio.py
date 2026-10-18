"""V6 map encoding over the same ten-item TeamRadio event/inventory envelope."""
import math
from swarm_rescue.solutions.components.placement_intents import IntentRadio
from swarm_rescue.solutions.components.four_state_mapping import ENCODING


class FourStateRadio(IntentRadio):
    def __init__(self,*args):
        super().__init__(*args)
        self.semantic_event_revision=-1
        self.encoding_rejections=0

    def _originate(self,now):
        super()._originate(now)
        cached=self.events.get(self.identifier)
        if cached is not None:
            sequence,total,tiles=cached
            self.events[self.identifier]=(sequence,total,{tile:self.grid.tile(tile) for tile in tiles})
        self.semantic_event_revision=self.grid.semantic_revision

    def prepare(self,now,*args,**kwargs):
        active=kwargs.get('active',args[2] if len(args)>2 else True)
        event=self.events.get(self.identifier)
        transfer=(2*self.p.burst_period*math.ceil(event[1]/self.p.packet_tiles)+self.p.message_period) if event else 0
        quiet=self.p.event_period if self.debt_since is None else max(self.p.event_period,transfer)
        if (active and self.team_size>1 and self.semantic_event_revision!=self.grid.semantic_revision
                and now-self.last_event>=quiet):
            self._originate(now)
        previous=self.seq
        super().prepare(now,*args,**kwargs)
        if self.seq!=previous:
            self.outgoing=self.outgoing[:9]+(self.outgoing[9]+(ENCODING,),)

    def receive(self,messages,now):
        converted=[]
        expected=(self.grid.rows,self.grid.cols,self.p.resolution,ENCODING)
        for sender,packet in messages:
            if isinstance(packet,tuple) and len(packet)==10 and packet[0]=='team-v2':
                if packet[9]!=expected:
                    self.encoding_rejections+=1;continue
                converted.append((sender,packet[:9]+(expected[:3],)))
        return super().receive(tuple(converted),now)
