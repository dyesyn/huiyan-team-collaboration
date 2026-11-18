"""Short source-clock placement intents over a compatible TeamRadio tail.

No exclusive delivery promise: priorities apply only to actually received
records. Confirmed bomb events remain the original persistent radio records.
"""
from collections import Counter, deque
import math

import cv2
import numpy as np

from swarm_rescue.solutions.components.fused_placement import ResidualWallValue
from swarm_rescue.solutions.components.fused_v2_policy import ResourceRadio


ACTIVE = 'active'
TERMINAL = frozenset(('cancelled','expired','failed','confirmed'))
TAG = 'placement-intents-v1'


class PlacementIntents:
    def __init__(self, identifier, team_size):
        self.identifier, self.team_size = identifier, team_size
        self.records = {}
        self.sequence = 0
        self.broadcasts = 0
        self.counts = Counter()
        self.events = deque(maxlen=96)

    @property
    def own(self):
        return self.records.get(self.identifier)

    def active(self, now):
        return tuple(r for r in self.records.values() if r[6]==ACTIVE and r[2]<=now<r[3])

    @staticmethod
    def priority(record):
        return record[2],record[0],record[1]

    def blocking(self, now):
        own = self.own
        return tuple(r for r in self.active(now) if r[0]!=self.identifier and
                     (own is None or own[6]!=ACTIVE or self.priority(r)<self.priority(own)))

    def declare(self, position, now):
        self.sequence += 1
        self.broadcasts = 0
        record = (self.identifier,self.sequence,now,now+72,tuple(map(float,position)),now,ACTIVE,0)
        self.records[self.identifier] = record
        self.counts['declared'] += 1
        self.events.append(dict(step=now,event='declared',sequence=self.sequence,position=record[4]))
        return record

    def finish(self, state, now, bomb_number=0):
        own = self.own
        if own is None or own[6]!=ACTIVE or state not in TERMINAL:
            return
        self.records[self.identifier] = own[:5]+(now,state,bomb_number)
        self.counts[state] += 1
        self.events.append(dict(step=now,event=state,sequence=own[1],position=own[4],bomb_number=bomb_number))

    def advance(self, now):
        own = self.own
        if own is not None and own[6]==ACTIVE and now>=own[3]:
            self.finish('expired',now)
        self.records = {sid:r for sid,r in self.records.items() if now-r[5]<=180 or r[6]==ACTIVE and now<r[3]}

    def packet(self, now):
        self.advance(now)
        return TAG,tuple(r for _,r in sorted(self.records.items()) if r[6]!=ACTIVE or now<r[3])

    def receive(self, extension, now):
        if not (isinstance(extension,tuple) and len(extension)==2 and extension[0]==TAG
                and isinstance(extension[1],tuple) and len(extension[1])<=self.team_size):
            return
        for r in extension[1]:
            if not (isinstance(r,tuple) and len(r)==8):
                self.counts['invalid'] += 1;continue
            sid,sequence,created,until,position,stamp,state,bomb = r
            if not (type(sid) is int and 0<=sid<self.team_size and sid!=self.identifier
                    and type(sequence) is int and sequence>0 and type(created) is int
                    and type(until) is int and type(stamp) is int and 0<=created<=stamp<=now
                    and created<until<=created+96 and now-stamp<=180
                    and isinstance(position,tuple) and len(position)==2
                    and all(isinstance(v,(int,float)) and math.isfinite(v) for v in position)
                    and isinstance(state,str) and state in TERMINAL|{ACTIVE} and type(bomb) is int
                    and (bomb>0 if state=='confirmed' else bomb==0)):
                self.counts['invalid'] += 1;continue
            old = self.records.get(sid)
            if old is not None:
                if sequence<old[1]:continue
                if sequence==old[1]:
                    if r[2:5]!=old[2:5] or stamp<old[5] or old[6] in TERMINAL:continue
                    if stamp==old[5] and (r==old or state==ACTIVE):continue
            if state==ACTIVE and now>=until:continue
            self.records[sid] = r
            self.counts['received_updates'] += 1

    def ready(self, now, critical=False):
        """Has this intent been advertised well enough to lower a bomb?

        Two broadcasts normally prove the reservation reached the team. Inside a
        ``NO_COM_ZONE`` the packet never leaves the drone, so ``broadcasts`` stays
        at zero forever and the condition can never be met: on Map06 four of the
        five drones sat in exactly that state for the whole round and carried all
        ten bombs to the whistle. Deconfliction is impossible where nothing can be
        heard, so the silent case falls back to a longer grace period instead of
        holding the bomb. Physical deconfliction survives on its own -- nearby
        bombs are also seen by the semantic sensor, not only by radio.
        """
        own = self.own
        if own is None or own[6]!=ACTIVE or now>=own[3]:
            return False
        settle = 4 if critical else 8
        if self.broadcasts>=2:
            return now-own[2]>=settle
        return now-own[2]>=2*settle


class IntentRadio(ResourceRadio):
    def __init__(self, *args):
        super().__init__(*args)
        self.intents = PlacementIntents(self.identifier,self.team_size)
        self.last_extension = None

    def receive(self, messages, now):
        for item in messages:
            before = self.received_packets
            super().receive((item,),now)
            if self.received_packets>before:
                aux = item[1][4]
                if isinstance(aux,tuple) and len(aux)>=6:
                    self.intents.receive(aux[5],now)
        self.intents.advance(now)

    def prepare(self, now, *args, **kwargs):
        extension = self.intents.packet(now)
        own = self.intents.own
        pending = own is not None and own[6]==ACTIVE
        if now-self.last_send>=2 and (extension!=self.last_extension or pending):
            kwargs['force'] = True
        previous = self.seq
        super().prepare(now,*args,**kwargs)
        if self.seq!=previous:
            self.last_extension = extension
            self.outgoing = self.outgoing[:4]+(self.outgoing[4]+(extension,),)+self.outgoing[5:]

    def message(self):
        packet = super().message()
        if isinstance(packet,tuple) and len(packet)==10:
            own = self.intents.own
            if own is not None and own[6]==ACTIVE and own in packet[4][5][1]:
                self.intents.broadcasts += 1
        return packet


def wall_mass(grid, field):
    res=grid.p.resolution
    rr,cc=np.indices(grid.state.shape)
    areas=np.minimum(res,grid.height-rr*res)*np.minimum(res,grid.width-cc*res)
    edge=(rr==0)|(cc==0)|(rr==grid.rows-1)|(cc==grid.cols-1)
    return (areas*np.where(edge,.5,1.)*(grid.state==2)*(1-field.covered)).astype(np.float32)


def overlap_conflict(grid, field, position, records):
    """Compare residual wall mass, not bomb-centre separation or wall components."""
    if not records or field.covered is None:
        return None
    x,y=position; radius=field.radius
    res=grid.p.resolution
    c0=max(0,int((x-radius+grid.width/2)//res));c1=min(grid.cols,int((x+radius+grid.width/2)//res)+1)
    r0=max(0,int((grid.height/2-y-radius)//res));r1=min(grid.rows,int((grid.height/2-y+radius)//res)+1)
    if r0>=r1 or c0>=c1:return None
    xx,yy=grid.cx[r0:r1,c0:c1],grid.cy[r0:r1,c0:c1]
    rr,cc=np.mgrid[r0:r1,c0:c1]
    mass=(np.minimum(res,grid.height-rr*res)*np.minimum(res,grid.width-cc*res)
          *np.where((rr==0)|(cc==0)|(rr==grid.rows-1)|(cc==grid.cols-1),.5,1.)
          *(grid.state[r0:r1,c0:c1]==2)*(1-field.covered[r0:r1,c0:c1]))
    circle=(xx-x)**2+(yy-y)**2<=max(res,radius-8)**2
    gain=float(mass[circle].sum())
    union=np.zeros_like(circle)
    for r in records:
        bx,by=r[4]
        union|=(xx-bx)**2+(yy-by)**2<=radius**2
    shared=float(mass[circle&union].sum())
    if shared>=max(128.,.15*field.scale) and shared>=.55*gain:
        return dict(gain=gain,shared=shared,ratio=shared/max(1.,gain),peers=[r[0] for r in records])
    return None


class IntentWallValue(ResidualWallValue):
    def __init__(self, ledger):
        super().__init__()
        self.ledger=ledger
        self.base_remaining=None
        self.temp_signature=None

    def refresh(self, grid, obs, events, now):
        before=self.counts['refreshes']
        super().refresh(grid,obs,events,now)
        changed=before!=self.counts['refreshes']
        if changed:self.base_remaining=self.remaining.copy()
        intents=self.ledger.blocking(now)
        if not changed and intents==self.temp_signature:return
        self.temp_signature=intents
        if not intents:
            self.remaining=self.base_remaining.copy()
            return
        planned=np.zeros_like(grid.state,dtype=np.float32)
        for r in intents:
            bx,by=r[4]
            discount=.85*np.clip((self.radius+12-np.hypot(grid.cx-bx,grid.cy-by))/24.,0.,1.)
            np.maximum(planned,discount,out=planned)
        res=self.snapshot.resolution;n=int(math.ceil(self.radius/res))
        yy,xx=np.mgrid[-n:n+1,-n:n+1]
        kernel=(((xx*res)**2+(yy*res)**2)<=max(res,self.radius-8)**2).astype(np.float32)
        self.remaining=np.maximum(0.,cv2.filter2D(wall_mass(grid,self)*(1-planned),-1,kernel,
                                                 borderType=cv2.BORDER_CONSTANT))
        self.counts['intent_field_refreshes'] += 1
