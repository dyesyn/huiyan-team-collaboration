"""Team-v2 extension: original-source payloads, confirmed group agreements,
and expiring submission coordination. Native fact/intent packets unchanged.
"""
from collections import Counter
import hashlib,json,math,pickle,zlib
from swarm_rescue.solutions.components.source_support import tile_digest

TAG='source-group-v1'

def digest(body):
    return hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':')).encode()).hexdigest()[:20]


class GroupNetwork:
    def __init__(self,drone):
        self.d=drone;self.id=int(drone.identifier);self.n=drone._team_size;self.store=drone.grid.origin_support
        self.store.owner=self.id;self.store.n=self.n
        self.peers={};self.direct={};self.context=None;self.events=[];self.counts=Counter()
        self.proposals={};self.acks={};self.groups={};self.last_group=-999;self.group_seq=0
        self.intents={};self.bids={};self.assignments={};self.claims={};self.results={}
        self.transmitted_intents={}

    def decorate_context(self,context,now):
        pass

    def decorate_group(self,body,now):
        pass

    def log(self,event,now,**kw):
        self.events.append(dict(step=int(now),event=event,**kw));self.counts[event]+=1

    def observe(self,obs,now):
        if obs.position is None:return
        active=self.d.missions.active;task=None if active is None else dict(kind=active.task.kind,target=active.task.target)
        direction=(0.,0.)
        if task is not None:
            x,y=task['target'];dx=x-obs.position[0];dy=y-obs.position[1];norm=max(1.,math.hypot(dx,dy));direction=(dx/norm,dy/norm)
        fresh=[i for i,t in self.direct.items() if now-t<=12]
        self.context=dict(id=self.id,step=int(now),position=tuple(map(float,obs.position)),direction=direction,task=task,
            seen=tuple(sorted(fresh)),status=self.store.status(now),
            region=float(self.d.marginal_finish.last.get('map_gain',0.)+self.d.marginal_finish.last.get('buffer_gain',0.)),
            busy=bool(active is not None and active.task.kind=='placement' and active.status not in ('succeeded','failed','cancelled','expired')),
            progress=bool(self.d.planner.goal is not None and now-self.d.planner.progress_step<96))
        self.decorate_context(self.context,now)
        self.peers[self.id]=self.context.copy()
        # Propose a group before links vanish; participants explicitly ACK the
        # same immutable body. A forwarding recipient is never added.
        members=[self.id]+[i for i in fresh if i in self.peers and self.id in self.peers[i]['seen']]
        members=sorted(set(members))
        imminent=any(math.dist(obs.position,self.peers[i]['position'])>=175. for i in members if i!=self.id)
        if len(members)>=2 and members[0]==self.id and imminent and now-self.last_group>=144:
            if not any(p['body']['coordinator']==self.id and now<p['expires'] for p in self.proposals.values()):
                self.group_seq+=1;key=f'{self.id}:{self.group_seq}'
                body=dict(id=key,version=1,coordinator=self.id,members=members,created=int(now),
                    separation_step=int(now),separation_meaning='agreed_departure_epoch',
                    region=dict(center=self.context['position'],radius=190.),
                    departures={str(i):dict(position=self.peers[i]['position'],direction=self.peers[i]['direction'],task=self.peers[i]['task'],
                        report_step=self.peers[i]['step'],declared_versions=self.peers[i]['status']['fused_version']) for i in members})
                self.decorate_group(body,now)
                p=dict(body=body,hash=digest(body),expires=now+72)
                self.proposals[key]=p;self.acks[key]={self.id};self.last_group=now
                self.log('group_proposed',now,id=key,members=members)
        for key,p in list(self.proposals.items()):
            if now>=p['expires']:
                self.proposals.pop(key,None);continue
            body=p['body'];required=set(body['members'])
            if body['coordinator']==self.id and required<=self.acks.get(key,set()) and key not in self.groups:
                self.groups[key]=dict(body=body,hash=p['hash'],confirmed_members=sorted(required),committed=now)
                self.log('group_committed',now,id=key,members=sorted(required),region=body['region'])
        if len(self.groups)>8:
            for k in sorted(self.groups,key=lambda k:self.groups[k]['body']['created'])[:-8]:self.groups.pop(k)
        for name in ('intents','bids','assignments','claims','results'):
            data=getattr(self,name)
            for key,row in list(data.items()):
                if now>=row['expires']:data.pop(key,None)

    def receive(self,payload,sender,now):
        previous=self.direct.get(sender)
        if previous is None or now-previous>40:self.log('direct_contact',now,peer=sender,previous=previous)
        self.direct[sender]=now
        for p in payload.get('peers',()):
            i=p.get('id');stamp=p.get('step',now+1)
            if (type(i) is int and 0<=i<self.n and 0<=stamp<=now and i!=self.id and len(p.get('position',()))==2
                    and all(math.isfinite(x) for x in p['position'])):
                if stamp>self.peers.get(i,{}).get('step',-1):self.peers[i]=p
        for p in payload.get('proposals',()):
            b=p['body'];key=b['id'];members=b['members']
            if (len(members)>self.n or len(set(members))!=len(members) or digest(b)!=p['hash']
                    or not b['created']<=now<p['expires']<=b['created']+72):continue
            self.proposals[key]=p
            if self.id in members and now-self.direct.get(b['coordinator'],-999)<24:
                self.acks.setdefault(key,set()).add(self.id)
                if not any(e['event']=='group_member_ack' and e['id']==key for e in self.events):self.log('group_member_ack',now,id=key,members=members)
        for key,h,member in payload.get('acks',()):
            p=self.proposals.get(key)
            if p is not None and h==p['hash'] and member in p['body']['members']:
                self.acks.setdefault(key,set()).add(member)
        for g in payload.get('groups',()):
            b=g['body'];key=b['id']
            if digest(b)!=g['hash'] or sorted(g['confirmed_members'])!=sorted(b['members']):continue
            if key not in self.groups:
                self.groups[key]=g;self.log('group_received',now,id=key,members=b['members'],participant=self.id in b['members'],relay=sender)
        for name in ('intents','bids','assignments','claims','results'):
            dest=getattr(self,name)
            for row in payload.get(name,()):
                if not 0<=row['created']<=now<row['expires'] or row['expires']-row['created']>600:continue
                key=row['id'];old=dest.get(key)
                if old is None or (row.get('version',1),row['created'])>(old.get('version',1),old['created']):dest[key]=row

    def packet(self,now):
        acks=[]
        for key,members in self.acks.items():
            if key in self.proposals:
                acks.extend((key,self.proposals[key]['hash'],i) for i in sorted(members))
        return dict(peers=tuple(self.peers[k] for k in sorted(self.peers)),
            proposals=tuple(self.proposals.values()),acks=tuple(acks),groups=tuple(self.groups.values()),
            **{k:tuple(getattr(self,k).values()) for k in ('intents','bids','assignments','claims','results')})


class SourceGroupRadio:
    def __init__(self,base,network):
        object.__setattr__(self,'base',base);object.__setattr__(self,'network',network)
        object.__setattr__(self,'support_events',{});object.__setattr__(self,'merge_audits',[])
        object.__setattr__(self,'outgoing_intents',())
    def __getattr__(self,k):return getattr(self.base,k)
    def __setattr__(self,k,v):
        if k in ('support_events','merge_audits','outgoing_intents'):object.__setattr__(self,k,v)
        else:setattr(self.base,k,v)
    def message(self):
        m=self.base.message()
        if isinstance(m,tuple) and len(m)==10 and m[0]=='team-v2':
            # Collection precedes the following physical transmit step. This
            # is a send opportunity, NOT an ACK from any out-of-range peer.
            stamp=int(getattr(self.network.d,'elapsed_timestep',self.base.last_send))+1
            for key in self.outgoing_intents:self.network.transmitted_intents.setdefault(key,stamp)
        return m
    def prepare(self,now,*a,**kw):
        seq=self.base.seq;self.base.prepare(now,*a,**kw)
        if seq==self.base.seq:return
        m=self.base.outgoing;n=self.network
        own=self.base.events.get(n.id)
        if own is not None:
            key=(n.id,own[0])
            if key not in self.support_events:
                self.support_events[key]={tid:(tile_digest(tile),n.store.tile(tid)) for tid,tile in own[2].items()}
        # Retain only the native radio's current snapshot per publisher.
        self.support_events={k:v for k,v in self.support_events.items() if k[0] in self.base.events and self.base.events[k[0]][0]==k[1]}
        records=[]
        for pub,ver,total,tiles in m[6]:
            cache=self.support_events.get((pub,ver),{})
            for tile in tiles:
                if tile[0] in cache:
                    h,parts=cache[tile[0]];records.append((pub,ver,tile[0],h,parts))
        meta=zlib.compress(json.dumps(n.packet(now),separators=(',',':')).encode(),3)
        self.outgoing_intents=tuple(n.intents)
        out=m[:4]+(m[4]+((TAG,meta,tuple(records)),),)+m[5:]
        size=len(pickle.dumps(out,protocol=5));n.counts['maximum_packet_bytes']=max(n.counts['maximum_packet_bytes'],size)
        if size>32768:raise ValueError('source/group extension exceeded 32KiB')
        self.base.outgoing=out
    def receive(self,messages,now):
        for item in messages:
            coord=getattr(self.network.d,'source_coord',None)
            before_state=self.grid.state.copy() if coord is not None and coord.active is not None else None
            count=self.base.received_packets
            self.base.receive((item,),now)
            if count==self.base.received_packets:continue
            m=item[1];sender=m[1]
            for ext in m[4][6:]:
                if not (isinstance(ext,tuple) and len(ext)==3 and ext[0]==TAG):continue
                try:
                    dec=zlib.decompressobj();raw=dec.decompress(ext[1],524289)
                    if len(raw)>524288 or dec.unconsumed_tail or not dec.eof:continue
                    data=json.loads(raw)
                except (ValueError,TypeError,zlib.error):continue
                self.network.receive(data,sender,now);all_updates=[]
                for pub,ver,tid,h,parts in ext[2]:
                    cached=self.base.events.get(pub)
                    if cached is None or cached[0]!=ver or tid not in cached[2]:
                        self.network.counts['support_without_fused_map_rejected']+=1;continue
                    tile=cached[2][tid]
                    if tile_digest(tile)!=h:continue
                    # Original FourStateMapping validation, before crediting
                    # independent support for a genuinely accepted map tile.
                    import numpy as np
                    sl=self.grid._slice(tid);size=self.grid.state[sl].size
                    if len(tile)!=5 or tuple(map(len,tile[1:]))!=(size,4*size,2*size,4*size):continue
                    val=np.frombuffer(tile[1],np.uint8);clock=np.frombuffer(tile[2],'<i4');sem=np.frombuffer(tile[4],'<i4')
                    if np.any(val>3) or np.any(clock>now) or np.any(clock<0) or np.any(sem<0) or np.any(sem>clock+1) or np.any((val==3)&(sem==0)):continue
                    self.support_events.setdefault((pub,ver),{})[tid]=(h,parts)
                    updates=self.network.store.absorb(tid,parts,now,sender)
                    all_updates.extend(updates)
                    for u in updates:self.network.log('source_fused',now,**{k:v for k,v in u.items() if k!='step'})
                if all_updates and hasattr(self.network,'fused_receipts'):
                    self.network.fused_receipts(all_updates,now)
                if before_state is not None and all_updates:
                    if len(self.merge_audits)<160:
                        self.merge_audits.append(dict(step=now,request=coord.active['request'],sender=sender,updates=all_updates,
                            before=before_state,after=self.grid.state.copy()))
                    else:self.network.counts['merge_audit_capacity_exceeded']+=1
