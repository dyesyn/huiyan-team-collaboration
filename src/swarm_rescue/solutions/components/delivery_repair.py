"""Content-level anti-entropy and low-interference execution of existing plans.

Only actual received packets and own SourceSupport are used online. Version
vectors are per source/cell; a publisher sequence or max version is not an ACK.
"""
import math,json,pickle,zlib
from collections import defaultdict
import numpy as np
from swarm_rescue.solutions.components.information_consistent import CollectionNetwork,CollectionRadio,CollectionFlow
from swarm_rescue.solutions.components.timed_group_network import support_token
from swarm_rescue.solutions.components.mission_manager import TERMINAL
from swarm_rescue.solutions.components.marginal_finish import time_score

TAG='source-delta-v1'

def covers(current,required):
    a=np.frombuffer(current,'<i4');b=np.frombuffer(required,'<i4')
    return a.shape==b.shape and bool(np.all(a>=b))


class DeliveryRadio(CollectionRadio):
    """Bounded source/fact tile deltas independent of native publisher eviction.

    Native traffic is preserved. Extra payload uses <=3 coarse tiles and <=24
    source tile descriptors per original send, under the existing 32KiB bound.
    Receipt descriptors are generated from actually held SourceSupport planes.
    """
    def __init__(self,base,network):
        super().__init__(base,network)
        for k,v in dict(have={},catalog=[],catalog_at=-999,rotation=0,last_sent={},last_origin_version=0,dtn_events=[]).items():object.__setattr__(self,k,v)
    def refresh(self,now):
        if now-self.catalog_at<24:return
        keys=[];s=self.network.store;g=self.grid
        for origin,plane in s.versions.items():
            for tid in range(g.tile_rows*g.tile_cols):
                if plane[g._slice(tid)].any():keys.append((origin,tid))
        object.__setattr__(self,'catalog',keys);object.__setattr__(self,'catalog_at',now)
    def descriptor(self,origin,tid):
        s=self.network.store;sl=self.grid._slice(tid)
        return (origin,tid,support_token(s,origin,tid),int(s.clocks[origin][sl].max()),s.versions[origin][sl].astype('<i4').tobytes())
    def needed(self,peer,now,confirmed_only=False):
        self.refresh(now);got=self.have.get(peer,{});out=[];s=self.network.store
        for origin,tid in self.catalog:
            old=got.get((origin,tid))
            if confirmed_only and old is None:continue
            d=self.descriptor(origin,tid)
            if old is not None and (old[0]==d[2] or covers(old[2],d[4])):continue
            if confirmed_only and old is None:continue
            walls=int(np.count_nonzero(s.values[origin][self.grid._slice(tid)]==2))
            out.append((origin,tid,d,walls,old is not None))
        return out
    def incoming(self,peer):
        out=[];store=self.network.store
        for (origin,tid),(token,stamp,versions,received) in self.have.get(peer,{}).items():
            local=store.versions.get(origin);sl=self.grid._slice(tid)
            if local is not None and covers(local[sl].astype('<i4').tobytes(),versions):continue
            walls=1 if origin not in store.values else int(np.count_nonzero(store.values[origin][sl]==2))
            out.append((origin,tid,(origin,tid,token,stamp,versions),walls,True))
        return out
    def prepare(self,now,*a,**kw):
        n=self.network;s=n.store
        # Directly useful diagnostic: original accepted changes, not relay time.
        if s.local_version>self.last_origin_version:
            plane=s.versions.get(n.id)
            tids=[] if plane is None else [t for t in range(self.grid.tile_rows*self.grid.tile_cols) if np.any(plane[self.grid._slice(t)]>self.last_origin_version)]
            self.dtn_events.append(dict(step=now,event='origin_update',origin=n.id,version=s.local_version,original_step=s.source_time.get(n.id),tiles=tids))
            object.__setattr__(self,'last_origin_version',s.local_version)
        peers=[i for i,t in n.direct.items() if now-t<=12]
        candidates=defaultdict(list)
        for peer in peers:
            for origin,tid,d,walls,confirmed in self.needed(peer,now):
                sent=self.last_sent.get((peer,origin,tid,d[2]),-9999)
                if now-sent<8:continue
                candidates[tid].append((peer,origin,d,walls,confirmed))
        if candidates and now-self.base.last_send>=self.base.p.burst_period:kw['force']=True
        old=self.base.seq;super().prepare(now,*a,**kw)
        if self.base.seq==old:return
        self.refresh(now);keys=self.catalog;count=len(keys);start=self.rotation%max(1,count)
        chosen=[keys[(start+j)%count] for j in range(min(24,count))]
        inventory=[(o,t,h,stamp,ver.hex()) for o,t,h,stamp,ver in (self.descriptor(o,t) for o,t in chosen)]
        object.__setattr__(self,'rotation',self.rotation+len(chosen))
        # Fair aging among residual wall updates. UNKNOWN receiver state is a
        # transfer opportunity, not proof of delivered/undelivered content.
        def rank(tid):
            items=candidates[tid];age=max(now-self.last_sent.get((p,o,tid,d[2]),now-96) for p,o,d,w,c in items)
            return (max(w for p,o,d,w,c in items)+1)*min(192,age)
        payload=[]
        for tid in sorted(candidates,key=rank,reverse=True)[:3]:
            payload.append((self.grid.tile(tid),s.tile(tid)))
        native=self.base.outgoing
        meta=zlib.compress(json.dumps(inventory,separators=(',',':')).encode(),3)
        while True:
            msg=native[:4]+(native[4]+((TAG,meta,tuple(payload)),),)+native[5:]
            size=len(pickle.dumps(msg,protocol=5))
            if size<=32768 or not payload:break
            payload.pop()
        if size>32768:
            meta=zlib.compress(b'[]');msg=native[:4]+(native[4]+((TAG,meta,()),),)+native[5:]
        self.base.outgoing=msg
        n.counts['maximum_packet_bytes']=max(n.counts['maximum_packet_bytes'],len(pickle.dumps(msg,protocol=5)))
        for tile,parts in payload:
            tid=tile[0];items=candidates[tid]
            for peer,origin,d,w,c in items:self.last_sent[peer,origin,tid,d[2]]=now
            self.dtn_events.append(dict(step=now,event='dtn_prepared',tile=tid,targets=sorted({x[0] for x in items}),origins=sorted({x[1] for x in items})))
        n.counts['delta_fact_tiles_prepared']+=len(payload)
    def receive(self,messages,now):
        for item in messages:
            before=self.base.received_packets;super().receive((item,),now)
            if self.base.received_packets==before:continue
            packet=item[1];sender=packet[1]
            for ext in packet[4][6:]:
                if not (isinstance(ext,tuple) and len(ext)==3 and ext[0]==TAG):continue
                dec=zlib.decompressobj();raw=dec.decompress(ext[1],65537)
                if len(raw)>65536 or dec.unconsumed_tail or not dec.eof:continue
                for origin,tid,token,stamp,versions in json.loads(raw):
                    if not 0<=origin<self.network.n or not 0<=tid<self.grid.tile_rows*self.grid.tile_cols or not 0<=stamp<=now:continue
                    v=bytes.fromhex(versions)
                    if len(v)!=4*self.grid.state[self.grid._slice(tid)].size:continue
                    self.have.setdefault(sender,{})[origin,tid]=(token,stamp,v,now)
                for tile,parts in ext[2]:
                    tid=tile[0]
                    if not 0<=tid<self.grid.tile_rows*self.grid.tile_cols:continue
                    sl=self.grid._slice(tid);size=self.grid.state[sl].size
                    if len(tile)!=5 or tuple(map(len,tile[1:]))!=(size,4*size,2*size,4*size):continue
                    val=np.frombuffer(tile[1],np.uint8);clock=np.frombuffer(tile[2],'<i4');sem=np.frombuffer(tile[4],'<i4')
                    if np.any(val>3) or np.any(clock<0) or np.any(clock>now) or np.any(sem<0) or np.any(sem>clock+1) or np.any((val==3)&(sem==0)):continue
                    fact_before=self.grid.state[sl].copy();self.grid.merge((tile,),now)
                    updates=self.network.store.absorb(tid,parts,now,sender)
                    if updates:self.network.fused_receipts(updates,now)
                    nnew=sum(u['cells'] for u in updates);changed=int(np.count_nonzero(fact_before!=self.grid.state[sl]))
                    self.network.counts['delta_fact_tiles_received']+=1;self.network.counts['delta_source_cells_fused']+=nnew
                    self.dtn_events.append(dict(step=now,event='dtn_fused',sender=sender,tile=tid,source_cells=nnew,fact_cells=changed,origins=[u['origin_id'] for u in updates]))
                    for u in updates:self.network.log('source_fused',now,**{k:v for k,v in u.items() if k!='step'})


class DeliveryNetwork(CollectionNetwork):
    def schedule(self,body,now):
        radio=self.d.radio
        # A concrete content mismatch is required before retaining a movement
        # contract. Natural radio anti-entropy itself needs no navigation task.
        if not hasattr(radio,'needed'):return None
        if not any(radio.needed(i,now,True) for i in body['members'] if i!=self.id):return None
        plan=super().schedule(body,now)
        if plan is not None:
            plan['meaning']='conditional content-target collection; already-linked transfer never owns navigation'
        return plan


class DeliveryFlow(CollectionFlow):
    """Existing temporal plans, selected per actionable leg, not one locked group.

    A linked transfer is passive. Changed content, a feasible reservation and an
    end-to-end candidate route are required to interrupt a normal frontier.
    """
    def __init__(self,d,n):
        super().__init__(d,n);self.attempted=set();self.last_gain=0;self.last_cells=0
    def close_leg(self,now,reason):
        a=self.active
        if a is None:return
        if a['key'] is None:
            key=a['leg_id'];self.log('collection_leg_end',now,leg=key,receiver=a['receiver'],sources=sorted(a['fused_sources']),reason=reason,partial=bool(a['fused_sources']))
            self.finished.append({**a,'ended':now,'success':bool(a['fused_sources']),'reason':reason});self.active=None;self.transition('EXPLORE',now,reason)
        else:super().close_leg(now,reason)
    def plans(self,now):
        return [g['body']['collection'] for g in self.net.groups.values() if g['body'].get('collection') and self.id in g['body']['members'] and now<g['body']['collection']['finish']]
    def candidate(self,now):
        native=[(self.d.grid.known_count,self.id)]
        native.extend((p[4],p[0]) for p in self.d.radio.peers.values() if p[5] and now-p[1]<=self.d.p.candidate_ttl)
        return max(native,key=lambda x:(x[0],-x[1]))[1]
    def has_chain(self,leg,plan,now):
        sink=self.candidate(now)
        if leg['receiver']==sink:return True
        # Only an already confirmed later reservation constitutes a relay path.
        return any(x['sender']==leg['receiver'] and x['receiver']==sink and x['window'][0]>=leg['window'][1] for p in self.plans(now) for x in p['legs'])
    def update(self,obs,now):
        self.delivery_ack(now)
        if now>=self.next_update:
            self.next_update=now+24;self.forecast.update(now,self.d._misc_data.max_timestep_limit or now+1000,self.d.marginal_finish.last,self.d.grid.known_count,self.d.grid.cell_count,self.d.carried_bombs_count(),list(self.net.plans.values()))
        self.net.observe(obs,now)
        if self.active is not None:
            a=self.active;peer=a['receiver'];receiver=a['leg']['receiver'];is_receiver=self.id==receiver
            if now-self.net.direct.get(peer,-9999)<=12 and self.net.direct[peer]>=a['started']:
                if a['linked'] is None:
                    a['linked']=now;self.log('collection_contact',now,leg=a['leg_id'],peer=peer,position=tuple(map(float,obs.position)))
                    # Entering radio range ends navigation ownership immediately;
                    # native movement/exploration can continue while data streams.
                    if a['key'] is not None:self.d.missions.finish(a['key'],now,'succeeded','ACTUAL_CONTACT_PASSIVE_TRANSFER');a['key']=None
                self.transition('DELIVERY_PENDING',now,'PASSIVE_ACTUAL_LINK')
            total=0
            for origin in a['leg']['sources']:
                receipt=self.net.receipts.get(f'{receiver}:{origin}',{})
                total+=receipt.get('cells_total',0)
                if receipt.get('generated',-1)>=a['started'] and receipt.get('cells_total',0)>a['base_cells'].get(origin,0) and origin not in a['fused_sources']:
                    a['fused_sources'].append(origin);self.log('collection_native_fusion',now,leg=a['leg_id'],origin=origin,receiver=receiver,original_step=receipt['original_step'],scope='SINK_CANDIDATE_PARTIAL' if receiver==a['sink'] else 'RELAY_PARTIAL',position=tuple(map(float,obs.position)))
            if total>self.last_cells:self.last_cells=total;self.last_gain=now
            reason=None
            if now>=a['expires']:reason='BOUNDED_TRANSFER_ENDED'
            elif a['linked'] is not None and now-self.net.direct.get(peer,-9999)>18:reason='NATURAL_LINK_LOST'
            elif a['linked'] is not None and now-self.last_gain>=24:reason='NO_NEW_SOURCE_FUSION'
            elif a['key'] is not None:
                r=self.d.missions.records.get(a['key'])
                if r is None or r.status in TERMINAL:reason='MISSION_'+('MISSING' if r is None else r.reason)
            if reason:self.close_leg(now,reason)
        if self.active is not None:return
        plans=self.plans(now);choices=[]
        for plan in plans:
            for leg in plan['legs']:
                if self.id not in (leg['sender'],leg['receiver']) or leg['id'] in self.attempted:continue
                start,end=leg['window']
                if now>=end:continue
                peer=leg['receiver'] if self.id==leg['sender'] else leg['sender']
                linked=now-self.net.direct.get(peer,-9999)<=12
                missing=(self.d.radio.needed(peer,now,True) if self.id==leg['sender'] else self.d.radio.incoming(peer))
                if not missing:continue
                if not linked and not self.has_chain(leg,plan,now):continue
                route=self.contact_route(obs,leg,now)
                if route is None:continue
                due=start-route['travel_time']-max(24,self.W/2)*getattr(self,'return_lead_scale',1.)
                if not linked and now<due:continue
                if not linked and (self.busy() or now+route['travel_time']+24>=end):continue
                if not linked:
                    walls=sum(x[3] for x in missing);value=getattr(self,'delivery_value_weight',50)*walls/max(64,int(np.count_nonzero(self.d.grid.state==2)))
                    task=self.d.missions.active;F=0 if task is None else task.task.cost/max(1,self.d.p.cruise_speed)
                    occupation=getattr(self,'occupation_weight',1.)*self.local_value()*min(1,route.get('path_debt',route['travel_time'])/self.W) if F else 0
                    cost=.1*(time_score(now,self.d._misc_data.max_timestep_limit)-time_score(now+route['travel_time']+24,self.d._misc_data.max_timestep_limit))
                    if value<=cost+occupation:continue
                choices.append((not linked,end,plan,leg,route,missing))
        if not choices:return
        _,end,plan,leg,route,missing=min(choices,key=lambda x:(x[0],x[1],x[3]['id']))
        self.contract=plan;self.attempted.add(leg['id'])
        peer=leg['receiver'] if self.id==leg['sender'] else leg['sender']
        if now-self.net.direct.get(peer,-9999)<=12:
            receiver=leg['receiver'];base={o:self.net.receipts.get(f'{receiver}:{o}',{}).get('cells_total',0) for o in leg['sources']}
            self.active=dict(request='passive:'+leg['id']+':'+str(self.id),key=None,leg_id=leg['id'],leg=leg,
                receiver=peer,sink=plan['sink'],started=now,expires=min(leg['window'][1],now+self.W//2),
                window=leg['window'],route=route,base_cells=base,fused_sources=[],linked=now,source_version=self.store.local_version,benefit_proxy=0.)
            self.log('passive_exchange',now,leg=leg['id'],peer=peer,known_missing_tiles=len({x[1] for x in missing}))
            self.transition('DELIVERY_PENDING',now,'ALREADY_LINKED_NO_NAVIGATION_TASK')
        else:self.start_leg(leg,route,now)
        if self.active is not None:self.last_gain=now;self.last_cells=sum(self.active['base_cells'].values())
    def contact_route(self,obs,leg,now):
        route=super().contact_route(obs,leg,now)
        if route is None:return None
        active=self.d.missions.active
        if active is None or active.task.kind!='frontier':return route
        p=self.d.planner;F=p.snapshot.cell(active.task.target);C=p.snapshot.cell(leg['target']);P=p.snapshot.cell(obs.position)
        if F is None or C is None or P is None:return route
        from swarm_rescue.solutions.components.frontier_planner import reachable_paths
        search=reachable_paths(p.walkable,F,p.p.max_expansions)
        if search is not None and search[0][C]>=0 and search[0][P]>=0:
            scale=self.d.grid.p.resolution/max(1,self.d.p.cruise_speed)
            route['path_debt']=max(0.,route['path_pC']+float(search[0][C]-search[0][P])*scale)
        return route
    def gate(self,now):
        if self.gate_start is None:self.gate_start=now
        a=self.active;wait=False
        if a is not None and a['key'] is not None and a['expires']-now<=self.W and now-self.gate_start<self.W:
            cost=.1*(time_score(now,self.d._misc_data.max_timestep_limit)-time_score(a['expires'],self.d._misc_data.max_timestep_limit))
            wait=a['benefit_proxy']>cost
        self.log('collection_submit_gate',now,wait=bool(wait),spent=now-self.gate_start,reason='LIVE_CONTENT_TARGET_ROUTE' if wait else 'NO_EXECUTABLE_DELIVERY_WAIT')
        return bool(wait)
