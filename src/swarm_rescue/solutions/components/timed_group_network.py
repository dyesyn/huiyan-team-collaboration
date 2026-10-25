"""Immutable-origin time plans and actual-fusion receipts on the native radio extension."""
import math,hashlib
import numpy as np
from swarm_rescue.solutions.components.source_group_radio import GroupNetwork
from swarm_rescue.solutions.components.frontier_planner import reachable_paths


class TimedGroupNetwork(GroupNetwork):
    def __init__(self,d):
        super().__init__(d);self.plans={};self.receipts={};self.fused_cells={};self.return_plans={}

    def decorate_context(self,context,now):
        flow=getattr(self.d,'return_flow',None)
        if flow is None:return
        context['time_plan']=flow.plan(now)
        context['return_plan']=flow.public_plan(now)
        context['local_version']=self.store.local_version
        event=self.d.radio.events.get(self.id)
        context['transfer_budget']=min(2*flow.W,max(20.,math.ceil((0 if event is None else event[1])/max(1,self.d.p.packet_tiles))*self.d.p.burst_period))
        context['contact_check_step']=flow.last_contact_check

    def decorate_group(self,body,now):
        plans=[self.peers[i].get('time_plan') for i in body['members']]
        plans=[p for p in plans if p is not None]
        if not plans:return
        W=self.d.marginal_finish.window;center=body['region']['center'];burdens={}
        planner=self.d.planner;search=None
        if planner.snapshot is not None and planner.walkable is not None:
            cell=planner.snapshot.cell(center)
            if cell is not None:search=reachable_paths(planner.walkable,cell,planner.p.max_expansions)
        for i in body['members']:
            p=self.peers[i];eta=None
            if search is not None:
                cell=planner.snapshot.cell(p['position'])
                if cell is not None and search[0][cell]>=0:eta=float(search[0][cell])*self.d.grid.p.resolution/max(1.,self.d.p.cruise_speed)
            burdens[str(i)]=dict(travel=eta,task_reserve=W if p.get('busy') else 0.,report_step=p['step'])
        early=min(p['early'] for p in plans);nominal=min(p['nominal'] for p in plans)
        known=[b['travel']+b['task_reserve'] for b in burdens.values() if b['travel'] is not None]
        lead=max(known,default=0.)+W
        transfer=max(self.peers[i].get('transfer_budget',W) for i in body['members'])
        end=early-W # reserve relay W/2 and uncertainty W/2 outside the meeting
        start=max(now+lead,end-max(W,transfer+24.))
        reliable=len(known)==len(burdens) and start+transfer<=end
        anchor=min(body['members'],key=lambda i:(float('inf') if burdens[str(i)]['travel'] is None else burdens[str(i)]['travel'],i))
        body['time_protocol']=dict(generated=int(now),early=early,nominal=nominal,
            window=[int(start),int(max(start,end))],burdens=burdens,anchor=anchor,
            reliability='AGREED_WINDOW' if reliable else 'LOW_RELIABILITY_CLUE',
            expires=int(max(start,end)+W),meaning='conditional attendance for data carriers and bounded anchor; cancellation propagates')

    def fused_receipts(self,updates,now):
        for u in updates:
            i=u['origin_id'];key=f'{self.id}:{i}'
            self.fused_cells[i]=self.fused_cells.get(i,0)+u['cells']
            tokens=dict(self.receipts.get(key,{}).get('tile_tokens',{}))
            tokens[str(u['tile'])]=[support_token(self.store,i,u['tile']),int(now)]
            self.receipts[key]=dict(tile_tokens=tokens,id=key,receiver=self.id,origin=i,generated=int(now),
                original_step=u['origin_observation_step'],fused_version=u['origin_version'],
                cells_total=self.fused_cells[i],scope='ACTUAL_FUSED_PARTIAL_SOURCE',last_relay=u['last_relay_id'])

    def receive(self,payload,sender,now):
        super().receive(payload,sender,now)
        for p in payload.get('time_plans',()):
            i=p.get('origin');t=p.get('generated',now+1)
            if type(i) is not int or not 0<=i<self.n or not 0<=t<=now:continue
            if not all(math.isfinite(p.get(k,float('nan'))) for k in ('early','nominal')) or p['nominal']<p['early']:continue
            if t>self.plans.get(i,{}).get('generated',-1):
                self.plans[i]=p
                self.log('time_plan_received',now,origin=i,generated=t,last_relay=sender,early=p['early'],nominal=p['nominal'])
        for r in payload.get('fusion_receipts',()):
            if not 0<=r.get('generated',now+1)<=now or r.get('scope')!='ACTUAL_FUSED_PARTIAL_SOURCE':continue
            key=r['id'];old=self.receipts.get(key,{})
            merged=dict(old.get('tile_tokens',{}))
            for tid,tok in r.get('tile_tokens',{}).items():
                if tok[1]>merged.get(tid,['',-1])[1]:merged[tid]=tok
            if r['generated']>old.get('generated',-1):self.receipts[key]={**r,'tile_tokens':merged}
            elif old:old['tile_tokens']=merged
        for r in payload.get('return_plans',()):
            if not 0<=r.get('generated',now+1)<=now<r.get('expires',0):continue
            key=r['id'];old=self.return_plans.get(key,{})
            if r['generated']>old.get('generated',-1):self.return_plans[key]=r

    def packet(self,now):
        flow=getattr(self.d,'return_flow',None)
        if flow is not None:
            self.plans[self.id]=flow.plan(now)
            p=flow.public_plan(now)
            if p is not None:self.return_plans[p['id']]=p
        base=super().packet(now)
        receipts=[]
        for row in self.receipts.values():
            tokens=row.get('tile_tokens',{});keys=sorted(tokens,key=int);count=len(keys)
            # Bounded rotation, NOT a new fusion clock. Newest plus rotating
            # older tokens let an origin learn precise tile delivery gradually.
            recent=sorted(keys,key=lambda k:tokens[k][1],reverse=True)[:4]
            start=(now//max(1,self.d.p.burst_period)*4)%max(1,count)
            selected=set(recent+[keys[(start+j)%count] for j in range(min(4,count))])
            receipts.append({**row,'tile_tokens':{k:tokens[k] for k in selected}})
        base.update(time_plans=tuple(self.plans.values()),fusion_receipts=tuple(receipts),
            return_plans=tuple(p for p in self.return_plans.values() if p['expires']>now))
        return base


def support_token(store,origin,tile):
    sl=store.grid._slice(tile);h=hashlib.blake2s(digest_size=8)
    for plane in (store.values[origin][sl],store.clocks[origin][sl],store.versions[origin][sl]):h.update(plane.tobytes())
    return h.hexdigest()
