"""Bounded native-radio gossip, joint-plan acknowledgements and freeze receipts."""
from collections import Counter
import hashlib
import json
import math
import pickle
import zlib
import numpy as np
from swarm_rescue.solutions.components.swarm_planning import joint_search

TAG='swarm-motion-v1'


def source_digest(store,origin):
    if origin not in store.values:return None
    return hashlib.sha256(store.values[origin].tobytes()+store.clocks[origin].astype('<i4').tobytes()
                          +store.versions[origin].astype('<i4').tobytes()).hexdigest()[:24]


class SwarmProtocol:
    def __init__(self,owner):
        self.d=owner;self.id=int(owner.identifier);self.n=owner._team_size
        self.nodes={};self.proposal=None;self.acks={};self.commit=None;self.sequence=0
        self.last_search=-999;self.events=[];self.counts=Counter();self.prepare=None
        self.point_cursor=0;self.hyp_cursor=0;self.active_id=None;self.local_ack=None
        self.rejected_id=None

    def own(self,state,candidates,now,coverage):
        d=self.d
        compact=[]
        for candidate in candidates:
            row=dict(candidate)
            for field in ('prediction','path'):
                row[field]=[[round(float(v),2) for v in point] for point in row[field]]
            row['target']=[round(float(v),2) for v in row['target']]
            compact.append(row)
        node=dict(id=self.id,stamp=int(now),position=list(map(float,state[:2])),
            velocity=list(map(float,state[2:4])),heading=float(state[4]),target=d.swarm_planner.target,
            candidates=compact,candidate_stamp=d.candidate_stamp,
            known=d.grid.known_count,
            cloud_max=d.cloud.highwater(),cloud_own_sequence=d.cloud.sequence,
            cloud_digest=d.cloud.digest(),coverage_complete=coverage.get('complete',False),
            largest_hole=coverage.get('largest_area'),ack=self.local_ack,
            frozen=d.frozen,freeze_epoch=None if self.prepare is None else self.prepare['id'],
            frozen_source=source_digest(d.grid.origin_support,self.id) if d.frozen else None)
        if self.id==0:
            viable=[c for c in compact if c['kind'] in ('explore','recovery')]
            chosen=max(viable,key=lambda c:int(c['gain_bits'],16).bit_count()/max(32.,c['cost']),default=None)
            node['primary_direction']=None if chosen is None else (np.asarray(chosen['target'])-state[:2]).tolist()
        self.nodes[self.id]=node
        return node

    def receive(self,payload,sender,now):
        for node in payload.get('nodes',()):
            if not isinstance(node,dict):continue
            i=node.get('id');stamp=node.get('stamp',now+1)
            if (type(i) is not int or not 0<=i<self.n or not 0<=stamp<=now
                or len(node.get('position',()))!=2 or not all(math.isfinite(float(v)) for v in node['position'])
                or len(node.get('candidates',()))>4):continue
            if i==self.id:continue
            if stamp>self.nodes.get(i,{}).get('stamp',-1):
                self.nodes[i]=node
                self.d.cloud.enter(node['position'],now,origin=i,observation_stamp=stamp)
        points=[r for r in payload.get('points',()) if len(r)==5 and type(r[0]) is int and 0<=r[0]<self.n]
        self.counts['relayed_point_records_received']+=sum(r[0]!=sender and r[0]!=self.id
            and r[1] not in self.d.cloud.seen.get(r[0],()) for r in points)
        self.d.cloud.merge_points(points,now)
        self.d.cloud.merge_hypotheses(payload.get('hypotheses',()),now)
        proposal=payload.get('proposal')
        if proposal and proposal.get('leader')==0 and proposal['created']<=now<proposal['expires']:
            if self.proposal is None or proposal['created']>self.proposal['created']:
                self.proposal=proposal;self.local_ack=None
        commit=payload.get('commit')
        if commit and commit.get('leader')==0 and commit['committed']<=now<commit['expires']:
            if self.commit is None or commit['committed']>self.commit['committed']:self.commit=commit
        prepare=payload.get('prepare')
        if prepare and prepare.get('leader')==0 and prepare['created']<=now:
            if self.prepare is None or prepare['created']>self.prepare['created']:self.prepare=prepare

    def fresh(self,now):return {i:r for i,r in self.nodes.items() if 0<=now-r['stamp']<=16}

    def coordinate(self,now):
        p=self.proposal
        if p is not None and now<p['expires']:
            candidate=p['assignments'].get(str(self.id))
            if candidate is not None and self._validate(candidate):self.local_ack=p['id']
            self.acks={i:r.get('ack') for i,r in self.fresh(now).items()}
            self.acks[self.id]=self.local_ack
            if self.id==0 and all(self.acks.get(i)==p['id'] for i in range(self.n)):
                if self.commit is None or self.commit['id']!=p['id']:
                    self.commit={**p,'committed':int(now),'activate':int(now+4),'expires':int(now+40)}
                    self.events.append(dict(step=now,event='joint_committed',id=p['id'],tree=p['diagnostics'].get('tree')))
        if self.id!=0 or self.d.frozen:return
        pending=bool(p is not None and now<p['expires'] and (self.commit is None or self.commit['id']!=p['id']))
        if pending or now-self.last_search<12:return
        self.last_search=now
        assignments,diagnostics=joint_search(self.fresh(now),now,self.n)
        self.events.append(dict(step=now,event='joint_search',**diagnostics));self.counts['searches']+=1
        self.counts['combinations']+=diagnostics.get('tested',0)
        if assignments is None:return
        self.sequence+=1
        small={i:{k:v for k,v in c.items() if k not in ('prediction','arc_progress','gain_bits','feasible')} for i,c in assignments.items()}
        self.proposal=dict(id=f'joint:0:{self.sequence}',leader=0,created=int(now),expires=int(now+32),
                           assignments=small,diagnostics=diagnostics,
                           primary_direction=(np.asarray(small['0']['target'])-self.nodes[0]['position']).tolist())
        self.local_ack=self.proposal['id']

    def _validate(self,candidate):
        path=candidate.get('path',())
        if not 1<=len(path)<=64 or not all(len(p)==2 and all(math.isfinite(float(x)) for x in p) for p in path):return False
        if candidate.get('kind')=='placement':
            record=self.d.direct_record()
            return record is not None and record.task.key==candidate['key']
        for index,point in enumerate(path):
            if index==0:continue
            x,y=point;g=self.d.grid;r=int((g.height/2-y)//g.p.resolution);c=int((x+g.width/2)//g.p.resolution)
            snapshot=self.d.swarm_planner.snapshot
            state=g.state if snapshot is None else snapshot.state
            if not (0<=r<g.rows and 0<=c<g.cols) or state[r,c] in (2,3):return False
        return True

    def selected(self,now):
        c=self.commit
        if c is None or c['id']==self.rejected_id or not c['activate']<=now<c['expires']:return None
        # Stale reports never authorize another expansion. The executor brakes
        # while the existing wireless graph exchanges fresh evidence.
        if len(self.fresh(now))!=self.n:return None
        candidate=c['assignments'].get(str(self.id))
        return candidate if candidate is not None and self._validate(candidate) else None

    def reject_current(self,now,reason):
        if self.commit is not None:self.rejected_id=self.commit['id']
        self.events.append(dict(step=now,event='execution_replan',reason=reason))

    def tree_links(self,state,now):
        if self.commit is None:return []
        tree=self.commit['diagnostics'].get('tree') or {}
        neighbors=set()
        for child,parent in tree.items():
            child=int(child)
            if parent is not None:
                parent=int(parent)
                if child==self.id:neighbors.add(parent)
                if parent==self.id:neighbors.add(child)
        result=[]
        for i in neighbors:
            row=self.nodes.get(i)
            if row is None or now-row['stamp']>24:continue
            velocity=np.asarray(row['velocity'])
            point=np.asarray(row['position'])+velocity*min(8,now-row['stamp'])
            result.append((point,velocity))
        return result

    def begin_freeze(self,now):
        if self.id!=0 or self.prepare is not None and self.prepare.get('state')!='cancelled':return
        self.prepare=dict(id=f'coverage-freeze:{now}',leader=0,created=int(now),state='preparing')
        self.events.append(dict(step=now,event='coverage_prepare'))

    def cancel_freeze(self,now):
        if self.id!=0:return
        self.prepare=dict(id=f'coverage-cancel:{now}',leader=0,created=int(now),state='cancelled')
        self.events.append(dict(step=now,event='coverage_prepare_cancelled_new_hole'))

    def submitter(self,now):
        return max(self.fresh(now),key=lambda i:(self.nodes[i].get('known',0),-i),default=self.id)

    def fusion_ready(self,now):
        if self.prepare is None or self.prepare.get('state')!='preparing':return False
        nodes=self.fresh(now)
        if sorted(nodes)!=list(range(self.n)):return False
        if any(not r.get('frozen') or r.get('freeze_epoch')!=self.prepare['id'] for r in nodes.values()):return False
        if not self.d.cloud.contains_versions({i:r['cloud_own_sequence'] for i,r in nodes.items()}):return False
        if any(source_digest(self.d.grid.origin_support,i)!=r.get('frozen_source') for i,r in nodes.items()):return False
        # Hypothesis tombstones are part of the digest. No expired summary or
        # maximum map version is used as a substitute for actual source data.
        digest=self.d.cloud.digest()
        return all(r.get('cloud_digest')==digest and r.get('coverage_complete') for r in nodes.values())

    def packet(self,now):
        records=sorted(self.d.cloud.records.values())
        hypotheses=[self.d.cloud.hypotheses[k] for k in sorted(self.d.cloud.hypotheses)]
        def rotated(items,cursor,count):return [items[(cursor+i)%len(items)] for i in range(min(count,len(items)))] if items else []
        points=rotated(records,self.point_cursor,48);self.point_cursor+=len(points)
        hyps=rotated(hypotheses,self.hyp_cursor,32);self.hyp_cursor+=len(hyps)
        return dict(nodes=[r for r in self.nodes.values() if now-r['stamp']<=40],points=points,hypotheses=hyps,
                    proposal=self.proposal,commit=self.commit,prepare=self.prepare)


class SwarmWire:
    """One opaque metadata envelope; fact-radio semantics stay untouched."""
    def __init__(self,base,protocol):
        self.base=base;self.protocol=protocol;self.outgoing=('swarm-idle',protocol.id)
        self.counts=Counter()
    def __getattr__(self,name):return getattr(self.base,name)
    def message(self):return self.outgoing
    def prepare(self,now,*args,**kwargs):
        self.base.prepare(now,*args,**kwargs)
        native=self.base.message();meta=self.protocol.packet(now)
        for _ in range(8):
            blob=zlib.compress(json.dumps(meta,separators=(',',':')).encode(),3)
            outgoing=(TAG,native,blob);size=len(pickle.dumps(outgoing,protocol=5))
            if size<=32768:break
            if meta['points']:meta['points']=meta['points'][:len(meta['points'])//2]
            elif meta['hypotheses']:meta['hypotheses']=meta['hypotheses'][:len(meta['hypotheses'])//2]
            else:break
        if size>32768:
            # Preserve the existing bounded fact packet; metadata will retry.
            outgoing=native;self.counts['metadata_budget_deferred']+=1
        self.outgoing=outgoing;self.counts['maximum_packet_bytes']=max(self.counts['maximum_packet_bytes'],len(pickle.dumps(outgoing,protocol=5)))
    def receive(self,messages,now):
        for sender,message in messages:
            if isinstance(message,tuple) and len(message)==3 and message[0]==TAG:
                native,blob=message[1:];before=self.base.received_packets
                self.base.receive(((sender,native),),now)
                if self.base.received_packets==before:continue
                try:
                    dec=zlib.decompressobj();raw=dec.decompress(blob,262145)
                    if len(raw)>262144 or dec.unconsumed_tail or not dec.eof:
                        self.counts['expanded_metadata_rejected']+=1;continue
                    payload=json.loads(raw)
                    self.protocol.receive(payload,native[1],now)
                except (ValueError,TypeError,KeyError,zlib.error):self.counts['rejected_metadata']+=1
            else:self.base.receive(((sender,message),),now)
