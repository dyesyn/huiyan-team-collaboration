"""V11 bounded two-bomb opportunities. Legal maps/measurements only."""
import math
import cv2
import numpy as np
from swarm_rescue.solutions.components.fused_v5_placement import VerifiedWallValue
from swarm_rescue.solutions.components.fused_placement import OpportunityTiming
from swarm_rescue.solutions.components.geometric_placement import proposals
from swarm_rescue.solutions.components.frontier_planner import GridSnapshot,traversable,reachable_paths,reconstruct_path
from swarm_rescue.solutions.components.nonwall_semantics import NavigationView


class PixelWallValue(VerifiedWallValue):
    """Exact clipped outer-frame weight; strict WALL, unchanged map export."""
    def mass(self,grid):
        res=grid.p.resolution
        rows,cols=np.indices(grid.state.shape)
        rh=np.minimum(res,grid.height-rows*res);cw=np.minimum(res,grid.width-cols*res)
        ir=np.maximum(0,np.minimum(rows*res+rh,grid.height-6)-np.maximum(rows*res,7))
        ic=np.maximum(0,np.minimum(cols*res+cw,grid.width-6)-np.maximum(cols*res,7))
        return (.5*(rh*cw+ir*ic)*(grid.state==2)*(~grid.nonwall.mask)*self.verification.weights()).astype(np.float32)

    def refresh(self,grid,obs,events,now):
        super().refresh(grid,obs,events,now)
        # The inherited convolution is an inexpensive shortlist only. Final
        # candidates and release gates share the same pixel-footprint query.

    def pixels(self,grid,center,extent):
        res=grid.p.resolution;x,y=center
        r0=max(0,int((grid.height/2-y-extent)//res));r1=min(grid.rows,int((grid.height/2-y+extent)//res)+1)
        c0=max(0,int((x+grid.width/2-extent)//res));c1=min(grid.cols,int((x+grid.width/2+extent)//res)+1)
        state=grid.state[r0:r1,c0:c1]
        raw=np.repeat(np.repeat(state==2,res,0),res,1)
        rr,cc=np.nonzero(raw);rr+=r0*res;cc+=c0*res
        keep=(rr<grid.height)&(cc<grid.width);rr,cc=rr[keep],cc[keep]
        weights=np.where((rr<=6)|(cc<=6)|(rr>=grid.height-6)|(cc>=grid.width-6),.5,1.)
        valid=(~grid.nonwall.mask[rr//res,cc//res])*self.verification.weights()[rr//res,cc//res]
        return cc-grid.width/2,grid.height/2-rr,weights,valid

    def footprint(self,grid,obs,events,now,position=None,pixels=None):
        position=obs.position if position is None else position
        if position is None:return dict(raw_total=0.,total=0.,remaining=0.,confirmed_remaining=0.,discounted=0.,refuted=0.),np.zeros(0,bool),np.zeros(0)
        radius=round(.12*min(grid.width,grid.height))
        xx,yy,raw,valid=self.pixels(grid,position,radius) if pixels is None else pixels
        mask=(xx-position[0])**2+(yy-position[1])**2<=radius**2
        confirmed=np.zeros(len(xx),bool);planned=confirmed.copy()
        for x,y in self.sites(obs,events):confirmed|=(xx-x)**2+(yy-y)**2<=radius**2
        for record in self.ledger.blocking(now):
            x,y=record[4];planned|=(xx-x)**2+(yy-y)**2<=radius**2
        weighted=raw*valid;remaining=mask&~confirmed&~planned
        total=float(weighted[mask].sum());base=float(weighted[mask&~confirmed].sum());gain=float(weighted[remaining].sum())
        raw_total=float(raw[mask].sum())
        return dict(raw_total=raw_total,total=total,confirmed_remaining=base,remaining=gain,discounted=total-gain,refuted=raw_total-total),remaining,weighted

    def final(self,grid,obs,events,now,position=None):
        return self.footprint(grid,obs,events,now,position)[0]


def ray_status(obs,angles,target,padding=17.):
    """Measured free corridor at the target bearing: clear/blocked/unknown.

    Two neighboring beams must clear the hull depth. A single noisy miss cannot
    certify a supposed FREE point inside an opaque obstacle.
    """
    delta=np.asarray(target)-obs.position;distance=float(np.linalg.norm(delta))
    if distance<8:return 'clear'
    gaps=np.abs((np.asarray(angles)-math.atan2(delta[1],delta[0])+obs.heading+math.pi)%(2*math.pi)-math.pi)
    ids=np.argsort(gaps)[:3];ranges=np.asarray(obs.lidar)[ids]
    valid=np.isfinite(ranges)&(ranges>0)&(gaps[ids]<.12)
    if valid.sum()<2:return 'unknown'
    readings=ranges[valid]
    if np.count_nonzero(readings>=distance+padding)>=2:return 'clear'
    if np.count_nonzero(readings<distance-12)>=2:return 'blocked'
    return 'unknown'


def weighted_pair(candidates,weights,inventory):
    """At most two covers; second value is set difference, never circle area."""
    best=None
    for first in candidates:
        second=None;extra=0.
        if inventory>1:
            for other in candidates:
                if math.dist(first['target'],other['target'])<24:continue
                increment=float(weights[other['mask']&~first['mask']].sum())
                # A local two-stop route is bounded independently of gain.
                if first['cost']+math.dist(first['target'],other['target'])>224:continue
                score=increment-.8*math.dist(first['target'],other['target'])
                if second is None or score>extra:second,extra=other,score
        utility=first['value']+.85*max(0.,extra)-1.5*first['cost']-3*first['detour']
        if best is None or utility>best['utility']:
            best=dict(first=first,second=second,union=first['value']+(0. if second is None else float(weights[second['mask']&~first['mask']].sum())),utility=utility)
    return best


def local_portfolio(grid,obs,angles,field,events,now,parameters,goal,inventory):
    snapshot=GridSnapshot.from_grid(NavigationView(grid));start=snapshot.cell(obs.position)
    if start is None:return None
    res=snapshot.resolution;halo=int(math.ceil(112/res))+6;r,c=start
    top,left=max(0,r-halo),max(0,c-halo);bottom,right=min(grid.rows,r+halo+1),min(grid.cols,c+halo+1)
    patch=snapshot.state[top:bottom,left:right]
    safe=traversable(GridSnapshot(patch,res,patch.shape[1]*res,patch.shape[0]*res),parameters)
    search=reachable_paths(safe,(r-top,c-left),safe.size)
    if search is None:return None
    cells=np.argwhere((search[0]>=0)&(search[0]*res<=112));reachable=np.zeros_like(grid.state,bool)
    candidates=[]
    for ar,ac in cells:
        cell=(int(ar+top),int(ac+left));target=snapshot.world(cell);cost=float(search[0][ar,ac]*res)
        detour=max(0.,cost+math.dist(target,goal)-math.dist(obs.position,goal))
        if detour>48:continue
        reachable[cell]=True
        candidates.append(dict(cell=cell,target=target,cost=cost,detour=detour,family='uniform'))
    # Keep the feature extractor local, including a blast-radius halo.
    halo=int(math.ceil(field.radius/res))+20;rt=max(0,r-halo);cl=max(0,c-halo);rb=min(grid.rows,r+halo+1);cr=min(grid.cols,c+halo+1)
    geometries=proposals(grid.state[rt:rb,cl:cr],reachable[rt:rb,cl:cr],res,field.radius)
    families={}
    for g in geometries:families.setdefault((g.cell[0]+rt,g.cell[1]+cl),set()).add(g.family)
    pool=[]
    for item in candidates:
        cell=item['cell'];family=families.get(cell)
        if family:item['family']='+'.join(sorted(family))
        if family or cell[0]%2==0 and cell[1]%2==0:
            item['estimate']=field.value(item['target'])-1.5*item['cost']-3*item['detour'];pool.append(item)
    ranked=sorted(pool,key=lambda q:-q['estimate'])[:12]
    for family in ('straight','corridor','group','L','T'):
        options=[q for q in pool if family in q['family'].split('+')]
        if options:
            candidate=max(options,key=lambda q:q['estimate'])
            if all(q['cell']!=candidate['cell'] for q in ranked):ranked.append(candidate)
    pixels=field.pixels(grid,obs.position,field.radius+120)
    current_gain,current_mask,weights=field.footprint(grid,obs,events,now,pixels=pixels)
    current=dict(target=tuple(obs.position),cost=0.,detour=0.,family='current',value=current_gain['remaining'],mask=current_mask)
    good=[current]
    for item in ranked:
        if ray_status(obs,angles,item['target'])!='clear':continue
        path=reconstruct_path(search,(item['cell'][0]-top,item['cell'][1]-left))
        if not path:continue
        # Existing BFS checks the complete map corridor; fresh radar checks
        # its first 32px as well as the endpoint, independently of map FREE.
        ahead=snapshot.world((path[min(4,len(path)-1)][0]+top,path[min(4,len(path)-1)][1]+left))
        if ray_status(obs,angles,ahead)=='blocked':continue
        gain,mask,_=field.footprint(grid,obs,events,now,item['target'],pixels)
        item.update(value=gain['remaining'],mask=mask);good.append(item)
    plan=weighted_pair(good,weights,inventory)
    now_union=current['value']
    if inventory>1:
        now_union+=max((float(weights[q['mask']&~current_mask].sum()) for q in good if math.dist(q['target'],current['target'])>=24),default=0.)
    plan.update(current=current['value'],current_union=now_union,count=len(good),created=now,
                alternatives=[{k:v for k,v in q.items() if k not in ('mask','cell','estimate')} for q in good])
    plan['first']={k:v for k,v in plan['first'].items() if k not in ('mask','cell','estimate')}
    plan['second']=None if plan['second'] is None else {k:v for k,v in plan['second'].items() if k not in ('mask','cell','estimate')}
    return plan


class PortfolioTiming(OpportunityTiming):
    """History + bounded local alternatives; deadline relaxes, never zero wall."""
    def __init__(self):
        super().__init__();self.plan=None;self.limit=None;self.settle_at_target=False

    def threshold(self,now,inventory,remaining_steps,scale,opportunity):
        _,reserve=super().threshold(now,inventory,remaining_steps,scale,opportunity)
        historical=self.last['historical']
        quality=max(1.10*scale,.90*historical)
        if self.initial_inventory and inventory<self.initial_inventory and self.limit and now<.30*self.limit:
            quality=max(quality,1.35*scale)
        patience=float(np.clip((remaining_steps/max(1,inventory)-45)/220.,0.,1.))
        threshold=max(64.,.12*scale,min(2.*scale,quality)*patience)
        self.last['threshold']=threshold
        return threshold,reserve

    def decide(self,now,inventory,remaining_steps,scale,current,nearby,safety):
        accepted=super().decide(now,inventory,remaining_steps,scale,current,nearby,safety)
        plan=self.plan
        if accepted and not self.settle_at_target and not self.last['reserve'] and plan is not None and now-plan['created']<=36:
            near=max(q['value'] for q in plan['alternatives'])
            # A very good present opportunity never waits for an ideal future.
            exceptional=current>=max(1.8*scale,.97*near)
            better=near>current+.18*scale and current<.85*near
            pair_loss=inventory>1 and plan['current_union']<.90*plan['union']
            if not exceptional and (better or pair_loss):
                self.last.update(reason='retain_local_pair',accepted=False)
                self.counts['retain_local_pair']+=1;return False
        return accepted
