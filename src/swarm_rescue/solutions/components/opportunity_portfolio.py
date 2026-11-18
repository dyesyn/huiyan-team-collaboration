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
    #: Fraction of the grid this drone has seen (own observations plus anything
    #: a teammate broadcast). Refreshed with the field, read by the release
    #: window: how much of the map you know is the only quantity that says
    #: whether a bomb's value is measured against a corner or against the map.
    known_fraction = 0.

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
        cells=max(1,int(grid.rows)*int(grid.cols))
        self.known_fraction=float(getattr(grid,'known_count',0))/cells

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


#: How far a drone will walk out of its way for a better footprint.
#:
#: A wider reach was tried and reverted: at 200 px / 110 px detour the policy
#: started offering the tightest known pockets 100-110 px off its route, and
#: those are precisely the places the release handshake cannot execute. On
#: Map06 four of five drones spent their whole 96-step task budget walking at a
#: corner and still had not lowered a bomb (``active_budget`` /
#: ``measured_approach_no_progress``), scoring 22.2 wall against 33.7 with the
#: old reach. Dropping where the drone already stands is worth more than a
#: better site it cannot reach, so the search stays local.
PORTFOLIO_REACH = 112.
PORTFOLIO_DETOUR = 48.
#: Two-stop route bound; unchanged with the reach.
PAIR_ROUTE = 224.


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
                if first['cost']+math.dist(first['target'],other['target'])>PAIR_ROUTE:continue
                score=increment-.8*math.dist(first['target'],other['target'])
                if second is None or score>extra:second,extra=other,score
        utility=first['value']+.85*max(0.,extra)-1.5*first['cost']-3*first['detour']
        if best is None or utility>best['utility']:
            best=dict(first=first,second=second,union=first['value']+(0. if second is None else float(weights[second['mask']&~first['mask']].sum())),utility=utility)
    return best


def local_portfolio(grid,obs,angles,field,events,now,parameters,goal,inventory):
    snapshot=GridSnapshot.from_grid(NavigationView(grid));start=snapshot.cell(obs.position)
    if start is None:return None
    res=snapshot.resolution;halo=int(math.ceil(PORTFOLIO_REACH/res))+6;r,c=start
    top,left=max(0,r-halo),max(0,c-halo);bottom,right=min(grid.rows,r+halo+1),min(grid.cols,c+halo+1)
    patch=snapshot.state[top:bottom,left:right]
    safe=traversable(GridSnapshot(patch,res,patch.shape[1]*res,patch.shape[0]*res),parameters)
    search=reachable_paths(safe,(r-top,c-left),safe.size)
    if search is None:return None
    cells=np.argwhere((search[0]>=0)&(search[0]*res<=PORTFOLIO_REACH));reachable=np.zeros_like(grid.state,bool)
    candidates=[]
    for ar,ac in cells:
        cell=(int(ar+top),int(ac+left));target=snapshot.world(cell);cost=float(search[0][ar,ac]*res)
        detour=max(0.,cost+math.dist(target,goal)-math.dist(obs.position,goal))
        if detour>PORTFOLIO_DETOUR:continue
        reachable[cell]=True
        candidates.append(dict(cell=cell,target=target,cost=cost,detour=detour,family='uniform'))
    # Keep the feature extractor local, including a blast-radius halo, and never
    # smaller than the blast radius plus a margin.
    halo=max(int(math.ceil(field.radius/res))+20,int(math.ceil((field.radius+PORTFOLIO_REACH)/res))+4)
    rt=max(0,r-halo);cl=max(0,c-halo);rb=min(grid.rows,r+halo+1);cr=min(grid.cols,c+halo+1)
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
    # One pixel window shared by every footprint query, sized to the blast disk
    # of the *farthest* candidate: a window of radius+120 truncates the walls of
    # anything past 120 px and would quietly score distant sites as worthless.
    pixels=field.pixels(grid,obs.position,field.radius+PORTFOLIO_REACH)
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
    #: A pair is only worth waiting for when releasing now would waste about
    #: half of the achievable two-bomb union. The inherited 0.90 ratio means
    #: "refuse unless this is the pair optimum", which on a two-bomb stock over
    #: a large map refuses almost every real opportunity (279 refusals on
    #: Map06, one bomb actually released).
    PAIR_RETAIN_RATIO = .55
    #: Steps left at which a still-carried bomb is spent on any positive site.
    SPEND_STEPS = 40
    #: Quality bar as a fraction of the best single-bomb footprint the known map
    #: currently offers. ``scale`` is 2*R*resolution -- "one wall crossing the
    #: blast circle" -- which on Map06 (R=132, res=8) is 2112 px against a
    #: 20 000 px field maximum, so the old 1.1*scale bar accepted the first
    #: wall-dense corner it met and scored ~4 % of the reference optimum per
    #: bomb. Anchoring to the field maximum asks for a comparable site instead.
    CEILING_FRACTION = .45

    #: A bomb's value is only meaningful relative to *how much map is known*.
    #: Replaying the recorded snapshots and greedily placing all ten bombs on the
    #: team's own known walls at each step, scored against truth walls:
    #:
    #:   Map06  40.1 at step 300, 57.5 at 900, 68.2 at 1200, 83.4 at 2400, 95.3 final
    #:   Map08   8.7 at step 300, 15.4 at 900, 29.9 at 1200, 69.1 at 1800, 68.5 final
    #:
    #: Those rounds scored 34.8 and 12.6 because they released seven and eight
    #: bombs before step 500: each hit ~87 % of the ceiling *of that moment*,
    #: which is why the relative gate below could never see the mistake. The
    #: field's own maximum is no help either -- it saturates as soon as one dense
    #: corner is seen (Map08 reaches 63 % of its final field max at 6 % coverage),
    #: so the only honest signal is how many cells are known. Waiting is almost
    #: free: one placement costs 40-100 of thousands of steps.
    RELEASE_KNOWLEDGE = .46
    RELEASE_PROGRESS = .58
    #: Once the window is open, the last slice of the budget stops being choosy.
    #: A carried bomb is charged twice (the wall term is a ratio and the
    #: difficulty term multiplies the placed fraction), so any positive footprint
    #: beats the walk home. The inherited ``SPEND_STEPS`` only fires at 40 steps
    #: left, which is less than one declare-two-broadcast handshake plus the
    #: approach, so in practice it released nothing: Map06 ended carrying six.
    TAIL_RATIO = .22
    TAIL_FLOOR = 1.

    def __init__(self):
        super().__init__();self.plan=None;self.limit=None;self.settle_at_target=False
        self.field=None
        self.window_opened=False

    def ceiling_value(self):
        remaining=getattr(self.field,'remaining',None)
        return 0. if remaining is None else float(np.max(remaining))

    def release_progress(self,now,remaining_steps):
        """How far through the *usable* round we are, discounted by knowledge.

        1.0 means "bombs may be spent". ``remaining_steps`` is the drone's own
        budget, which already folds in the wall clock -- a CPU-starved round
        that really ends at step 2200 of 5400 reports a small budget there, so
        progress still reaches 1 before the round dies. That is also why there
        is no separate deadline override: a closed window cannot outlive the
        budget it is measured against.
        """
        if not math.isfinite(remaining_steps):
            return 1.
        if float(getattr(self.field,'known_fraction',0.))>=self.RELEASE_KNOWLEDGE:
            return 1.
        horizon=max(1.,float(now)+max(0.,float(remaining_steps)))
        return float(np.clip(float(now)/horizon/self.RELEASE_PROGRESS,0.,1.))

    def release_open(self,now,remaining_steps):
        return self.release_progress(now,remaining_steps)>=1.

    def threshold(self,now,inventory,remaining_steps,scale,opportunity):
        _,reserve=super().threshold(now,inventory,remaining_steps,scale,opportunity)
        historical=self.last['historical']
        ceiling=self.ceiling_value()
        quality=max(1.35*scale,max(0.,self.CEILING_FRACTION)*ceiling,.90*historical)
        if self.initial_inventory and inventory<self.initial_inventory and self.limit and now<.30*self.limit:
            quality=max(quality,1.35*scale)
        patience=float(np.clip((remaining_steps/max(1,inventory)-45)/220.,0.,1.))
        threshold=max(64.,.12*scale,quality*patience)
        self.last['threshold']=threshold
        self.last['ceiling']=ceiling
        opened=self.release_open(now,remaining_steps)
        self.last['knowledge']=float(getattr(self.field,'known_fraction',0.))
        self.last['progress']=self.release_progress(now,remaining_steps)
        self.last['window']=opened
        if opened and not self.window_opened:
            self.window_opened=True;self.counts['window_opened']+=1
        if not opened:
            self.counts['window_blocked']+=1
        return threshold,reserve

    def decide(self,now,inventory,remaining_steps,scale,current,nearby,safety):
        # Carrying a bomb to the whistle scores nothing: the wall term is a
        # ratio and the difficulty term is multiplied by the placed fraction,
        # so an unspent bomb is charged twice. Spend on any positive footprint.
        if (safety and inventory>0 and remaining_steps<=self.SPEND_STEPS
                and current>=max(96.,.12*scale)):
            self.last.update(step=int(now),reason='deadline_spend',accepted=True,
                             current=float(current),nearby=float(nearby))
            self.counts['deadline_spend']+=1
            return True
        if (safety and inventory>0 and current>=self.TAIL_FLOOR*scale
                and math.isfinite(remaining_steps)
                and remaining_steps<=self.TAIL_RATIO*(now+max(0.,remaining_steps))):
            self.last.update(step=int(now),reason='tail_spend',accepted=True,
                             current=float(current),nearby=float(nearby))
            self.counts['tail_spend']+=1
            return True
        # The window is a *when* decision, so it belongs at the drop itself. The
        # portfolio offer is only one of the two ways a bomb leaves the rack;
        # gating the offer alone still let eight of ten bombs go at step 108-264
        # on Map06, because they came from this standing-spot path instead.
        # Gated only for a field that can measure knowledge, so the older
        # policies on other fields keep their old behaviour.
        if hasattr(self.field,'known_fraction') and not self.release_open(now,remaining_steps):
            self.last.update(step=int(now),reason='release_window',accepted=False,
                             current=float(current),nearby=float(nearby))
            return False
        accepted=super().decide(now,inventory,remaining_steps,scale,current,nearby,safety)
        plan=self.plan
        if accepted and not self.settle_at_target and not self.last['reserve'] and plan is not None and now-plan['created']<=36:
            near=max(q['value'] for q in plan['alternatives'])
            # A very good present opportunity never waits for an ideal future.
            exceptional=current>=max(1.8*scale,.97*near)
            better=near>current+.18*scale and current<.85*near
            pair_loss=inventory>1 and plan['current_union']<self.PAIR_RETAIN_RATIO*plan['union']
            if not exceptional and (better or pair_loss):
                self.last.update(reason='retain_local_pair',accepted=False)
                self.counts['retain_local_pair']+=1;return False
        return accepted
