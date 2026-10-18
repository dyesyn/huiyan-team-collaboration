"""Opt-in v11: bounded two-bomb opportunities over the unchanged v10 stack."""
from collections import Counter,deque
import math
import time
import numpy as np
from swarm_rescue.solutions.fused_v10_place_drone import FusedV10PlaceDrone
from swarm_rescue.solutions.components.opportunity_portfolio import PixelWallValue,PortfolioTiming,local_portfolio,ray_status
from swarm_rescue.solutions.components.mission_manager import NavigationTask,TERMINAL


class FusedV11PlaceDrone(FusedV10PlaceDrone):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.wall_value=PixelWallValue(self.intents,self.verification)
        self.planner.field=self.wall_value
        self.opportunity=PortfolioTiming()
        self.portfolio_events=deque(maxlen=180)
        self.portfolio_counts=Counter()
        self.last_portfolio=-10000
        self.approach_progress=None
        self.blocked_sites=deque(maxlen=12)

    def _placement_task_impl(self,obs,now):
        inventory=self.carried_bombs_count()
        if self.opportunity.initial_inventory is None:self.opportunity.initial_inventory=inventory
        self.opportunity.limit=self._misc_data.max_timestep_limit
        events=tuple(self.radio.bombs.values())
        # Set by the normal legal-observation seam below, never a second read.
        angles=self.portfolio_angles
        record=self.missions.records.get(self.local_key)
        if record is not None and record.status in TERMINAL:
            if self.last_local_record!=record.task.key:
                self.local_spent+=record.active_steps;self.last_local_record=record.task.key
                self.placement_trace.append(dict(step=now,event='local_terminal',key=record.task.key,
                    status=record.status,reason=record.reason,active_steps=record.active_steps))
                if record.status!='succeeded':self.blocked_sites.append((now,record.task.target))
                self.local_next=max(self.local_next,now+60)
            self.local_key=None;self.approach_progress=None;record=None
        current=0. if obs.position is None else self.wall_value.final(self.grid,obs,events,now)['remaining']
        threshold,reserve=self.opportunity.threshold(now,inventory,self.remaining_budget,self.wall_value.scale,current)
        limit=self._misc_data.max_timestep_limit
        hard_remaining=math.inf if limit is None else max(0.,self.p.emergency_step_fraction*limit-now)
        if record is not None and obs.position is not None:
            distance=math.dist(obs.position,record.task.target)
            gain=self.wall_value.final(self.grid,obs,events,now,record.task.target)
            reason=None
            if inventory<=0 or hard_remaining<32 or self.resource_critical:reason='resource_settlement'
            elif self.wall_value.disproved(gain) or gain['remaining']<.55*threshold:reason='target_value_changed'
            elif distance>20 and ray_status(obs,angles,record.task.target)=='blocked':reason='fresh_radar_blocked'
            if self.missions.active is not record:
                self.approach_progress=None
            else:
                if self.approach_progress is None:self.approach_progress=(now,distance)
                stamp,old=self.approach_progress
                if distance<old-8:self.approach_progress=(now,distance)
                elif distance>18 and now-stamp>=36:reason='measured_approach_no_progress'
            if reason:
                self._close_local(now,reason);self.intents.finish('cancelled',now)
                self.portfolio_events.append(dict(step=now,event='cancel',reason=reason,target=record.task.target,distance=distance))
                self.portfolio_counts[reason]+=1;record=None
        active=self.missions.active
        approaching=record is not None and active is record
        self.motion.p=self.approach_motion_parameters if approaching else self.p
        parameters=self.approach_planner_parameters if approaching else self.PLANNER_PARAMETERS
        if self.router.navigator.p!=parameters:
            self.router.navigator.p=parameters;self.router.navigator.snapshot=None
        if (inventory<=0 or obs.position is None or obs.lidar is None or self.planner.goal is None
                or self.planner.snapshot is None or now-self.last_portfolio<24):return ()
        self.last_portfolio=now
        goal=self.planner.snapshot.world(self.planner.goal)
        start=time.perf_counter()
        plan=local_portfolio(self.grid,obs,angles,self.wall_value,events,now,
            self.approach_planner_parameters,goal,inventory)
        self._record_time('two_bomb_search',start)
        self.opportunity.plan=plan;self.portfolio_counts['searches']+=1
        if plan is None:return ()
        self.portfolio_events.append(dict(step=now,event='plan',**{k:v for k,v in plan.items() if k!='created'}))
        if (record is not None or active is not None and active.task.kind=='handoff'
                or hard_remaining<80 or self.resource_critical or now<self.local_next
                or self.local_attempts>=3*max(1,self.opportunity.initial_inventory)
                or self.local_spent>=120*max(1,self.opportunity.initial_inventory)):return ()
        best=plan['first']
        if reserve or best['family']=='current':
            options=[q for q in plan['alternatives'] if q['cost']>=16
                and (not reserve or q['cost']<=64 and q['detour']<=24)]
            if not options:return ()
            best=max(options,key=lambda q:q['value']-1.5*q['cost']-3*q['detour'])
        if (best['value']<threshold or best['value']<current+.12*self.wall_value.scale
                or best['value']<1.12*current or best['cost']<16
                or any(now-t<240 and math.dist(best['target'],p)<40 for t,p in self.blocked_sites)):return ()
        self.local_sequence+=1;self.local_attempts+=1
        self.local_key=f'opportunity-v11:{self.identifier}:{self.local_sequence}'
        self.last_task_value=best['value'];self.approach_progress=None
        self.portfolio_counts['offered_'+best['family']]+=1
        self.placement_trace.append(dict(step=now,event='local_offer',key=self.local_key,current=current,**best))
        self.portfolio_events.append(dict(step=now,event='offer',key=self.local_key,**best))
        return (NavigationTask(self.local_key,'two-bomb-portfolio','placement',best['target'],
            min(300.,best['value']/8),best['cost'],now,now+(80 if reserve else 120),now+(80 if reserve else 120),max_active=48 if reserve else 96,
            min_hold=8,radius=14.,speed_limit=1.8,success_event='placement-confirmed'),)

    def _motion_command(self,obs,now,angles,sites):
        self.portfolio_angles=angles
        return super()._motion_command(obs,now,angles,sites)

    def _choose_bomb_site(self,obs,now):
        active=self.missions.active
        self.opportunity.settle_at_target=bool(active is not None and active.task.key==self.local_key
            and obs.position is not None and math.dist(obs.position,active.task.target)<=active.task.radius)
        accepted=super()._choose_bomb_site(obs,now)
        if accepted:
            plan=self.opportunity.plan
            record=self.missions.records.get(self.local_key)
            target=None if record is None else record.task.target
            self.placement_trace[-1].update(portfolio_union=None if plan is None else plan['union'],
                target=target,candidate_family=None if plan is None else plan['first']['family'])
        return accepted

    def diagnostics(self):
        result=super().diagnostics()
        result['fusion_v11']=dict(counts=dict(self.portfolio_counts),events=list(self.portfolio_events),
            blocked_sites=list(self.blocked_sites),last_plan=self.opportunity.plan)
        return result
