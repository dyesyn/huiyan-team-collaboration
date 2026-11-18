"""Opt-in v11: bounded two-bomb opportunities over the unchanged v10 stack."""
from collections import Counter,deque
import math
import time
import numpy as np
from swarm_rescue.solutions.fused_v10_place_drone import FusedV10PlaceDrone
from swarm_rescue.solutions.components.opportunity_portfolio import PixelWallValue,PortfolioTiming,local_portfolio,ray_status
from swarm_rescue.solutions.components.mission_manager import NavigationTask,TERMINAL
from swarm_rescue.solutions.components.placement_intents import ACTIVE


class FusedV11PlaceDrone(FusedV10PlaceDrone):
    #: How long the hull stops translating once a release is accepted.
    #: ``PlacementIntents.ready`` needs a declared position, eight steps and two
    #: broadcasts before the pulse may go out, and it cancels as soon as the
    #: drone is 32 px from what it advertised. A cruising hull covers 20 px in
    #: eight steps and 32 px in thirteen, so "release while exploring" almost
    #: never completes: on Map06 the gate accepted ~1080 steps and exactly one
    #: bomb left the hull. Holding still for the handshake costs fourteen steps
    #: and is what the protocol was written for.
    SETTLE_STEPS = 14
    #: Upper bound on one settle window, so a stuck handshake cannot park the
    #: drone for the rest of the round.
    SETTLE_CAP = 26
    #: Below this speed the hull is already stopped; keep normal control.
    SETTLE_SPEED = .35
    #: Fraction of the *remaining budget* that must elapse before a first bomb
    #: may leave the hull. The field is relative to each drone's own map, so in
    #: the first ~300 steps the best site it knows is worth a third of what the
    #: same map offers later. Raising this to .30 did exactly that -- per-bomb
    #: footprint 2895 -> 9786 -- but cost 2 of 10 bombs (see the doc, 11.5):
    #: with a two-bomb stock and a 96-step de-duplication cooldown there is no
    #: room to both wait and finish. Disabled at 0 until the stock or the
    #: submission coupling changes.
    EARLY_FRACTION = .0
    #: ...but never later than this fraction of the timestep limit.
    EARLY_CAP = .35
    #: A local alternative is walked to when it is worth this much more than the
    #: footprint under the hull and is close enough to reach on a straight line.
    #: The portfolio already ranks these on reachable cells and rejects blocked
    #: bearings, so no route search is needed -- only the willingness to spend
    #: ~20 steps moving 24-72 px.
    #: Kept off: measured on Map06/Map09 the nudge walked to the site it was
    #: offered (9 of 10 arrivals) for 83-456 steps per drone, and the wall term
    #: did not move (34.2 vs 33.9 on Map06, 39.8 vs 39.9 on Map09) because the
    #: portfolio's 1.25x "better" neighbour was mostly footprint noise. Costs
    #: exploration steps, so it stays available but disabled.
    NUDGE_ENABLED = False
    NUDGE_GAIN = 1.25
    NUDGE_MIN_COST = 12.
    NUDGE_REACH = 80.
    NUDGE_ARRIVE = 9.
    NUDGE_CLEARANCE = 26.
    NUDGE_SPEED = 1.6
    NUDGE_STEPS = 42
    NUDGE_PLAN_TTL = 30
    #: When the deadline path fires, the rotating slot decides who submits, not
    #: what anyone knows: on Map06 the drone whose turn came up held 13.8k known
    #: cells while two peers were broadcasting 18.0k, and the round scored 53.4
    #: where 65.6 was already in hand -- 12.2 map points, 6.1 of the 80-point
    #: subtotal, decided by a clock. ``known_count`` already rides in every packet
    #: (``states`` element 4), so the election needs no new traffic.
    ELECTION_MARGIN = .98
    #: Past this fraction of the step limit, any submitter beats a better one.
    ELECTION_LAST_RESORT = .985
    #: A deferral only has to survive until the slot rotates onto a better
    #: informed drone (two steps per team member). Six deferrals bound the whole
    #: wait at ~60 steps (0.16 of the subtotal) even if the staged handover
    #: never finds a winner -- cheap insurance against the 6-17 points a wrong
    #: submitter costs, and LAST_RESORT / the wall-clock room guard still
    #: guarantee that somebody actually submits.
    ELECTION_MAX_DEFERRALS = 6
    #: Wall-clock seconds that must remain before a deferral is allowed at all.
    ELECTION_MIN_ROOM = 3.
    #: How stale a peer's broadcast map count may be and still count as a rival.
    #: The radio prunes peers after ``candidate_ttl`` (120) steps, which is the
    #: same window used for bomb sites -- but the drone that ends up holding the
    #: best map is often the one that wandered into a no-communication pocket and
    #: went quiet, so its last advertisement is exactly the one the election
    #: needs. A wider window keeps that rival visible; the deferral cap bounds
    #: the cost of waiting for a drone that never speaks again.
    ELECTION_TTL = 360.
    #: Steps without a single fresh peer packet before a drone is treated as
    #: isolated. An isolated drone's map is what it saw alone: it cannot see who
    #: is ahead and nobody can see it. Measured on Map06, seed 1, every round
    #: whose submitter had heard almost nothing scored badly -- 41 received
    #: packets gave 58.9 map points, 696 gave 68.7, 395 gave 75.6 -- because
    #: the isolated drone is exactly the one whose own map looks complete to it.
    ELECTION_ISOLATION = 240
    #: Base number of turns a disqualified drone hands over. The actual budget
    #: grows with the coverage deficit (see ELECTION_COVERAGE_STEP) so that,
    #: when the *whole* team is dark, the least informed drone cannot win simply
    #: because its slot comes round first. Measured on a slow Map06 round that
    #: ended at 2014 steps: all five drones were below 0.60, each deferred once,
    #: and d2 (37.8%) exhausted its single handover at step 2014 while d4
    #: (54.3%) was still waiting for its next slot -- 59.6 map points where
    #: 76.8 were available on the same map at 2408 steps.
    ELECTION_HANDOVER_DEFERRALS = 1
    #: One extra handover per this much missing coverage. Every drone divides
    #: by the same cell count, so coverage is comparable without any contact.
    ELECTION_COVERAGE_STEP = .05
    #: Ceiling on staged handovers and on the whole exchange. Six deferrals is
    #: ~60 steps (0.16 of the subtotal); LAST_RESORT and the wall-clock room
    #: guard still guarantee somebody submits.
    ELECTION_MAX_HANDOVERS = 6
    #: An isolated drone only steps aside if its own coverage is still short of
    #: this fraction of the map. Coverage is an absolute quantity (every drone
    #: divides by the same cell count), so it survives the loss of contact that
    #: makes the peer comparison useless: on Map06 at the deadline the round that
    #: scored 75.6 came from a drone at 63.5% coverage, the ones that scored 58.9
    #: and 65.8 from drones at 53% and 49%. Map08 added the other end: 57.5%
    #: still lost 7.2 points to a peer at 65.0%.
    ELECTION_ISOLATION_COVERAGE = .60
    #: Coverage below which a drone is disqualified regardless of what it can
    #: hear. The isolated rule cannot catch this case: on Map08 two drones got
    #: stuck at 14.6% coverage but stayed in contact *with each other*, so each
    #: saw the other as the team's best map and neither had any reason to step
    #: aside. The submitter scored 43.7 where 61.5 was available.
    ELECTION_MIN_COVERAGE = .30

    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.wall_value=PixelWallValue(self.intents,self.verification)
        self.planner.field=self.wall_value
        self.opportunity=PortfolioTiming()
        self.opportunity.field=self.wall_value
        self.portfolio_events=deque(maxlen=180)
        self.portfolio_counts=Counter()
        self.last_portfolio=-10000
        self.approach_progress=None
        self.blocked_sites=deque(maxlen=12)
        self.settle_until=0
        self.settle_deadline=0
        self.early_gate=None
        self.nudge=None
        self.nudge_next=0
        self.election_deferrals=0
        self.handover_deferrals=0
        self.submit_defer_until=0
        self.election_last=None

    def _placement_task_impl(self,obs,now):
        inventory=self.carried_bombs_count()
        if self.opportunity.initial_inventory is None:self.opportunity.initial_inventory=inventory
        self.opportunity.limit=self._misc_data.max_timestep_limit
        if getattr(self,'early_gate',None) is None and self.remaining_budget<math.inf:
            gate=now+getattr(self,'EARLY_FRACTION',0.)*self.remaining_budget
            limit=self._misc_data.max_timestep_limit
            cap=getattr(self,'EARLY_CAP',None)
            self.early_gate=gate if limit is None or cap is None else min(gate,cap*limit)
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
                elif distance>18 and now-stamp>=36 and now>=getattr(self,'settle_until',0):reason='measured_approach_no_progress'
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
        if (not self.opportunity.release_open(now,self.remaining_budget)
                or best['value']<threshold or best['value']<current+.12*self.wall_value.scale
                or best['value']<1.12*current or best['cost']<16
                or any(now-t<360 and math.dist(best['target'],p)<90 for t,p in self.blocked_sites)):return ()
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
        command=super()._motion_command(obs,now,angles,sites)
        if self._settling(obs,now):
            self.portfolio_counts['settle_steps']+=1
            self._brake(obs,command)
        elif getattr(self,'nudge',None) is not None and now<self.nudge['until'] and obs.heading is not None:
            self._nudge_steer(obs,angles,command)
        return command

    def _nudge_steer(self,obs,angles,command):
        """Servo straight at the nearby site, on measured clearance only.

        The portfolio's local alternatives sit 24-72 px away and are worth 1.5-3x
        the current footprint, but the mission/navigation path cancels them
        ("measured_approach_no_progress") before the drone arrives. A short
        line-of-sight nudge needs no route: same feedback law as Motion, gated by
        the same clearance test, abandoned the moment the corridor closes.
        """
        target=self.nudge['target']
        delta=np.asarray(target,dtype=float)-obs.position
        distance=float(np.linalg.norm(delta))
        if distance<=self.NUDGE_ARRIVE:
            return
        angle=math.atan2(delta[1],delta[0])
        clear=self.motion.clearance(obs.lidar,angles,
            (angle-obs.heading+math.pi)%(2*math.pi)-math.pi) or 0.
        if clear<self.NUDGE_CLEARANCE:
            self.portfolio_counts['nudge_blocked']+=1
            self.nudge=None
            return
        speed=min(self.NUDGE_SPEED,max(.5,distance/12.))
        self.portfolio_counts['nudge_steps']+=1
        command.update(self.motion._feedback(obs,angle,speed))

    def _nudge_target(self,obs,now):
        """Best local alternative worth walking to, from the last portfolio plan."""
        plan=self.opportunity.plan
        if plan is None or self.carried_bombs_count()<=0 or obs.position is None:
            return None
        if now-plan.get('created',-10000)>self.NUDGE_PLAN_TTL:
            return None
        alternatives=plan.get('alternatives') or ()
        if not alternatives:
            return None
        current=max(1.,float(plan.get('current',0.)))
        reachable=[q for q in alternatives
                   if self.NUDGE_MIN_COST<=float(q.get('cost',0.))<=self.NUDGE_REACH]
        if not reachable:
            return None
        best=max(reachable,key=lambda q:float(q['value']))
        if float(best['value'])<self.NUDGE_GAIN*current:
            return None
        if any(now-stamp<240 and math.dist(best['target'],site)<40
               for stamp,site in self.blocked_sites):
            return None
        return best

    def _settling(self,obs,now):
        return (now<getattr(self,'settle_until',0) and obs.heading is not None and obs.velocity is not None
                and self.carried_bombs_count()>0
                and float(np.linalg.norm(obs.velocity))>self.SETTLE_SPEED)

    def _brake(self,obs,command):
        """Counter-thrust with Motion's own braking law, in the hull frame."""
        c,s=math.cos(obs.heading),math.sin(obs.heading)
        fx,fy=-.85*float(obs.velocity[0]),-.85*float(obs.velocity[1])
        command['forward']=float(np.clip(c*fx+s*fy,-1,1))
        command['lateral']=float(np.clip(-s*fx+c*fy,-1,1))
        command['rotation']=0.

    def _settle(self,now):
        if self.settle_deadline<now:self.settle_deadline=now+self.SETTLE_CAP
        self.settle_until=min(self.settle_deadline,now+self.SETTLE_STEPS)

    def _close_local(self,now,reason):
        super()._close_local(now,reason)
        self.settle_until=0
        self.settle_deadline=0

    def _election_view(self,now):
        """Who does this drone believe holds the most complete map?

        ``known_count`` is already advertised by every packet, so this reads the
        peer table the radio maintains for bomb sites and candidate positions.
        A wider TTL than the radio's own keeps a quiet leader in view: the drone
        that ends up holding the best map is often the one that walked into a
        no-communication pocket, and it is precisely its last advertisement that
        the election needs.
        """
        own=int(self.grid.known_count)
        best=own
        ttl=getattr(self,'ELECTION_TTL',360.)
        heard=-1
        for record in getattr(self.radio,'peers',{}).values():
            sid,stamp,_,_,known,active=record
            heard=max(heard,int(stamp))
            if int(sid)==self.identifier or not active or not 0<=now-int(stamp)<=ttl:
                continue
            best=max(best,int(known))
        total=getattr(getattr(self,'qualified_submission',None),'total',0) or 0
        return dict(step=int(now),own=own,best=int(best),ratio=own/max(1,best),
                    coverage=own/max(1,total),age=None if heard<0 else int(now-heard))

    def _elect(self,now,deferrable,view=None):
        """Should this drone be the one that submits?

        Only the deadline path is contested. The coverage/saturation path is the
        team's decision that exploration is finished, and the slot rotation is a
        fair way to pick a submitter there because every drone then holds a
        comparable map. The deadline path is the opposite: it fires at a fixed
        step no matter how much of the map each drone is still missing, so the
        slot picks a drone at random with respect to information. Measured on
        Map06, seed 1: the same policy and the same round scored 59.5 in the map
        term when the slot landed on the thinnest map and 75.6 when it landed on
        the fullest -- 16 map points, 8 of the 80-point subtotal.

        Returning False costs nothing but the wait: a deferred drone leaves the
        turn to the next slot cycle, and a peer that is genuinely ahead picks the
        submission up. The deferral cap bounds the cost if nobody does.
        """
        if not deferrable:
            return True
        if self.election_deferrals>=getattr(self,'ELECTION_MAX_DEFERRALS',2):
            return True
        limit=self._misc_data.max_timestep_limit
        if limit is not None and now>=getattr(self,'ELECTION_LAST_RESORT',.985)*limit:
            return True
        view=self._election_view(now) if view is None else view
        # An isolated drone is the worst possible submitter even when its own
        # map looks best, because "best" is measured against peers it cannot
        # hear. Hand the turn over once; if the whole team is dark the next
        # drone has the same rule and the deferral caps end the exchange.
        age=view.get('age')
        coverage=view.get('coverage',1.)
        thin=coverage<getattr(self,'ELECTION_MIN_COVERAGE',.30)
        dark=((age is None or age>getattr(self,'ELECTION_ISOLATION',240))
              and coverage<getattr(self,'ELECTION_ISOLATION_COVERAGE',.60))
        if thin or dark:
            # Stagger the handover by *absolute* coverage. A single shared
            # deferral turns the deadline into a race: every dark drone steps
            # aside once, then the first slot that comes round again wins --
            # on the slow Map06 round that was the 37.8% drone, not the 54.3%
            # one. Worse maps must wait proportionally longer so the best map
            # still in the building takes the round.
            deficit=max(0.,getattr(self,'ELECTION_ISOLATION_COVERAGE',.60)-coverage)
            step=max(1e-6,getattr(self,'ELECTION_COVERAGE_STEP',.05))
            budget=min(getattr(self,'ELECTION_MAX_HANDOVERS',6),
                getattr(self,'ELECTION_HANDOVER_DEFERRALS',1)+int(math.ceil(deficit/step)))
            if self.handover_deferrals<budget:
                self.handover_deferrals+=1
                self.election_deferrals+=1
                self.election_last=dict(view,defer=True,
                    why='thin' if thin else 'isolated')
                return False
        defer=view['own']<getattr(self,'ELECTION_MARGIN',.98)*view['best']
        self.election_last=dict(view,defer=defer)
        if not defer:
            return True
        self.election_deferrals+=1
        return False

    def _maybe_submit(self,now):
        """v8's finish decision, with the deadline submitter elected."""
        if self.removed or self._exploration_map_submission is not None:
            return
        if now<self.submit_defer_until:
            # The slot lasts two steps; without this the drone that just stepped
            # aside asks again on the very next tick and the deferral does
            # nothing but delay the round by one step.
            return
        policy=self.qualified_submission
        self.finish_novelty.update(self.grid,now,
            force=policy.eligible(self.grid.known_count) and policy.eligible_since is None)
        misc=self._misc_data
        reserve=max(self.p.walltime_reserve,self.p.walltime_reserve_fraction*(misc.max_walltime_limit or 0))
        walltime_hard=bool(misc.max_walltime_limit is not None
            and self.elapsed_walltime>=misc.max_walltime_limit-reserve)
        hard=bool(misc.max_timestep_limit is not None
            and now>=self.p.emergency_step_fraction*misc.max_timestep_limit or walltime_hard)
        active=self.missions.active
        busy=(self.pending_pulse is not None or active is not None and active.status=='active'
              and active.task.kind in ('placement','handoff'))
        reason=policy.decide(now,self.grid.known_count,hard=hard,own_inventory=self.carried_bombs_count(),
            team_empty=all(i in self.radio.zero_inventory for i in range(self._team_size)),task_busy=busy,
            wall_patches=self.finish_novelty.wall,correction_patches=self.finish_novelty.corrections,
            remote_new=self.grid.remote_new)
        state=policy.last
        decision=(state['eligible'],state['decision'],state['quiet'],state['hard'])
        # A wall-clock deadline is every bit as arbitrary as a step deadline --
        # on a slow machine it is the only one that ever fires -- so it only
        # rules out a deferral when there is no time left to hand over.
        room=math.inf if misc.max_walltime_limit is None else misc.max_walltime_limit-self.elapsed_walltime
        view=self._election_view(now)
        defer=bool(reason) and not self._elect(now,hard and room>getattr(self,'ELECTION_MIN_ROOM',3.),view)
        if now%50==0 or reason or decision!=self.last_submission_decision:
            self.submission_trace.append(dict(**state,reason=reason,deferred=defer,
                election=dict(view,deferrals=int(self.election_deferrals))))
        self.last_submission_decision=decision
        if defer:
            # ``decide`` marks itself attempted before returning the reason, and
            # an attempted policy never speaks again. Hand the turn back so the
            # next slot cycle can still elect the peer that is actually ahead.
            policy.attempted=False
            self.submit_defer_until=now+2
            self.portfolio_counts['submit_deferred']+=1
            return
        if reason:
            self.end_reason=reason
            self.submit_exploration_map(self._build_submission_grid())

    def _choose_bomb_site(self,obs,now):
        active=self.missions.active
        # Subclasses (BaselineV2) swap the field object after this constructor,
        # so the timing gate must read the live one, not the one bound at init.
        self.opportunity.field=self.wall_value
        held=self.carried_bombs_count()
        early=getattr(self,'early_gate',None)
        if (early is not None and now<early
                and (self.opportunity.initial_inventory or 0)>0
                and held>=(self.opportunity.initial_inventory or 0)):
            self.portfolio_counts['early_hold']+=1
            return False
        if getattr(self,'nudge',None) is not None:
            arrived=(obs.position is not None
                     and math.dist(obs.position,self.nudge['target'])<=self.NUDGE_ARRIVE)
            if not arrived and now<self.nudge['until']:
                return False
            if arrived:
                self.portfolio_counts['nudge_arrived']+=1
            else:
                # Walking to it failed. Remember the site so the same offer is
                # not retried for the next 240 steps and fall through to the
                # ordinary release gate.
                self.portfolio_counts['nudge_timeout']+=1
                self.blocked_sites.append((now,self.nudge['target']))
            self.nudge=None
        elif getattr(self,'NUDGE_ENABLED',False) and now>=getattr(self,'nudge_next',0):
            alternative=self._nudge_target(obs,now)
            if alternative is not None:
                self.nudge=dict(target=tuple(map(float,alternative['target'])),
                                until=now+self.NUDGE_STEPS)
                self.nudge_next=self.nudge['until']+20
                self.portfolio_counts['nudge_starts']+=1
                self.placement_trace.append(dict(step=now,event='nudge',
                    value=float(alternative['value']),cost=float(alternative.get('cost',0.)),
                    current=None,target=list(self.nudge['target'])))
                return False
        self.opportunity.settle_at_target=bool(active is not None and active.task.key==self.local_key
            and obs.position is not None and math.dist(obs.position,active.task.target)<=active.task.radius)
        accepted=super()._choose_bomb_site(obs,now)
        own=self.intents.own
        pending=own is not None and own[6]==ACTIVE
        if not accepted and self.opportunity.last.get('accepted'):
            # ``decide`` said yes but no bomb left the rack. The value gate and
            # the release handshake are separate, and the handshake is where the
            # late rounds lose their bombs; record which stage declined.
            critical=bool(self.resource_critical)
            self.portfolio_counts['await_handshake']+=1
            self.handshake=dict(step=int(now),state=None if own is None else str(own[6]),
                age=None if own is None else int(now-own[2]),
                dist=None if own is None or obs.position is None else round(float(math.dist(obs.position,own[4])),1),
                broadcasts=int(self.intents.broadcasts),critical=critical,
                ready=bool(own is not None and own[6]==ACTIVE and now<own[3]
                    and now-own[2]>=(4 if critical else 8) and self.intents.broadcasts>=2))
        if accepted or pending:
            self._settle(now)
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
            blocked_sites=list(self.blocked_sites),last_plan=self.opportunity.plan,
            # The release window is a *when* decision, so it is invisible in a
            # plan dump: surface the gate itself and its two inputs.
            window={k:self.opportunity.last.get(k) for k in
                ('window','progress','knowledge','threshold','ceiling')},
            release=dict(self.opportunity.counts),
            handshake=getattr(self,'handshake',None),
            intents=dict(self.intents.counts),
            election=dict(deferrals=int(self.election_deferrals),
                handover_deferrals=int(self.handover_deferrals),last=self.election_last))
        result['fusion_v11']['counts'].update(
            {k:v for k,v in self.opportunity.counts.items() if k.startswith('window_')})
        return result
