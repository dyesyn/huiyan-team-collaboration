"""Point-evidence stopping and one joint-planned, continuous execution chain.

Only mapping, native source-preserving map radio and the existing wall-value /
bomb producer are inherited. Legacy motion, team arbitration, information
movement, finish policies and task arbiters never execute in this class.
"""
from collections import deque
from dataclasses import replace
from types import SimpleNamespace
import math
import time
import numpy as np

from swarm_rescue.solutions.baseline_v3 import BaselineV3Drone
from swarm_rescue.solutions.contact_budget_adaptation import with_contact_budget_adaptation
from swarm_rescue.solutions.contact_budget_drone import ContactBudgetDrone
from swarm_rescue.solutions.components.continuous_tracking import TrackingPoseFilter,ContinuousExecutor
from swarm_rescue.solutions.components.trajectory_cloud import TrajectoryCloud,HoleAnalyzer
from swarm_rescue.solutions.components.swarm_planning import CandidatePlanner
from swarm_rescue.solutions.components.swarm_protocol import SwarmProtocol,SwarmWire
from swarm_rescue.solutions.components.mission_manager import MissionManager,TERMINAL
from swarm_rescue.solutions.experiment_motion import read_measurements


class SwarmTrajectoryDrone(with_contact_budget_adaptation(BaselineV3Drone)):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.grid.pose_filter=TrackingPoseFilter()
        self.motion=ContinuousExecutor(int(self.identifier),self._team_size,self.p)
        self.team=SimpleNamespace(mode='joint-swarm',wall=None)
        self.path_motion=None;self.return_flow=None;self.source_coord=None
        self.missions=MissionManager();self.task_providers=[]
        self.cloud=TrajectoryCloud(int(self.identifier));self.holes=HoleAnalyzer(self.cloud.p)
        self.swarm_planner=CandidatePlanner(self);self.swarm=SwarmProtocol(self)
        self.radio=SwarmWire(self.radio,self.swarm)
        self.candidates=[];self.candidate_stamp=-999;self.last_candidate=-999
        self.frozen=False;self.freeze_step=None;self.map_snapshot=None;self.cutoff_events=[]
        self.last_selected=None;self.control_trace=[];self.control_times=[];self.illegal=0
        self.last_measurements=None;self.last_state=None;self.contact_history=deque(maxlen=12)
        self.hard_since=None
        self._pose_previous_command=None;self.ordinary_mode='hold'

    def _placement_task_impl(self,obs,now):
        # Reuse the unchanged producer without S1's retired return-flow veto.
        return ContactBudgetDrone._placement_task_impl(self,obs,now)

    def _contact_observe(self,obs,now):
        """Original eight-step physical stopping predicate, no control output."""
        record=self.direct_record()
        if record is None or obs.position is None or obs.velocity is None:return
        info=self.direct_targets[record.task.key]
        if info.get('started') is None:info.update(started=now,start_health=float(self.drone_health))
        distance=math.dist(obs.position,record.task.target)
        self.contact_history.append((now,obs.position.copy(),distance,float(np.linalg.norm(obs.velocity))))
        history=[s for s in self.contact_history if s[0]>=now-8]
        stopped=(len(history)>=9 and now-history[0][0]>=8
            and np.linalg.norm(obs.position-history[0][1])<2 and np.mean([s[3] for s in history])<.6)
        if info.get('contact_step') is None and distance<=32 and stopped:
            info.update(contact_step=now,contact_position=obs.position.copy(),contact_distance=distance)
            self.direct_counts['measured_contact_stops']+=1
            self.direct_events.append(dict(step=now,event='measured_contact_stop',key=record.task.key,
                position=obs.position.copy(),distance=distance,lidar_min=float(np.nanmin(obs.lidar))))

    def _mapping_and_placement_inputs(self,obs,now,angles):
        # Preserve the host's four-state inverse model and wall-value algorithm.
        self.portfolio_angles=angles
        self.grid.pose_filter.velocity_measurement=obs.velocity
        self.grid.advance_command_pose(now,obs.position,obs.heading,self._pose_previous_command,obs.lidar)
        if self.frozen:
            # Incoming native facts were merged before this call. Keep the
            # local source immutable during confirmation, including semantics.
            return
        if not self.frozen and now%self.p.mapping_period==0:
            self._update_mapping(obs,now);self.evidence.record(now)
        self.grid.nonwall.update(obs.position,obs.heading,obs.semantic,now)
        self.wall_review.observe(obs,angles,now)
        self.intents.advance(now)
        self.remaining_budget=self._budget(now)
        self.resource_critical=self.drone_health<=self.CRITICAL_HEALTH
        record=self.missions.records.get(self.local_key)
        targets=[] if obs.position is None else [obs.position]
        if record is not None and record.status not in TERMINAL:targets.append(record.task.target)
        self.verification.observe(obs,angles,targets,now,self.wall_value.covered)
        self.wall_value.refresh(self.grid,obs,tuple(self.radio.bombs.values()),now)
        if not self.frozen:
            for task in self._placement_task(self,obs,now):self.missions.offer(task,now)
        self.missions.tick(now)
        self._contact_observe(obs,now)

    def _freeze(self,now,reason):
        if self.frozen:return
        self.grid.flush_command_pose(now)
        self.frozen=True;self.freeze_step=now
        self.cutoff_events.append(dict(step=now,event='freeze_local',reason=reason,
            cloud=self.cloud.digest(),points=len(self.cloud.points)))
        core=self.radio.base
        while hasattr(core,'base'):core=core.base
        core._originate(now)
        for key,record in list(self.missions.records.items()):
            if record.status not in TERMINAL:self.missions.cancel(key,now,'point_cloud_submission_prepare')
        self.swarm_planner.invalidate(now,'freeze')

    def _deadline(self,now):
        misc=self._misc_data
        reserve=max(self.p.walltime_reserve,self.p.walltime_reserve_fraction*(misc.max_walltime_limit or 0))
        hard=bool(misc.max_timestep_limit is not None and now>=self.p.emergency_step_fraction*misc.max_timestep_limit
            or misc.max_walltime_limit is not None and self.elapsed_walltime>=misc.max_walltime_limit-reserve)
        expansion_stop=bool(misc.max_timestep_limit is not None and now>=.88*misc.max_timestep_limit
            or misc.max_walltime_limit is not None and self.elapsed_walltime>=misc.max_walltime_limit-reserve-4.)
        return expansion_stop,hard

    def _submit_current(self,now,reason):
        if self._exploration_map_submission is not None:return
        # A single immutable snapshot; no return, rendezvous, UNKNOWN==0 or
        # inventory condition gates this submission path.
        self.map_snapshot=self._build_submission_grid().copy()
        self.end_reason=reason
        self.cutoff_events.append(dict(step=now,event='submit',reason=reason,
            holes=self.holes.last,points=len(self.cloud.points),fusion_ready=self.swarm.fusion_ready(now)))
        self.submit_exploration_map(self.map_snapshot)

    def control(self):
        started=time.perf_counter();now=int(self.elapsed_timestep);self._calls+=1
        if self.removed or self.grid is None:
            # Removed drones receive no live reads. A legal neutral output is
            # still generated by the sole executor when called directly.
            return self.motion.command(np.zeros(5),[],now,'removed',hold=True)
        obs=read_measurements(self);self.last_measurements=obs
        self._confirm_placement(now);self.radio.receive(self.communicator.received_messages,now)
        angles=self.lidar_rays_angles()
        self._mapping_and_placement_inputs(obs,now,angles)
        f=self.grid.pose_filter
        valid=f.x is not None and np.isfinite(f.x[:5]).all() and obs.lidar is not None and np.isfinite(obs.lidar).any()
        state=f.x[:5].copy() if valid else np.zeros(5)
        self.last_state=state.copy()
        self.cloud.observe(state[:2],now) if valid else None
        expansion_stop,hard=self._deadline(now)
        if now-self.holes.last_step>=self.cloud.p.analysis_period or not self.holes.last:
            self.holes.analyze(self.cloud,self.grid,now)
        if int(self.identifier)==0 and self.holes.last.get('complete') and now>96:
            self.swarm.begin_freeze(now)
        if self.swarm.prepare is not None and self.swarm.prepare.get('state')=='preparing':
            self._freeze(now,'spatial_candidate_confirmation')
        elif self.frozen and not expansion_stop:
            self.frozen=False;self.last_candidate=-999
            self.cutoff_events.append(dict(step=now,event='resume_after_counterevidence'))
        if expansion_stop:self._freeze(now,'deadline_stop_expansion')
        movement_obs=replace(obs,position=state[:2].copy(),velocity=state[2:4].copy(),heading=float(state[4]))
        sites=tuple(e[3] for e in self.radio.bombs.values())
        hits=self.motion.live_hits(movement_obs,angles,sites) if valid else np.empty((0,2))
        placement=self.direct_record();placement_task=None if placement is None else placement.task
        if now-self.last_candidate>=12 or not self.candidates:
            self.candidates=self.swarm_planner.candidates(state,now,self.cloud,self.holes.last,hits,
                placement=placement_task,reports=self.swarm.fresh(now)) if valid and not self.frozen else [
                    dict(key='hold',kind='hold',target=state[:2].tolist(),path=[state[:2].tolist()],cost=0.,changed=False,
                         gain_bits='0',feasible=True,prediction=[state[:2].tolist()]*49)]
            self.last_candidate=now;self.candidate_stamp=now
        self.swarm.own(state,self.candidates,now,self.holes.last)
        self.swarm.coordinate(now)
        selected=self.swarm.selected(now) if valid and not self.frozen else None
        path=[];key='await_joint_plan';hold=True;contact=False
        if selected is not None:
            self.swarm_planner.accept(selected,now);path=selected['path'];key=selected['key']
            hold=selected['kind']=='hold';contact=selected['kind']=='placement'
            if contact and placement is not None:
                hold=self.direct_targets[placement.task.key].get('contact_step') is not None
        if self.frozen:path=[state[:2].tolist()];key='submission_freeze'
        peers=[r['position'] for i,r in self.swarm.fresh(now).items() if i!=int(self.identifier)]
        cmd=self.motion.command(state,path,now,key,speed=1.8 if contact else 2.5,
                                hold=hold,contact=contact,hits=hits,peers=peers,
                                links=self.swarm.tree_links(state,now))
        self.ordinary_mode=self.motion.last['mode']
        if self.motion.failure and not hold:
            self.swarm_planner.invalidate(now,self.motion.failure_reason)
            self.swarm.reject_current(now,self.motion.failure_reason);self.last_candidate=-999
        before=np.array([cmd[k] for k in ('forward','lateral','rotation')])
        if not self.frozen:self._try_place_bomb(cmd,obs,now)
        assert np.array_equal(before,np.array([cmd[k] for k in ('forward','lateral','rotation')]))
        self._pose_previous_command=cmd.copy()
        if now%4==0 or now<4:
            self.radio.prepare(now,obs.position,self.carried_bombs_count(),velocity=obs.velocity,
                               wall=None,mode='joint-swarm',force=True)
        if self.frozen and self.swarm.prepare is not None and now%12==0:
            self.holes.analyze(self.cloud,self.grid,now)
            if (int(self.identifier)==0 and self.swarm.prepare.get('state')=='preparing'
                and now-self.freeze_step>=24 and not self.holes.last.get('complete') and not expansion_stop):
                self.swarm.cancel_freeze(now)
        if (int(self.identifier)==self.swarm.submitter(now) and self.frozen
            and self.holes.last.get('complete') and self.swarm.fusion_ready(now)):
            self._submit_current(now,'point-cloud holes cleared and exact frozen sources fused')
        elif hard:
            # Local received-information candidate first; bounded slots retain
            # survivor fallback without pretending the local best is global.
            if self.hard_since is None:self.hard_since=now
            candidate=self.swarm.submitter(now)
            if int(self.identifier)==candidate or (now-self.hard_since>=2*self._team_size
                and (now//2)%self._team_size==int(self.identifier)):
                self._submit_current(now,'point-cloud hard deadline fallback')
        self.control_trace.append(dict(step=now,position=state[:2].tolist(),velocity=state[2:4].tolist(),
            heading=float(state[4]),mode=self.ordinary_mode,target=self.swarm_planner.target,key=key,
            command=cmd.copy(),points=len(self.cloud.points),hypotheses=sum(v['active'] for v in self.cloud.hypotheses.values()),
            largest_hole=self.holes.last.get('largest_area'),frozen=self.frozen,
            plan=None if self.swarm.commit is None else self.swarm.commit['id'],
            reference_kind=None if selected is None else selected['kind'],candidate_stamp=self.candidate_stamp,
            output_serial=self.motion.counts['outputs'],health=self.drone_health))
        self.control_times.append(time.perf_counter()-started)
        self.illegal+=int(any(not math.isfinite(float(v)) or abs(float(v))>1.000001 for v in cmd.values()) or cmd['grasper']!=0)
        self._record_time('control',started);return cmd

    def diagnostics(self):
        return dict(version='swarm-trajectory-v1',executor=self.motion.counts,
            cloud=dict(real=len(self.cloud.points),hypotheses=len(self.cloud.hypotheses),holes=self.holes.last),
            planner=self.swarm_planner.counts,protocol=self.swarm.counts,radio=dict(self.radio.counts),
            cutoff=self.cutoff_events,bombs_confirmed=self.bomb_successes,
            known=self.grid.known_count,control_samples=len(self.control_trace))
