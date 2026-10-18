"""Opt-in unified missions; old entry points and all wire messages stay intact."""
import math
import time

import numpy as np

from swarm_rescue.solutions.planned_place_drone import PlannedPlaceDrone
from swarm_rescue.solutions.components.mission_manager import MissionManager, NavigationTask, TERMINAL
from swarm_rescue.solutions.components.mission_handoff import MeteredTeamRadio, InformationTasks
from swarm_rescue.solutions.components.mission_navigation import (
    MissionTeamBehavior, FrontierTaskSource, MissionWaypointRouter,
)


class MissionPlaceDrone(PlannedPlaceDrone):
    """Producers offer NavigationTask; only Mission Manager selects navigation.

    External success events are semantic: arrival does not confirm bomb use.
    The actual placement executor and inventory confirmation remain unchanged.
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        identifier=int(self.identifier)
        self.missions=MissionManager()
        self.information=InformationTasks(identifier)
        self.frontiers=FrontierTaskSource(self.planner)
        self.router=MissionWaypointRouter(identifier,self.PLANNER_PARAMETERS)
        self.team=MissionTeamBehavior(identifier,self.p)
        self.radio=MeteredTeamRadio(identifier,self.grid,self.p,self.evidence,self._team_size)
        self.previous_mission=None
        self.task_providers=[]
        self.peer_goals={}
        self.planner.preference=self._direction_preference

    def offer_navigation(self, task):
        """Independent modules provide task data, never forces or Motion state."""
        if not isinstance(task,NavigationTask):
            raise TypeError('expected NavigationTask')
        return self.missions.offer(task,int(self.elapsed_timestep))

    def cancel_navigation(self, key, reason='producer_cancelled'):
        self.missions.cancel(key,int(self.elapsed_timestep),reason)

    def navigation_event(self, key, event):
        record=self.missions.records.get(key)
        if record is not None and record.task.success_event==event:
            self.missions.finish(key,int(self.elapsed_timestep),'succeeded',event)

    def receive_goal_claim(self, peer, target, stamp, valid_until):
        """Adapter for a future *received* claim; current TeamRadio sends none.

        Caller must preserve original clock/source. No cross-agent object access.
        """
        now=int(self.elapsed_timestep)
        point=np.asarray(target,dtype=float)
        if (not isinstance(peer,int) or not 0<=peer<self._team_size or peer==int(self.identifier)
                or not 0<=stamp<=now<valid_until<=stamp+120
                or point.shape!=(2,) or not np.isfinite(point).all()):
            raise ValueError('invalid received goal claim')
        old=self.peer_goals.get(peer)
        if old is None or stamp>old[1]:
            self.peer_goals[peer]=(tuple(map(float,point)),stamp,valid_until)

    def _direction_preference(self, position, target, heading):
        now=int(self.elapsed_timestep)
        penalty=any(peer<int(self.identifier) and now<claim[2]
                    and math.dist(target,claim[0])<64 for peer,claim in self.peer_goals.items())
        original=type(self).DIRECTION_PREFERENCE
        score=0. if original is None else float(original(position,target,heading))
        return max(-1.,min(1.,score-.8*penalty))

    def _motion_command(self, obs, now, angles, sites):
        mark=time.perf_counter()
        self.information.account(self.radio,now,self.previous_mission,obs.position)
        self.information.observe(self.missions,self.radio,obs,now)
        self.team.observe(obs,self.grid,self.radio,now,angles)
        for provider in tuple(self.task_providers):
            # Optional local adapters run after legal sensing/receive/map update.
            for task in provider(self,obs,now) or ():
                self.offer_navigation(task)
        self._record_time('mission_accounting',mark)
        heading=self.motion.travel_angle
        if heading is None:
            heading=2*math.pi*int(self.identifier)/self._team_size
        mark=time.perf_counter()
        self.frontiers.update(self.missions,self.grid,obs,now,self.radio.positions(now),heading)
        self._record_time('frontier_proposal',mark)
        mark=time.perf_counter()
        self.information.propose(self.missions,self.planner,self.grid,obs,self.radio,now,self.p)
        self._record_time('handoff_proposal',mark)
        mark=time.perf_counter()
        task=self.missions.tick(now)
        self._record_time('mission_selection',mark)
        hold=False
        if task is not None and obs.position is not None:
            arrived=np.linalg.norm(obs.position-task.target)<=task.radius
            if task.kind=='handoff':
                self.information.start(task,now,obs.position)
                attempt=self.information.attempts.get(task.key)
                hold=arrived or attempt is not None and attempt['mode']=='natural'
            elif arrived and task.success_event=='arrived':
                self.missions.finish(task.key,now,'succeeded','arrived')
                hold=True
            elif arrived:
                hold=True  # bounded wait for semantic producer confirmation
        mark=time.perf_counter()
        waypoint,remaining=self.router.command(task,self.frontiers,obs,self.grid,self.radio,now,heading,hold)
        self._record_time('route_execution',mark)
        mark=time.perf_counter()
        ordinary,self.ordinary_mode=self.path_motion.command(self.motion,obs,self.grid,
                            self.radio.positions(now),now,angles,sites,waypoint)
        self._record_time('motion_feedback',mark)
        self.team.tracking=task is not None
        self.team.allow_spread=not hold and (task is None or task.kind=='frontier')
        active_planner=self.planner if task is None or task.kind=='frontier' else self.router.navigator
        self.team.planning_grid=active_planner.snapshot
        self.team.walkable=active_planner.walkable
        mark=time.perf_counter()
        command=self.team.command(obs,self.grid,self.radio,self.motion,now,angles,sites,ordinary,self.ordinary_mode)
        self._record_time('team_arbitration',mark)
        if task is not None:
            safety=self.ordinary_mode in ('emergency','escape','sensor_missing')
            self.missions.progress(task.key,now,remaining,safety)
            if safety:
                active_planner.suspend(now)
            if (not hold and not safety and self.router.no_waypoint_since is not None
                    and now-self.router.no_waypoint_since>=36 and 'unreachable' in task.failure_conditions):
                attempt=self.information.attempts.get(task.key)
                valuable=attempt is not None and attempt['new_cells']>=32
                self.missions.finish(task.key,now,'succeeded' if valuable else 'failed',
                                      'valuable_new_cells' if valuable else 'unreachable')
            if task.kind=='handoff' and self.ordinary_mode=='cruise':
                self.team.mode='rendezvous'
        self.previous_mission=None if task is None else task.key
        return command

    def diagnostics(self):
        data=super().diagnostics()
        data['missions']=self.missions.diagnostics()
        data['information_tasks']=self.information.diagnostics()
        data['route_planner']=self.router.navigator.diagnostics()
        return data
