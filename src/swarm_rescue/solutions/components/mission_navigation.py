"""Task adapters around the existing frontier planner and Motion arbitration."""
import numpy as np

from swarm_rescue.solutions.components.frontier_planner import FrontierPlanner, Waypoint
from swarm_rescue.solutions.components.mission_manager import NavigationTask, TERMINAL
from swarm_rescue.solutions.components.path_navigation import PathTeamBehavior


class MissionTeamBehavior(PathTeamBehavior):
    allow_spread = True

    def _rendezvous(self, *args):
        # Contact intentions are now proposals; this legacy rule cannot take
        # navigation ownership behind the manager's back. Other candidates use
        # the unchanged PathTeamBehavior and TeamBehavior classes.
        return None

    def _cooperate(self, *args):
        return super()._cooperate(*args) if self.allow_spread else None


class FrontierTaskSource:
    def __init__(self, planner):
        self.planner=planner
        self.key=None
        self.goal=None
        self.sequence=0
        self.waypoint=None

    def update(self, manager, grid, obs, now, peers, heading):
        active=manager.active
        if active is not None and active.task.kind != 'frontier':
            self.planner.suspend(now)
            self.waypoint=None
            return
        old=None if self.key is None else manager.records.get(self.key)
        if self.key is not None and (old is None or old.status in TERMINAL) and self.planner.goal==self.goal:
            self.planner._clear('mission_finished',now,failed=True)
        before=self.planner.counts.copy()
        self.waypoint=self.planner.update(grid,obs,now,peers,heading)
        goal=self.planner.goal
        if goal != self.goal:
            if self.key is not None:
                completed=any(self.planner.counts[k]>before[k] for k in ('goal_reached','goal_observed'))
                manager.finish(self.key,now,'succeeded' if completed else 'failed',
                               'frontier_observed' if completed else 'route_or_goal_invalidated')
            self.goal=goal
            self.key=None
        if goal is None:
            return
        if self.key is None:
            self.sequence+=1
            self.key=f'frontier:{self.planner.identifier}:{self.sequence}'
        old=manager.records.get(self.key)
        created=now if old is None else old.task.created
        cost=max(0,len(self.planner.path)-self.planner.index-1)*grid.p.resolution
        benefit=max(32.,min(500.,.01*(grid.cell_count-grid.known_count)))
        manager.offer(NavigationTask(self.key,'frontier-planner','frontier',self.planner.snapshot.world(goal),
                      benefit,cost,created,now+240,created+600,max_active=600),now)


class MissionWaypointRouter:
    """Only this adapter owns the external planner goal slot."""
    def __init__(self, identifier, parameters):
        self.navigator=FrontierPlanner(identifier,parameters)
        self.owner=None
        self.no_waypoint_since=None

    def command(self, task, frontier, obs, grid, radio, now, heading, hold=False):
        if task is None:
            if self.owner is not None:
                self.navigator.request_goal(None,now)
            self.owner=None
            return None,None
        if self.owner != task.key:
            self.navigator.request_goal(None,now)
            self.owner=task.key
            self.no_waypoint_since=None
        if hold and obs.position is not None:
            return Waypoint(tuple(obs.position),task.target,0.),None
        if task.kind=='frontier':
            planner=frontier.planner
            waypoint=frontier.waypoint
        else:
            planner=self.navigator
            planner.request_goal(task.target,now,ttl=max(1,min(task.valid_until,task.deadline)-now))
            waypoint=planner.update(grid,obs,now,radio.positions(now),heading)
        remaining=None
        if planner.path and obs.position is not None:
            remaining=(len(planner.path)-planner.index-1)*grid.p.resolution
            remaining+=float(np.linalg.norm(obs.position-planner.world_path[planner.index]))
        if waypoint is None:
            self.no_waypoint_since=now if self.no_waypoint_since is None else self.no_waypoint_since
        else:
            self.no_waypoint_since=None
            waypoint=Waypoint(waypoint.position,waypoint.goal,min(waypoint.speed,task.speed_limit))
        return waypoint,remaining
