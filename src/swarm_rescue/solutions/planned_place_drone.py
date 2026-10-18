"""Opt-in frontier controller on the unchanged mapping/radio/placement pipeline."""
import math
import time

from swarm_rescue.solutions.cooperative_place_drone import CooperativePlaceDrone
from swarm_rescue.solutions.components.frontier_planner import FrontierPlanner, PlannerParameters
from swarm_rescue.solutions.components.path_navigation import PathTeamBehavior, PathMotionAdapter, WaypointMotion


class PlannedPlaceDrone(CooperativePlaceDrone):
    """Planner inputs are adapter-compatible local maps and received peer data.

    Override PLANNER_PARAMETERS / DIRECTION_PREFERENCE without changing the map,
    radio format or placement component. The stable CooperativePlaceDrone class
    remains usable as a rollback and paired baseline.
    """
    PLANNER_PARAMETERS = PlannerParameters()
    DIRECTION_PREFERENCE = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.planner = FrontierPlanner(int(self.identifier), self.PLANNER_PARAMETERS,
                                       type(self).DIRECTION_PREFERENCE)
        self.path_motion = PathMotionAdapter()
        self.motion = WaypointMotion(int(self.identifier), self._team_size, self.p)
        self.team = PathTeamBehavior(int(self.identifier), self.p)

    def _motion_command(self, obs, now, angles, sites):
        self.team.observe(obs, self.grid, self.radio, now, angles)
        self.team.maintain_transfer(self.radio, self.motion, now)
        peers = self.radio.positions(now)
        mark = time.perf_counter()
        # Existing finite information-transfer maneuvers temporarily own cruise.
        transferring = bool(self.team.rendezvous_until or self.team.assist_until)
        heading = self.motion.travel_angle
        if heading is None:
            heading = 2 * math.pi * int(self.identifier) / self._team_size
        if transferring:
            self.planner.suspend(now)
            waypoint = None
        else:
            waypoint = self.planner.update(self.grid, obs, now, peers, heading)
        self._record_time('planning', mark)
        ordinary, self.ordinary_mode = self.path_motion.command(
            self.motion, obs, self.grid, peers, now, angles, sites, waypoint)
        self.team.tracking = waypoint is not None
        self.team.planning_grid = self.planner.snapshot
        self.team.walkable = self.planner.walkable
        command = self.team.command(obs, self.grid, self.radio, self.motion, now,
                                    angles, sites, ordinary, self.ordinary_mode)
        if self.ordinary_mode in ('emergency', 'escape', 'sensor_missing'):
            self.planner.suspend(now)
        return command

    def diagnostics(self):
        result = super().diagnostics()
        result['planner'] = self.planner.diagnostics()
        result['planner']['guided_steps'] = self.motion.guided_steps
        result['planner']['guided_avoid_steps'] = self.motion.guided_avoid_steps
        return result
