"""Waypoint execution and team arbitration, independent of physics objects."""
import math

import numpy as np

from swarm_rescue.solutions.components.frontier_planner import line_is_clear
from swarm_rescue.solutions.experiment_mapping import wrap
from swarm_rescue.solutions.experiment_motion import Motion
from swarm_rescue.solutions.team_behavior import TeamBehavior


class PathTeamBehavior(TeamBehavior):
    def __init__(self, identifier, parameters):
        super().__init__(identifier, parameters)
        self.tracking = False
        self.planning_grid = None
        self.walkable = None

    def maintain_transfer(self, radio, motion, now):
        """Timeout bookkeeping must run even during an obstacle maneuver."""
        if self.rendezvous_until and (now >= self.rendezvous_until or radio.debt_since is None
                                     or radio.last_ack > self.last_ack):
            if radio.debt_since is None or radio.last_ack > self.last_ack:
                self.rendezvous_completed += 1
            else:
                self.rendezvous_timed_out += 1
            self.last_ack = max(self.last_ack, radio.last_ack)
            self.rendezvous_until = 0
            self.rendezvous_cooldown = now + self.p.rendezvous_cooldown
            if self.rendezvous_resume is not None:
                motion.travel_angle = self.rendezvous_resume
        if self.assist_until and now >= self.assist_until:
            self.assist_until = 0
            self.assist_cooldown = now + self.p.rendezvous_cooldown
            if self.assist_resume is not None:
                motion.travel_angle = self.assist_resume

    def _revisit(self, *args):
        return None if self.tracking else super()._revisit(*args)

    def _clear_command(self, obs, motion, ranges, angles, velocity, update_trend=False):
        if self.tracking and not update_trend:
            speed = float(np.linalg.norm(velocity))
            direction = math.atan2(velocity[1], velocity[0]) if speed > .05 else motion.travel_angle
            if abs(wrap(direction - motion.travel_angle)) > .2:
                return None
            if self.planning_grid is not None and speed > .05:
                start = self.planning_grid.cell(obs.position)
                end = self.planning_grid.cell(obs.position + velocity / speed * 48.)
                if start is None or end is None or not line_is_clear(self.walkable, start, end):
                    return None
        return super()._clear_command(obs, motion, ranges, angles, velocity, update_trend)


class WaypointMotion(Motion):
    """Reuse Motion's safety states, replacing only ordinary steering decisions."""
    def __init__(self, identifier, team_size, parameters):
        super().__init__(identifier, team_size, parameters)
        self.waypoint = None
        self._navigation_task_active = False
        self.guided_steps = 0
        self.guided_avoid_steps = 0

    def _planned_command(self, obs, ranges, angles, now, ahead):
        if self.waypoint is None or now < self.turn_until:
            return None
        delta = np.asarray(self.waypoint.position) - obs.position
        angle = math.atan2(delta[1], delta[0])
        desired = self.clearance(ranges, angles, wrap(angle - obs.heading))
        if desired is None or min(desired, ahead) <= self.p.emergency_distance:
            return None
        # A known-safe route can steer through a bend while slowing down; it
        # must not repeatedly choose an unrelated half-plane escape direction.
        clearance = min(desired, ahead)
        avoiding = clearance < self.p.obstacle_distance
        speed = min(self.waypoint.speed, max(.25, float(np.linalg.norm(delta)) / 10.))
        if avoiding:
            speed = min(speed, self.p.turn_speed * (clearance - self.p.emergency_distance)
                        / (self.p.obstacle_distance - self.p.emergency_distance))
        self.travel_angle = angle
        self.modes['avoid' if avoiding else 'cruise'] += 1
        self.guided_steps += 1
        self.guided_avoid_steps += int(avoiding)
        return self._feedback(obs, angle, speed)


class PathMotionAdapter:
    def command(self, motion, obs, grid, peers, now, angles, sites, waypoint):
        before = motion.modes.copy()
        motion.waypoint = waypoint
        motion._navigation_task_active = waypoint is not None
        holding = now < max(motion.emergency_until, motion.escape_until, motion.turn_until)
        if waypoint is not None and not holding:
            delta = np.asarray(waypoint.position) - obs.position
            motion.travel_angle = math.atan2(delta[1], delta[0])
        ordinary = motion.command(obs, grid, peers, now, angles, sites)
        mode = next((key for key, value in motion.modes.items() if value > before[key]), 'sensor_missing')
        return ordinary, mode
