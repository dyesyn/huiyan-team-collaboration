"""Measurement-only velocity feedback, half-plane avoidance and bounded escape."""
from collections import deque, Counter
from dataclasses import dataclass
import math
import numpy as np
from swarm_rescue.solutions.experiment_mapping import wrap

@dataclass
class Measurements:
    position: object = None
    heading: object = None
    velocity: object = None
    local_velocity: object = None
    lidar: object = None
    semantic: object = None

def read_measurements(drone, pose=None):

    def finite_vector(value, length):
        if value is None:
            return None
        value = np.asarray(value, dtype=float)
        return value.copy() if value.shape == (length,) and np.all(np.isfinite(value)) else None
    position = finite_vector(drone.measured_gps_position(), 2)
    velocity = finite_vector(drone.measured_velocity(), 2)
    heading = drone.measured_compass_angle()
    if heading is not None and (not math.isfinite(heading)):
        heading = None
    odo = finite_vector(drone.odometer_values(), 3)
    if pose is not None:
        # Inside a NO_GPS_ZONE the fix and the compass both disappear; the
        # estimator keeps a pose alive from the odometer alone. With a fix
        # available it is a pass-through and changes nothing.
        position, heading, velocity = pose.resolve(position, heading, velocity, odo)
    local = None if odo is None else odo[0] * np.array([math.cos(odo[1] - odo[2]), math.sin(odo[1] - odo[2])])
    lidar = drone.lidar_values()
    if lidar is not None:
        lidar = np.asarray(lidar, dtype=float).copy()
    return Measurements(position, heading, velocity, local, lidar, drone.semantic_values())

def safe_command(force, rotation):
    force = np.nan_to_num(np.asarray(force, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    force /= max(1.0, float(np.linalg.norm(force)))
    rotation = float(rotation) if math.isfinite(rotation) else 0.0
    return dict(forward=float(np.clip(force[0], -1, 1)), lateral=float(np.clip(force[1], -1, 1)), rotation=float(np.clip(rotation, -1, 1)), grasper=0, place_bomb=0)

class Motion:

    def __init__(self, identifier, team_size, parameters):
        self.p = parameters
        self.identifier = identifier
        self.team_size = max(1, team_size)
        self.travel_angle = None
        self.turn_sign = 1 if identifier % 2 == 0 else -1
        self.turn_until = 0
        self.emergency_until = 0
        self.escape_until = 0
        self.escape_angle = 0.0
        self.last_escape = -10000
        self.positions = deque()
        self.modes = Counter()
        self.turn_choices = 0
        self.escapes = 0
        self.last_scores = None
        self.last_navigation = {}

    def _navigation_lidar(self, obs, angles, bomb_positions=()):
        if obs.lidar is None:
            return None
        ranges = obs.lidar.copy()
        # Placed bombs have no drone collision in place mode; others remain
        # navigation obstacles even when excluded from permanent wall mapping.
        for obj in obs.semantic or ():
            if obj.entity_type.name != 'BOMB' or not math.isfinite(obj.distance):
                continue
            gap = np.abs((angles - obj.angle + math.pi) % (2 * math.pi) - math.pi)
            ignore = (gap < self.p.semantic_angle_margin) & (np.abs(ranges - obj.distance) < self.p.semantic_distance_margin + self.p.semantic_distance_scale * obj.distance)
            ranges[ignore] = self.p.lidar_range
        # A just-deployed bomb may surround the ray origin before the coarse
        # semantic sensor identifies it. Only use communicated measured sites.
        if obs.position is not None and obs.heading is not None:
            ends = obs.position + np.column_stack((np.cos(angles + obs.heading), np.sin(angles + obs.heading))) * np.maximum(ranges, 0.0)[:, None]
            for site in bomb_positions:
                ignore = np.linalg.norm(ends - np.asarray(site), axis=1) < self.p.known_bomb_mask_radius
                ranges[ignore] = self.p.lidar_range
        return ranges

    def clearance(self, ranges, angles, local_angle, cone=None):
        if ranges is None:
            return None
        gap = np.abs((angles - local_angle + math.pi) % (2 * math.pi) - math.pi)
        mask = (gap <= (self.p.movement_cone if cone is None else cone)) & np.isfinite(ranges)
        if not np.any(mask):
            return None
        return float(np.clip(np.min(ranges[mask]), 0.0, self.p.lidar_range))

    def choose_direction(self, grid, obs, movement_angle, teammates, reverse_preference=False):
        left, right = grid.direction_scores(obs.position, movement_angle, teammates)
        self.last_scores = (left, right)
        tolerance = self.p.direction_tie_fraction * grid.cell_count
        if abs(left - right) > tolerance:
            self.turn_sign = 1 if left > right else -1
        elif reverse_preference:
            self.turn_sign *= -1
        self.turn_choices += 1
        return self.turn_sign

    def _feedback(self, obs, angle, speed, brake=False):
        if obs.heading is None:
            local = np.zeros(2) if obs.local_velocity is None else -0.7 * obs.local_velocity
            return safe_command(local, 0.0)
        if obs.velocity is None:
            return safe_command(np.zeros(2), 0.0)
        target = speed * np.array([math.cos(angle), math.sin(angle)])
        force = -self.p.braking_gain * obs.velocity if brake else self.p.velocity_gain * (target - obs.velocity) + self.p.speed_feedforward * target
        c, s = (math.cos(obs.heading), math.sin(obs.heading))
        local = np.array([c * force[0] + s * force[1], -s * force[0] + c * force[1]])
        rotation = self.p.heading_gain * wrap(angle - obs.heading)
        return safe_command(local, rotation)

    def _escape(self, obs, ranges, angles, now, grid, teammates, movement_angle):
        self.choose_direction(grid, obs, movement_angle, teammates, reverse_preference=True)
        # A few safe local headings, no path search. Prefer selected side/back.
        offsets = np.array([self.turn_sign * math.pi / 2, self.turn_sign * 2 * math.pi / 3, math.pi, -self.turn_sign * math.pi / 2, 0.0])
        headings = movement_angle + offsets
        clear = [self.clearance(ranges, angles, wrap(a - obs.heading)) or 0.0 for a in headings]
        self.escape_angle = float(headings[int(np.argmax(clear))])
        self.escape_until = now + self.p.escape_steps
        self.last_escape = now
        self.escapes += 1

    def _planned_command(self, obs, ranges, angles, now, ahead):
        """Optional steering seam, reached only after emergency/escape handling."""
        return None

    def command(self, obs, grid, teammates, now, angles, bomb_positions=()):
        if obs.heading is None or obs.velocity is None or obs.position is None or (obs.lidar is None):
            self.modes['sensor_missing'] += 1
            return self._feedback(obs, 0.0, 0.0, brake=True)
        if self.travel_angle is None:
            # Fixed world headings spread identifiers; no spawn truth is read.
            self.travel_angle = 2 * math.pi * self.identifier / self.team_size
        ranges = self._navigation_lidar(obs, angles, bomb_positions)
        if not np.any(np.isfinite(ranges)):
            self.modes['sensor_missing'] += 1
            return self._feedback(obs, self.travel_angle, 0.0, brake=True)
        speed = float(np.linalg.norm(obs.velocity))
        movement_angle = math.atan2(obs.velocity[1], obs.velocity[0]) if speed > self.p.moving_threshold else obs.heading
        ahead = self.clearance(ranges, angles, wrap(movement_angle - obs.heading))
        desired = self.clearance(ranges, angles, wrap(self.travel_angle - obs.heading))
        if ahead is None or desired is None:
            self.modes['sensor_missing'] += 1
            return self._feedback(obs, self.travel_angle, 0.0, brake=True)
        self.positions.append((now, obs.position.copy()))
        while self.positions and self.positions[0][0] < now - self.p.stuck_window:
            self.positions.popleft()
        nearest = float(np.min(np.clip(ranges[np.isfinite(ranges)], 0.0, self.p.lidar_range)))
        self.last_navigation = dict(ahead=ahead, desired=desired, nearest=nearest, speed=speed, travel_angle=self.travel_angle, heading=obs.heading)
        danger = ahead is not None and ahead < self.p.emergency_distance and (speed > self.p.moving_threshold) or (nearest < self.p.close_distance and now >= self.escape_until and (speed <= self.p.moving_threshold))
        if danger:
            self.emergency_until = now + self.p.emergency_hold_steps
        if now < self.emergency_until:
            if now >= self.escape_until:
                self._escape(obs, ranges, angles, now, grid, teammates, movement_angle)
            self.modes['emergency'] += 1
            # Brake first, then move out when slow enough. Still bounded by
            # clearance in the escape direction; do not accelerate into walls.
            clear = self.clearance(ranges, angles, wrap(self.escape_angle - obs.heading)) or 0.0
            escape_speed = self.p.escape_speed if clear > self.p.emergency_distance else 0.0
            return self._feedback(obs, self.escape_angle, escape_speed, brake=speed > self.p.emergency_resume_speed)
        stuck = self.positions and now - self.positions[0][0] >= self.p.stuck_window - 3 and (np.linalg.norm(obs.position - self.positions[0][1]) < self.p.stuck_displacement)
        low_gain = (not getattr(self, '_navigation_task_active', False)
                    and now > self.p.low_gain_window
                    and grid.recent_gain(now, local=True) < self.p.low_gain_fraction * grid.cell_count)
        if (stuck or low_gain) and now - self.last_escape > self.p.escape_cooldown and (now >= self.escape_until):
            self._escape(obs, ranges, angles, now, grid, teammates, movement_angle)
        if now < self.escape_until:
            self.modes['escape'] += 1
            clear = self.clearance(ranges, angles, wrap(self.escape_angle - obs.heading)) or 0.0
            return self._feedback(obs, self.escape_angle, self.p.escape_speed if clear > self.p.emergency_distance else 0.0)
        if self.escape_until and now >= self.escape_until:
            self.travel_angle = self.escape_angle
            self.escape_until = 0
            self.turn_until = now + self.p.turn_hold_steps
        planned = self._planned_command(obs, ranges, angles, now, ahead)
        if planned is not None:
            return planned
        blocked = desired is not None and desired < self.p.obstacle_distance or (ahead is not None and ahead < self.p.obstacle_distance)
        if blocked and now >= self.turn_until:
            sign = self.choose_direction(grid, obs, movement_angle, teammates)
            self.travel_angle = wrap(movement_angle + sign * self.p.turn_angle)
            self.turn_until = now + self.p.turn_hold_steps
        if blocked or now < self.turn_until:
            self.modes['avoid'] += 1
            clear = self.clearance(ranges, angles, wrap(self.travel_angle - obs.heading)) or 0.0
            turn_speed = self.p.turn_speed * min(1.0, max(0.0, (clear - self.p.emergency_distance) / (self.p.obstacle_distance - self.p.emergency_distance)))
            return self._feedback(obs, self.travel_angle, turn_speed)
        self.modes['cruise'] += 1
        return self._feedback(obs, self.travel_angle, self.p.cruise_speed)
