"""Placement decision and pulse/inventory bookkeeping, without drone objects."""
import math
import numpy as np


class AlongRoutePlacement:
    """Placement teammate replaces this measured, along-route acceptance rule."""

    def choose_site(self, obs, now, parameters, known_bombs):
        p = parameters
        if (now < p.bomb_start_step or obs.position is None or obs.heading is None
                or obs.velocity is None or obs.lidar is None):
            return False
        valid = np.isfinite(obs.lidar) & (obs.lidar > 0)
        if np.count_nonzero(valid) < 0.8 * len(obs.lidar):
            return False
        if np.min(obs.lidar[valid]) < p.bomb_wall_clearance:
            return False
        if np.linalg.norm(obs.velocity) > p.cruise_speed + 1.0:
            return False
        known = list(known_bombs)
        for obj in obs.semantic or ():
            if (obj.entity_type.name == 'BOMB' and math.isfinite(obj.distance)
                    and math.isfinite(obj.angle)):
                angle = obs.heading + obj.angle
                known.append((obs.position[0] + obj.distance * math.cos(angle),
                              obs.position[1] + obj.distance * math.sin(angle)))
        return all(math.hypot(obs.position[0] - x, obs.position[1] - y)
                   >= p.bomb_separation for x, y in known)


class BombDeployment:
    """Reliable 0→1 release and inventory confirmation; one instance per drone."""

    def __init__(self, identifier, parameters):
        self.identifier = identifier
        self.p = parameters
        self.initial_inventory = None
        self.inventory = None
        self.attempt = None
        self.last_attempt = -10000
        self.previous_pulse = 0
        self.attempts = 0
        self.successes = 0

    def confirm(self, inventory):
        event = None
        if self.initial_inventory is None:
            self.initial_inventory = inventory
        if self.inventory is not None and inventory < self.inventory:
            self.successes += self.inventory - inventory
            if self.attempt is not None:
                stamp, position = self.attempt
                number = self.initial_inventory - inventory
                event = (self.identifier, number, stamp, position)
            self.attempt = None
        self.inventory = inventory
        return event

    def apply(self, command, obs, now, inventory, grasped, choose_site):
        # Caller starts with place_bomb=0. After any attempt there is a low step.
        if self.previous_pulse:
            self.previous_pulse = 0
            return
        if (inventory <= 0 or grasped
                or now - self.last_attempt < self.p.bomb_retry_steps):
            return
        if not choose_site(obs, now):
            return
        command['place_bomb'] = 1
        self.previous_pulse = 1
        self.last_attempt = now
        self.attempt = (now, tuple(map(float, obs.position)))
        self.attempts += 1
