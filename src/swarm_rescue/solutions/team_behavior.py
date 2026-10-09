"""Local exploration primitives. No global routes, formation waypoints or truth.

The ordinary controller runs first. Team actions only replace clear cruise;
emergency braking, escape and obstacle avoidance keep their priority.
"""
from collections import Counter, deque
import math
import numpy as np
from swarm_rescue.solutions.experiment_mapping import wrap


class TeamBehavior:
    def __init__(self, identifier, parameters):
        self.identifier = identifier
        self.p = parameters
        self.visits = deque()
        self.revisits = deque()
        self.last_revisit_turn = -10000
        self.wall = None
        self.last_contact = None
        self.last_contact_stamp = -10000
        self.rendezvous_until = 0
        self.rendezvous_cooldown = 0
        self.rendezvous_resume = None
        self.last_attempted_contact = -10000
        self.assist_until = 0
        self.assist_resume = None
        self.assist_cooldown = 0
        self.last_ack = -10000
        self.cooperation_until = 0
        self.cooperation_cooldown = 0
        self.mode = 'independent'
        self.counts = Counter()
        self.revisit_turns = 0
        self.rendezvous_started = 0
        self.rendezvous_completed = 0
        self.rendezvous_timed_out = 0

    def observe(self, obs, grid, radio, now, angles):
        for state, _ in radio.fresh_direct(now):
            if state[1] > self.last_contact_stamp:
                self.last_contact_stamp = state[1]
                self.last_contact = np.asarray(state[2], dtype=float)
        if obs.position is None or obs.heading is None:
            self.wall = None
            return
        if now % self.p.visit_period == 0:
            while self.visits and now - self.visits[0][0] > self.p.visit_horizon:
                self.visits.popleft()
            older = [position for stamp, position in self.visits if now - stamp >= self.p.visit_min_age]
            revisit = bool(older and np.min(np.linalg.norm(np.asarray(older) - obs.position, axis=1)) <= self.p.visit_radius)
            self.visits.append((now, obs.position.copy()))
            self.revisits.append((now, revisit))
            while self.revisits and now - self.revisits[0][0] > 60:
                self.revisits.popleft()
            self.wall = self._wall_context(obs, now, angles) if self.p.wall_cooperation_enabled else None

    def _wall_context(self, obs, now, angles):
        if obs.lidar is None:
            return None
        ranges = obs.lidar
        valid = np.isfinite(ranges) & (ranges > self.p.emergency_distance) & (ranges < self.p.wall_detect_range)
        # Transient objects block rays but are not wall cooperation targets.
        for obj in obs.semantic or ():
            if obj.entity_type.name in ('DRONE', 'BOMB', 'DISPOSAL_CENTER', 'OTHER') and math.isfinite(obj.angle) and math.isfinite(obj.distance):
                gap = np.abs((angles - obj.angle + math.pi) % (2 * math.pi) - math.pi)
                valid &= ~((gap <= self.p.semantic_angle_margin) & (np.abs(ranges - obj.distance) <= self.p.semantic_distance_margin + .15 * obj.distance))
        candidates = np.flatnonzero(valid)
        if len(candidates) < 5:
            return None
        nearest = candidates[np.argmin(ranges[candidates])]
        gap = np.abs((angles - angles[nearest] + math.pi) % (2 * math.pi) - math.pi)
        selected = valid & (gap <= .25)
        if np.count_nonzero(selected) < 5:
            return None
        a = angles[selected] + obs.heading
        points = obs.position + np.column_stack((np.cos(a), np.sin(a))) * ranges[selected, None]
        center = np.mean(points, axis=0)
        values, vectors = np.linalg.eigh(np.cov((points - center).T))
        if values[-1] < 30 or values[0] > .18 * values[-1]:
            return None
        tangent = vectors[:, -1]
        if tangent[0] < 0 or (abs(tangent[0]) < 1e-6 and tangent[1] < 0):
            tangent = -tangent
        normal = obs.position - center
        distance = float(np.linalg.norm(normal))
        normal /= max(1., distance)
        return (now, tuple(map(float, center)), tuple(map(float, tangent)), tuple(map(float, normal)), distance)

    def _clear_command(self, obs, motion, ranges, angles, velocity, update_trend=False):
        speed = float(np.linalg.norm(velocity))
        direction = math.atan2(velocity[1], velocity[0]) if speed > .05 else obs.heading
        clearance = motion.clearance(ranges, angles, wrap(direction - obs.heading))
        if clearance is None or (speed > .05 and clearance < self.p.obstacle_distance):
            return None
        if update_trend and speed > .05:
            motion.travel_angle = direction
        return motion._feedback(obs, direction, min(speed, self.p.cruise_speed))

    def _rendezvous(self, obs, radio, motion, now, angles, ranges):
        if not self.p.rendezvous_enabled or radio.team_size <= 1:
            return None
        if radio.last_ack > self.last_ack:
            self.last_ack = radio.last_ack
            if self.rendezvous_until:
                self.rendezvous_completed += 1
                self.rendezvous_until = 0
                self.rendezvous_cooldown = now + self.p.rendezvous_cooldown
                if self.rendezvous_resume is not None:
                    motion.travel_angle = self.rendezvous_resume
        if self.rendezvous_until and (now >= self.rendezvous_until or radio.debt_since is None):
            if radio.debt_since is not None:
                self.rendezvous_timed_out += 1
            self.rendezvous_until = 0
            self.rendezvous_cooldown = now + self.p.rendezvous_cooldown
            if self.rendezvous_resume is not None:
                motion.travel_angle = self.rendezvous_resume
        if (not self.rendezvous_until and now >= self.rendezvous_cooldown
                and radio.outstanding_age(now) >= self.p.rendezvous_age and self.last_contact is not None
                and self.last_contact_stamp > self.last_attempted_contact):
            self.rendezvous_until = now + self.p.rendezvous_duration
            self.rendezvous_started += 1
            self.rendezvous_resume = motion.travel_angle
            self.last_attempted_contact = self.last_contact_stamp
        peers = radio.fresh_direct(now)
        # A receiver briefly cooperates with a donor's explicit transfer intent.
        donors = [state for state, auxiliary in peers if auxiliary[4] == 'rendezvous']
        if self.assist_until and (not donors or now >= self.assist_until):
            self.assist_until = 0
            self.assist_cooldown = now + self.p.rendezvous_cooldown
            if self.assist_resume is not None:
                motion.travel_angle = self.assist_resume
        if not self.rendezvous_until and donors:
            if now < self.assist_cooldown:
                return None
            if not self.assist_until:
                self.assist_until = now + self.p.contact_hold
                self.assist_resume = motion.travel_angle
        if not self.rendezvous_until and not donors:
            return None
        if peers and self.rendezvous_until:
            target = np.asarray(min(peers, key=lambda p: np.linalg.norm(np.asarray(p[0][2]) - obs.position))[0][2])
        elif donors:
            target = np.asarray(min(donors, key=lambda s: np.linalg.norm(np.asarray(s[2]) - obs.position))[2])
        else:
            target = self.last_contact
        delta = target - obs.position
        distance = float(np.linalg.norm(delta))
        if peers or donors:
            # Brake inside the contact zone instead of leaving after one packet.
            speed = min(1.2, max(0., (distance - 175.) / 50.))
            velocity = delta / max(1., distance) * speed
            command = self._clear_command(obs, motion, ranges, angles, velocity, update_trend=True)
        else:
            direction = math.atan2(delta[1], delta[0])
            headings = direction + np.array([0., .6, -.6, 1.2, -1.2])
            choices = [(math.cos(a - direction), a) for a in headings
                       if (motion.clearance(ranges, angles, wrap(a - obs.heading)) or 0.) >= self.p.obstacle_distance]
            if not choices:
                return None
            _, angle = max(choices)
            command = self._clear_command(obs, motion, ranges, angles, 2. * np.array([math.cos(angle), math.sin(angle)]), update_trend=True)
        if command is not None:
            self.mode = 'rendezvous' if self.rendezvous_until else 'contact-transfer'
        return command

    def _revisit(self, obs, grid, radio, motion, now, angles, ranges):
        if (not self.p.memory_enabled or now - self.last_revisit_turn < self.p.revisit_cooldown
                or len(self.revisits) < 5 or sum(v for _, v in self.revisits) < .5 * len(self.revisits)
                or grid.recent_gain(now, local=True) >= 2 * self.p.low_gain_fraction * grid.cell_count):
            return None
        trend = motion.travel_angle
        headings = trend + np.array([.7, -.7, 1.3, -1.3, 2.1, -2.1])
        old = np.asarray([p for stamp, p in self.visits if now - stamp >= self.p.visit_min_age])
        choices = []
        for angle in headings:
            if (motion.clearance(ranges, angles, wrap(angle - obs.heading)) or 0.) < self.p.obstacle_distance:
                continue
            vector = np.array([math.cos(angle), math.sin(angle)])
            distances = np.arange(40., 261., 40.)
            points = obs.position + distances[:, None] * vector
            rr, cc, valid = grid.indices(points[:, 0], points[:, 1])
            gain = np.count_nonzero(grid.state[rr[valid], cc[valid]] == 0)
            repeat = np.count_nonzero(np.linalg.norm(old[:, None, :] - points[None, :, :], axis=2) < 40.) if len(old) else 0
            ahead = (grid.cx - obs.position[0]) * vector[0] + (grid.cy - obs.position[1]) * vector[1]
            unknown = np.count_nonzero((grid.state == 0) & (ahead > 0)) / max(1, grid.cell_count)
            crowding = sum(np.dot(np.asarray(p) - obs.position, vector) > 0 for p in radio.positions(now))
            score = gain * 3. - min(20, repeat) + 3. * unknown - .5 * crowding
            choices.append((score, -abs(wrap(angle - trend)), angle))
        if not choices:
            return None
        _, _, angle = max(choices)
        motion.travel_angle = wrap(angle)
        motion.turn_until = now + self.p.turn_hold_steps
        self.last_revisit_turn = now
        self.revisit_turns += 1
        self.mode = 'revisit-turn'
        return motion._feedback(obs, angle, self.p.turn_speed)

    def _cooperate(self, obs, radio, motion, now, angles, ranges):
        if not self.p.cooperation_enabled or now < self.cooperation_cooldown:
            return None
        if self.cooperation_until and now >= self.cooperation_until:
            self.cooperation_until = 0
            self.cooperation_cooldown = now + self.p.cooperation_cooldown
            return None
        peers = radio.fresh_direct(now)
        trend = np.array([math.cos(motion.travel_angle), math.sin(motion.travel_angle)])
        wall_peers = []
        if self.p.wall_cooperation_enabled and self.wall is not None and now - self.wall[0] <= 12:
            _, center, tangent, normal, distance = self.wall
            center, tangent, normal = map(np.asarray, (center, tangent, normal))
            direction = tangent * (1 if np.dot(tangent, trend) >= 0 else -1)
            for state, auxiliary in peers:
                wall = auxiliary[3]
                velocity = auxiliary[2]
                if wall is None or velocity is None or now - wall[0] > self.p.cooperation_ttl:
                    continue
                _, pc, pt, pn, _ = wall
                delta = np.asarray(pc) - center
                if abs(np.dot(tangent, pt)) < .9 or abs(np.dot(delta, normal)) > 30 or abs(np.dot(delta, tangent)) > 210:
                    continue
                if np.dot(trend, direction) < .75 or np.dot(velocity, direction) < .4:
                    continue
                wall_peers.append((state, auxiliary, float(np.dot(normal, pn))))
            if wall_peers:
                state, _, same_side = min(wall_peers, key=lambda p: (np.linalg.norm(np.asarray(p[0][2]) - obs.position), p[0][0]))
                along = float(np.dot(np.asarray(state[2]) - obs.position, direction))
                if same_side > .4:
                    following = along > 0
                    speed = 2. + float(np.clip(.012 * (along - self.p.wall_follow_gap), -.7, .3)) if following else 2.
                    standoff = self.p.wall_review_standoff if following else self.p.wall_standoff
                    mode = 'wall-review' if following else 'wall-lead'
                elif same_side < -.4:
                    speed = 2. + float(np.clip(.008 * along, -.3, .3))
                    standoff = self.p.wall_standoff
                    mode = 'wall-two-sides'
                else:
                    return None
                velocity = direction * speed + normal * float(np.clip(.025 * (standoff - distance), -.5, .7))
                command = self._clear_command(obs, motion, ranges, angles, velocity, update_trend=True)
                if command is not None:
                    self.mode = mode
                    self.cooperation_until = self.cooperation_until or now + self.p.cooperation_duration
                    return command
        compatible = []
        spread = np.zeros(2)
        for state, auxiliary in peers:
            velocity = auxiliary[2]
            if velocity is None or np.linalg.norm(velocity) < .6 or np.dot(velocity, trend) / np.linalg.norm(velocity) < .5:
                continue
            delta = obs.position - np.asarray(state[2])
            distance = float(np.linalg.norm(delta))
            if distance > 230:
                continue
            compatible.append(np.asarray(velocity))
            if distance < self.p.cooperation_gap:
                spread += .9 * (1 - distance / self.p.cooperation_gap) * delta / max(1., distance)
        if not compatible:
            self.cooperation_until = 0
            return None
        velocity = self.p.cruise_speed * trend
        velocity += .25 * (np.mean(compatible, axis=0) - velocity) + spread
        command = self._clear_command(obs, motion, ranges, angles, velocity)
        if command is not None:
            self.mode = 'spread-cruise'
            self.cooperation_until = self.cooperation_until or now + self.p.cooperation_duration
        return command

    def command(self, obs, grid, radio, motion, now, angles, bomb_positions, ordinary, ordinary_mode):
        self.mode = 'independent'
        if ordinary_mode != 'cruise':
            self.counts[ordinary_mode] += 1
            return ordinary
        ranges = motion._navigation_lidar(obs, angles, bomb_positions)
        for action in (self._rendezvous, self._revisit, self._cooperate):
            if action == self._revisit:
                command = action(obs, grid, radio, motion, now, angles, ranges)
            else:
                command = action(obs, radio, motion, now, angles, ranges)
            if command is not None:
                self.counts[self.mode] += 1
                return command
        self.counts[self.mode] += 1
        return ordinary
