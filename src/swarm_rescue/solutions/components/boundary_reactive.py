"""Local observed-boundary exploration over the host four-state fact map.

The sandbox's exact segment barriers become measured WALL/NON_WALL_OBSTACLE
cells here. Closure is conditional on these noisy classifications, never a
proof of physical completeness. Navigation views cannot close fact boundaries.
"""
from collections import Counter, deque
import math
import json
import pickle
import time
import zlib

import cv2
import numpy as np

from swarm_rescue.solutions.components.frontier_planner import (
    GridSnapshot, frontier_mask, line_is_clear, reachable_paths, reconstruct_path,
)


def observed_boundary(state):
    """Retain every FREE→UNKNOWN edge, including isolated/unreachable cells."""
    free = state == 1
    unknown = state == 0
    edges = (np.count_nonzero(free[:-1] & unknown[1:])
             + np.count_nonzero(free[1:] & unknown[:-1])
             + np.count_nonzero(free[:, :-1] & unknown[:, 1:])
             + np.count_nonzero(free[:, 1:] & unknown[:, :-1]))
    return dict(kind='observed_four_state_boundary', open_edges=int(edges),
                free_cells=int(free.sum()), unknown_cells=int(unknown.sum()),
                complete=bool(free.any() and edges == 0),
                guarantee='conditional_on_noisy_observed_classifications')


def measured_free_cells(snapshot, position, heading, angles, ranges, radius=230.):
    """Provisional navigation only; no synthetic endpoint walls or fact writes."""
    step = snapshot.resolution / 2
    samples = np.arange(step, radius - 8., step)
    ranges = np.asarray(ranges, float)
    theta = np.asarray(angles) + heading
    xx = position[0] + np.cos(theta)[:, None] * samples
    yy = position[1] + np.sin(theta)[:, None] * samples
    rr = np.floor((snapshot.height / 2 - yy) / snapshot.resolution).astype(int)
    cc = np.floor((xx + snapshot.width / 2) / snapshot.resolution).astype(int)
    h, w = snapshot.state.shape
    valid = ((rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
             & np.isfinite(ranges[:, None]) & (ranges[:, None] > 0)
             & (samples < np.minimum(ranges[:, None] - 10., radius - 8.)))
    return np.unique(rr[valid] * w + cc[valid])


class BoundaryPlanner:
    """One independent path owner; leases/failed visits add cost, never erase debt."""
    def __init__(self, identifier):
        self.id = identifier
        self.home = None
        self.path = []
        self.target = None
        self.anchor = None
        self.key = 'boundary-start'
        self.kind = 'hold'
        self.last_plan = -999
        self.last_check = -999
        self.last = {}
        self.counts = Counter()
        self.events = deque(maxlen=512)
        self.times = []
        self.penalties = {}
        self.snapshot = None
        self.closed_since = None
        self.certificate = {}
        self.delivery_pose_stamp = None

    def invalidate(self, now, reason):
        if self.target is not None:
            self.penalties[tuple(np.round(self.target))] = now + 90
        self.path = []
        self.last_plan = -999
        self.counts[reason] += 1

    def refresh(self, grid, state, obs, angles, now, wall_review):
        facts = grid.state
        self.certificate = observed_boundary(facts)
        if self.certificate['complete']:
            if self.closed_since is None: self.closed_since = now
        else:
            self.closed_since = None
        nav = facts.copy()
        nav[(nav == 2) & wall_review.mask] = 1
        snapshot = GridSnapshot(nav, float(grid.p.resolution), grid.width, grid.height)
        cells = measured_free_cells(snapshot, state[:2], state[4], angles, obs.lidar,
                                    grid.p.lidar_range)
        cells = cells[nav.ravel()[cells] != 3]
        nav.ravel()[cells] = 1
        self.snapshot = GridSnapshot(nav, float(grid.p.resolution), grid.width, grid.height)
        # UNKNOWN is never traversed. Evidence review changes only this view.
        obstacle = ((nav == 2) | (nav == 3)).astype(np.uint8)
        distance = cv2.distanceTransform(1 - obstacle, cv2.DIST_L2, 5)
        clearance = np.minimum(distance, max(nav.shape) + 1.) * grid.p.resolution
        self.walk = (nav == 1) & (clearance >= 18.)
        self.walk[[0, -1], :] = False
        self.walk[:, [0, -1]] = False
        start = self.snapshot.cell(state[:2])
        self.search = None
        if start is None: return
        if not self.walk[start]:
            safe = np.argwhere(self.walk)
            if not len(safe): return
            distances = np.sum((safe - start) ** 2, axis=1)
            k = int(np.argmin(distances))
            candidate = tuple(safe[k])
            if (distances[k] * grid.p.resolution ** 2 > 48. ** 2
                    or not line_is_clear(nav == 1, start, candidate)):
                return
            start = candidate
        self.search = reachable_paths(self.walk, start, self.walk.size)

    def route(self, goal, position):
        if self.search is None: return []
        cells = reconstruct_path(self.search, tuple(map(int, goal)))
        if not cells: return []
        actual = self.snapshot.cell(position)
        if actual is None or not line_is_clear(self.snapshot.state == 1, actual, cells[0]):
            return []
        result = [list(map(float, position))]
        start = 0
        result.append(list(self.snapshot.world(cells[0])))
        while start < len(cells) - 1:
            end = min(len(cells) - 1, start + 24)
            while end > start + 1 and not line_is_clear(self.walk, cells[start], cells[end]):
                end -= 1
            result.append(list(self.snapshot.world(cells[end])))
            start = end
        return result

    def nearest_reachable(self, cells):
        """Project to an executable viewpoint without deleting the frontier."""
        if self.search is None or not len(cells): return None
        reachable = self.search[0] >= 0
        _, labels = cv2.distanceTransformWithLabels(
            (~reachable).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        rr, cc = np.nonzero(reachable)
        lookup = np.zeros((int(labels.max()) + 1, 2), dtype=int)
        lookup[labels[rr, cc]] = np.column_stack((rr, cc))
        return lookup[labels[cells[:, 0], cells[:, 1]]]

    def frontier_candidates(self, grid):
        return frontier_mask(grid.state)

    def plan(self, grid, state, obs, angles, now, wall_review, claims=(),
             delivery=False, destination=None):
        started = time.perf_counter()
        self.refresh(grid, state, obs, angles, now, wall_review)
        self.last_check = now
        position = state[:2]
        if self.home is None: self.home = list(map(float, position))
        self.penalties = {k:v for k,v in self.penalties.items() if v > now}
        mask = self.frontier_candidates(grid)
        anchors = np.argwhere(mask)
        self.counts['plans'] += 1
        self.path = []
        self.target = None
        self.anchor = None
        self.kind = 'hold'
        self.last_plan = now
        self.last = dict(step=now, frontier_cells=len(anchors),
                         open_edges=self.certificate['open_edges'], reachable_frontiers=0)
        if self.search is not None:
            if delivery or self.certificate['complete']:
                target = self.home if destination is None else destination
                cell = self.snapshot.cell(target)
                if cell is not None:
                    goal = self.nearest_reachable(np.array([cell]))[0]
                    # Do not chase a remote pose through UNKNOWN. A nearest
                    # known approach is allowed, then home remains fallback.
                    self.path = self.route(goal, position)
                    self.kind = 'delivery'
            elif len(anchors):
                goals = self.nearest_reachable(anchors)
                res = self.snapshot.resolution
                gap = np.linalg.norm(goals - anchors, axis=1) * res
                world = np.column_stack(((goals[:, 1] + .5) * res - grid.width / 2,
                                          grid.height / 2 - (goals[:, 0] + .5) * res))
                delta = world - position
                ranges = np.linalg.norm(delta, axis=1)
                directions = delta / np.maximum(1e-6, ranges[:, None])
                forward = np.array([math.cos(state[4]), math.sin(state[4])])
                bias_angle = math.radians(-120 + self.id * 72)
                bias = np.array([math.cos(bias_angle), math.sin(bias_angle)])
                cost = (self.search[0][goals[:, 0], goals[:, 1]] * res
                        + (230. if self.id < 2 else 55.) * (1 - directions @ forward)
                        + 65. * (1 - directions @ bias) + gap)
                # Viewpoints already under the craft get another scan, but
                # cannot indefinitely monopolize unresolved remote tasks.
                cost += np.where(ranges < 28., 400., 0.)
                for peer in claims:
                    if peer.get('target') is None: continue
                    overlap = np.maximum(0., 1 - np.linalg.norm(world - peer['target'], axis=1) / 250.)
                    cost += overlap * (600. if peer['id'] < self.id else 300.)
                for target in self.penalties:
                    cost += 600. * np.maximum(0., 1 - np.linalg.norm(world - target, axis=1) / 64.)
                eligible = gap <= 64.
                self.last['reachable_frontiers'] = int(eligible.sum())
                order = np.argsort(np.where(eligible, cost, np.inf))
                # Every boundary participates in ranking/closure. LOS checks
                # are bounded; no unchosen or failed edge is marked resolved.
                tried = set()
                for i in order:
                    if not eligible[i] or len(tried) >= 96: break
                    goal = tuple(goals[i])
                    if goal in tried: continue
                    tried.add(goal)
                    if not line_is_clear(self.snapshot.state == 1, goal, tuple(anchors[i])):
                        continue
                    path = self.route(goal, position)
                    if not path: continue
                    self.path = path
                    self.anchor = tuple(map(int, anchors[i]))
                    self.kind = 'explore'
                    break
        if self.path:
            self.target = list(self.path[-1])
        self.key = f'boundary:{self.kind}:{now}'
        self.last.update(kind=self.kind, target=self.target, anchor=self.anchor)
        self.events.append(self.last.copy())
        self.times.append(time.perf_counter() - started)
        return self.path

    def needs_plan(self, grid, state, now):
        if not self.path: return now - self.last_plan >= 12
        if now - self.last_plan >= 60: return True
        if now - self.last_check < 15: return False
        self.last_check = now
        if math.dist(state[:2], self.path[-1]) < 24.: return True
        if self.anchor is not None and not frontier_mask(grid.state)[self.anchor]: return True
        # All retained segments must still respect current known obstacles.
        snapshot = GridSnapshot.from_grid(grid)
        nav = (snapshot.state == 1)
        # Only the remaining suffix is checked; old visited start cells may
        # have changed classification without affecting the current route.
        nearest = int(np.argmin(np.sum((np.asarray(self.path) - state[:2]) ** 2, axis=1)))
        points = [state[:2], *self.path[nearest + 1:]]
        for a,b in zip(points, points[1:]):
            ca,cb = snapshot.cell(a),snapshot.cell(b)
            if ca is None or cb is None or not line_is_clear(nav,ca,cb): return True
        return False


class BoundaryProtocol:
    """Only received reports, source clocks, short leases and historical poses."""
    def __init__(self, owner):
        self.d = owner
        self.id = int(owner.identifier)
        self.n = owner._team_size
        self.nodes = {}
        self.counts = Counter()
        self.prepare = None
        self.points = []

    def own(self, state, now):
        d = self.d
        placement = d.direct_record()
        self.nodes[self.id] = dict(id=self.id, stamp=int(now),
            position=list(map(float, state[:2])), velocity=list(map(float, state[2:4])),
            known=int(d.grid.known_count), inventory=int(d.carried_bombs_count()),
            target=d.boundary.target if placement is None else list(placement.task.target),
            kind=d.boundary.kind if placement is None else 'placement', expires=int(now+90),
            closed=bool(d.boundary.certificate.get('complete', False)))

    def fresh(self, now, ttl=90):
        return {i:r for i,r in self.nodes.items() if 0 <= now-r['stamp'] <= ttl}

    def claims(self, now):
        return [r for i,r in self.fresh(now).items() if i != self.id
                and r['expires'] >= now and r.get('kind') == 'explore']

    def receive(self, payload, sender, now):
        for node in payload.get('nodes', ()):
            try:
                i,stamp = node['id'],node['stamp']
                if (type(i) is not int or not 0 <= i < self.n or i == self.id
                        or type(stamp) is not int or not 0 <= stamp <= now
                        or len(node['position']) != 2 or len(node['velocity']) != 2
                        or not all(math.isfinite(float(v)) for v in (*node['position'], *node['velocity']))
                        or (node.get('target') is not None and
                            (len(node['target']) != 2 or not all(math.isfinite(float(v)) for v in node['target'])))
                        or not stamp <= node['expires'] <= stamp + 90):
                    continue
                if stamp > self.nodes.get(i, {}).get('stamp', -1):
                    self.nodes[i] = node
                    self.counts['reports_received'] += 1
            except (KeyError, TypeError, ValueError):
                self.counts['invalid_reports'] += 1

    def packet(self, now):
        # SwarmWire carries this bounded metadata over the unchanged native
        # source/four-state radio. Historical poses keep their original time.
        return dict(nodes=list(self.nodes.values()), points=[], hypotheses=[])

    def submitter(self, now):
        return max(self.fresh(now), key=lambda i:(self.nodes[i]['known'], -i), default=self.id)

    def fusion_ready(self, now):
        # Observed closure is the stop condition; never claim all-source ACK.
        return False


class BoundaryWire:
    """Distinct bounded envelope; native tile/source/intent formats unchanged."""
    tag = 'boundary-reactive-v1'

    def __init__(self, base, protocol):
        self.base = base
        self.protocol = protocol
        self.outgoing = ('boundary-idle', protocol.id)
        self.counts = Counter()

    def __getattr__(self, name):
        return getattr(self.base, name)

    def message(self):
        packet = self.outgoing
        self.outgoing = ('boundary-idle', self.protocol.id)
        return packet

    def prepare(self, now, *args, **kwargs):
        self.base.prepare(now, *args, **kwargs)
        native = self.base.message()
        meta = zlib.compress(json.dumps(self.protocol.packet(now), separators=(',', ':')).encode(), 3)
        packet = (self.tag, native, meta)
        size = len(pickle.dumps(packet, protocol=5))
        if size > 32768:
            packet = native
            self.counts['metadata_deferred'] += 1
        self.outgoing = packet
        self.counts['maximum_packet_bytes'] = max(self.counts['maximum_packet_bytes'],
                                                  len(pickle.dumps(packet, protocol=5)))

    def receive(self, messages, now):
        for sender, packet in messages:
            if isinstance(packet, tuple) and len(packet) == 3 and packet[0] == self.tag:
                native, blob = packet[1:]
                before = self.base.received_packets
                self.base.receive(((sender, native),), now)
                if before == self.base.received_packets: continue
                try:
                    dec = zlib.decompressobj()
                    raw = dec.decompress(blob, 32769)
                    if len(raw) > 32768 or dec.unconsumed_tail or not dec.eof:
                        self.counts['invalid_metadata'] += 1
                        continue
                    self.protocol.receive(json.loads(raw), native[1], now)
                except (ValueError, TypeError, KeyError, zlib.error):
                    self.counts['invalid_metadata'] += 1
            else:
                self.base.receive(((sender, packet),), now)
