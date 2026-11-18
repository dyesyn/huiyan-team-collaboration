"""Local-map frontier exploration. No drone, simulator, radio or truth imports.

The map adapter copies only the three-state grid at bounded intervals. Uniform
4-neighbour BFS gives reachability and distances to all frontier candidates in
one pass. Unknown cells and the inflated non-free footprint are never traversed.
"""
from collections import Counter, deque
from dataclasses import dataclass, replace
import math

import cv2
import numpy as np

from swarm_rescue.solutions.experiment_mapping import FREE, UNKNOWN


@dataclass(frozen=True)
class PlannerParameters:
    robot_radius: float = 17.0  # conservative circumscribed radius of 24 px hull
    safety_margin: float = 7.0
    map_check_period: int = 12
    search_period: int = 240
    retry_period: int = 36
    max_expansions: int = 40000
    min_frontier_cells: int = 3
    max_frontiers: int = 32
    samples_per_frontier: int = 8
    standoff_cells: int = 8
    goal_radius: float = 18.0
    lookahead: float = 64.0
    off_path_distance: float = 56.0
    progress_timeout: int = 150
    progress_distance: float = 20.0
    failure_ttl: int = 180
    cruise_speed: float = 2.5
    # Narrow-passage fallback. The normal inflation is deliberately
    # conservative (hull radius + margin + one grid diagonal); on Map08 it
    # erodes a real ~96 px S-bend between the walls at x=-230 and x=-130 down
    # to zero walkable cells, so the BFS reports the entire unexplored west
    # half as unreachable and the drone idles in a fully mapped pocket. Only
    # when *no* frontier can be reached do we retry with an inflation tied to
    # the physical hull, and only for that one path.
    squeeze_robot_radius: float = 12.0
    squeeze_safety_margin: float = 0.0


@dataclass(frozen=True)
class GridSnapshot:
    state: np.ndarray
    resolution: float
    width: int
    height: int

    @classmethod
    def from_grid(cls, grid):
        state = np.array(grid.state, dtype=np.uint8, copy=True)
        state.setflags(write=False)
        return cls(state, float(grid.p.resolution), grid.width, grid.height)

    def cell(self, position):
        x, y = position
        if not (-self.width / 2 <= x < self.width / 2 and -self.height / 2 < y <= self.height / 2):
            return None
        return (int((self.height / 2 - y) // self.resolution),
                int((x + self.width / 2) // self.resolution))

    def world(self, cell):
        row, col = cell
        r = self.resolution
        return (min((col + .5) * r, (col * r + self.width) / 2) - self.width / 2,
                self.height / 2 - min((row + .5) * r, (row * r + self.height) / 2))


@dataclass(frozen=True)
class Frontier:
    cells: np.ndarray


@dataclass(frozen=True)
class Waypoint:
    position: tuple
    goal: tuple
    speed: float


def frontier_mask(state):
    unknown = (state == UNKNOWN).astype(np.uint8)
    adjacent = cv2.dilate(unknown, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)))
    return (state == FREE) & (adjacent != 0)


def extract_frontiers(state, min_cells=3):
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        frontier_mask(state).astype(np.uint8), connectivity=8)
    result = []
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if area >= min_cells:
            coords = np.argwhere(labels[y:y + height, x:x + width] == label)
            coords += (y, x)
            result.append(Frontier(coords))
    return result


def traversable(snapshot, parameters):
    # Include grid discretization for arbitrary position inside a start cell.
    radius = parameters.robot_radius + parameters.safety_margin + math.sqrt(2) * snapshot.resolution
    n = int(math.ceil(radius / snapshot.resolution))
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1]
    kernel = ((xx * xx + yy * yy) * snapshot.resolution ** 2 <= radius ** 2).astype(np.uint8)
    return cv2.erode((snapshot.state == FREE).astype(np.uint8), kernel,
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def reachable_paths(walkable, start, max_expansions=40000):
    """Uniform-cost shortest paths; None means unsafe start or exhausted budget."""
    h, w = walkable.shape
    if start is None or not (0 <= start[0] < h and 0 <= start[1] < w) or not walkable[start]:
        return None
    pitch = w + 2
    free = np.pad(walkable, 1).ravel().tolist()
    distances = [-1] * len(free)
    parents = [-1] * len(free)
    origin = (start[0] + 1) * pitch + start[1] + 1
    distances[origin] = 0
    queue = deque([origin])
    expanded = 0
    while queue:
        current = queue.popleft()
        expanded += 1
        if expanded > max_expansions:
            return None
        for target in (current - pitch, current + pitch, current - 1, current + 1):
            if free[target] and distances[target] < 0:
                distances[target] = distances[current] + 1
                parents[target] = current
                queue.append(target)
    costs = np.asarray(distances, dtype=np.int32).reshape(h + 2, pitch)[1:-1, 1:-1]
    return costs, parents, pitch, expanded


def reconstruct_path(search, goal):
    costs, parents, pitch, _ = search
    if costs[goal] < 0:
        return ()
    current = (goal[0] + 1) * pitch + goal[1] + 1
    path = []
    while current >= 0:
        row, col = divmod(current, pitch)
        path.append((row - 1, col - 1))
        current = parents[current]
    return tuple(reversed(path))


def line_is_clear(walkable, start, end):
    """Conservative supercover; diagonal contact cannot cut blocked corners."""
    n = max(abs(end[0] - start[0]), abs(end[1] - start[1])) * 2 + 1
    rows = np.rint(np.linspace(start[0], end[0], n)).astype(int)
    cols = np.rint(np.linspace(start[1], end[1], n)).astype(int)
    h, w = walkable.shape
    if np.any((rows < 0) | (rows >= h) | (cols < 0) | (cols >= w)):
        return False
    if not np.all(walkable[rows, cols]):
        return False
    return bool(np.all(walkable[rows[:-1], cols[1:]]) and np.all(walkable[rows[1:], cols[:-1]]))


class FrontierPlanner:
    """Per-agent persistent task. Direction preference is an optional scorer.

    preference(position, candidate_world, heading) returns a bounded score in
    [-1, 1]. It changes ranking only, never occupancy or path safety.
    """
    def __init__(self, identifier, parameters=None, preference=None):
        self.identifier = identifier
        self.p = parameters or PlannerParameters()
        self.preference = preference
        self.snapshot = None
        self.walkable = None
        self.base_walkable = None
        self.squeeze_walkable = None
        self.squeezed = False
        self.path = ()
        self.world_path = np.empty((0, 2))
        self.goal = None
        self.anchor = None
        self.index = 0
        self.status = 'initial'
        self.last_check = -10000
        self.last_search = -10000
        self.next_search = 0
        self.progress_position = None
        self.progress_step = 0
        self.suspended = False
        self.failed = {}
        self.counts = Counter()
        self.last_expansions = 0
        self.external_request = None

    def request_goal(self, position, now, ttl=240):
        """Optional placement/navigation adapter; never alters choose_site().

        Requests have bounded lifetimes and obey the identical known-free path
        constraint. Pass None to relinquish the task. Renewing the same target
        does not trigger another full search.
        """
        if position is None:
            if self.external_request is not None:
                self.external_request = None
                self._clear('request_cancelled', now)
            return
        point = np.asarray(position, dtype=float)
        if point.shape != (2,) or not np.isfinite(point).all() or ttl <= 0:
            raise ValueError('goal must be a finite 2-D point with positive ttl')
        point = tuple(map(float, point))
        previous = self.external_request
        self.external_request = (point, now + ttl)
        if previous is None or previous[0] != point:
            self._clear('external_requested', now)
            self.next_search = now

    def _clear(self, reason, now, failed=False):
        if failed and self.goal is not None:
            self.failed[self.goal] = now + self.p.failure_ttl
        if self.squeezed:
            # The relaxed inflation is a property of one path, never of the
            # planner. The next search starts conservative again.
            self.squeezed = False
            if self.base_walkable is not None:
                self.walkable = self.base_walkable
        self.path, self.goal, self.anchor = (), None, None
        self.world_path = np.empty((0, 2))
        self.index = 0
        self.status = reason
        self.counts[reason] += 1
        self.next_search = min(self.next_search, now + self.p.map_check_period)

    def suspend(self, now):
        self.suspended = True
        self.progress_step = now

    def _refresh(self, grid, now):
        if self.snapshot is not None and now - self.last_check < self.p.map_check_period:
            return False
        self.last_check = now
        if self.snapshot is not None and np.array_equal(grid.state, self.snapshot.state):
            return False
        self.snapshot = GridSnapshot.from_grid(grid)
        self.base_walkable = traversable(self.snapshot, self.p)
        self.squeeze_walkable = traversable(self.snapshot, self._squeeze_parameters())
        self.walkable = self.squeeze_walkable if self.squeezed else self.base_walkable
        self.counts['map_refreshes'] += 1
        return True

    def _squeeze_parameters(self):
        return replace(self.p, robot_radius=self.p.squeeze_robot_radius,
                       safety_margin=self.p.squeeze_safety_margin)

    def _select(self, position, peers, heading, now):
        self.last_search = now
        self.next_search = now + self.p.retry_period
        self.failed = {cell: expiry for cell, expiry in self.failed.items() if now < expiry}
        start = self.snapshot.cell(position)
        search = reachable_paths(self.walkable, start, self.p.max_expansions)
        self.counts['searches'] += 1
        if search is None:
            self.status = 'unsafe_start_or_search_budget'
            self.counts[self.status] += 1
            return
        costs = search[0]
        self.last_expansions = search[3]
        if self.external_request is not None:
            goal = self.snapshot.cell(self.external_request[0])
            if goal is None or not self.walkable[goal] or costs[goal] < 0:
                self.status = 'external_unreachable'
                self.counts[self.status] += 1
                return
            self.goal, self.anchor = goal, None
            self.path = reconstruct_path(search, goal)
            self.world_path = np.asarray([self.snapshot.world(cell) for cell in self.path])
            self.index = 0
            self.progress_position = np.asarray(position).copy()
            self.progress_step = now
            self.status = 'tracking'
            self.counts['goals_selected'] += 1
            return
        all_groups = extract_frontiers(self.snapshot.state, self.p.min_frontier_cells)
        candidates, n_groups = self._candidates(all_groups, search, start, position, peers, heading)
        self.counts['frontier_groups'] += n_groups
        if not candidates and all_groups and self.squeeze_walkable is not None:
            # A conservative inflation can seal a genuine narrow passage. When
            # it leaves the map with visible frontiers but zero reachable ones,
            # retry the *same* BFS with an inflation tied to the physical hull.
            # The relaxed mask is kept only until _clear() ends this path, so
            # ordinary exploration never drives through tight geometry.
            squeezed = reachable_paths(self.squeeze_walkable, start, self.p.max_expansions)
            self.counts['squeeze_searches'] += 1
            if squeezed is not None:
                alternative, n_alt = self._candidates(
                    all_groups, squeezed, start, position, peers, heading)
                if alternative:
                    candidates, search = alternative, squeezed
                    self.counts['squeeze_paths'] += 1
                    self.counts['squeeze_groups'] += n_alt
                    self.squeezed = True
                    self.walkable = self.squeeze_walkable
                    self.last_expansions = squeezed[3]
        if not candidates:
            self.status = 'no_reachable_frontier'
            self.counts[self.status] += 1
            return
        candidates = self._rank_candidates(candidates, search, position, heading, now)
        self.goal = max(candidates, key=lambda cell: (candidates[cell][0], -cell[0], -cell[1]))
        self.anchor = candidates[self.goal][1]
        self.path = reconstruct_path(search, self.goal)
        self.world_path = np.asarray([self.snapshot.world(cell) for cell in self.path])
        self.index = 0
        self.progress_position = np.asarray(position).copy()
        self.progress_step = now
        self.status = 'tracking'
        self.counts['goals_selected'] += 1

    def _candidates(self, groups, search, start, position, peers, heading):
        """Score standoff waypoints beside frontier groups reachable in ``search``.

        ``traversable`` erodes free space by the inflated hull, so the last few
        cells before the unknown are never walkable; ``near_reachable`` dilates
        the BFS-visited set by ``standoff_cells`` to decide which groups are
        worth sampling. Extracting this lets the narrow-passage retry reuse the
        exact same scoring on a second, less conservative BFS.
        """
        costs = search[0]
        near_reachable = cv2.dilate((costs >= 0).astype(np.uint8),
                                   np.ones((2*self.p.standoff_cells+1,)*2, np.uint8))
        groups = [f for f in groups if near_reachable[f.cells[:,0], f.cells[:,1]].any()]
        groups.sort(key=lambda f: float(np.min(np.sum((f.cells - np.asarray(start)) ** 2, axis=1))))
        candidates = {}
        r = self.p.standoff_cells
        for frontier in groups[:self.p.max_frontiers]:
            cells = frontier.cells
            for ix in np.linspace(0, len(cells) - 1, min(len(cells), self.p.samples_per_frontier)).astype(int):
                row, col = map(int, cells[ix])
                top, left = max(0, row - r), max(0, col - r)
                local = costs[top:row + r + 1, left:col + r + 1]
                options = np.argwhere(local >= 0) + (top, left)
                if not len(options):
                    continue
                ds = np.sum((options - (row, col)) ** 2, axis=1)
                goal = tuple(map(int, options[int(np.argmin(ds))]))
                if not line_is_clear(self.snapshot.state == FREE, goal, (row, col)):
                    continue
                world = self.snapshot.world(goal)
                delta = np.asarray(world) - position
                distance = float(np.linalg.norm(delta))
                if distance <= self.p.goal_radius or goal in self.failed:
                    continue
                travel = float(costs[goal]) * self.snapshot.resolution
                direction = math.atan2(delta[1], delta[0])
                score = -travel + 24 * math.log1p(min(100, len(cells)))
                if heading is not None:
                    score += 45 * math.cos(direction - heading)
                for peer in peers:
                    peer_distance = float(np.linalg.norm(np.asarray(peer) - world))
                    if peer_distance < min(180., distance):
                        score -= .6 * (min(180., distance) - peer_distance)
                if self.preference is not None:
                    value = float(self.preference(tuple(position), world, heading))
                    if math.isfinite(value):
                        score += 30 * float(np.clip(value, -1, 1))
                previous = candidates.get(goal)
                if previous is None or score > previous[0]:
                    candidates[goal] = (score, (row, col))
        return candidates, len(groups)

    def _rank_candidates(self, candidates, search, position, heading, now):
        """Optional local ranking seam; default preserves every original score."""
        return candidates

    def update(self, grid, obs, now, peers=(), heading=None):
        if any(getattr(obs, name) is None for name in ('position', 'heading', 'velocity', 'lidar')):
            self.suspend(now)
            self.status = 'sensor_missing'
            return None
        if not np.isfinite(obs.position).all() or not np.isfinite(obs.lidar).any():
            self.suspend(now)
            self.status = 'sensor_invalid'
            return None
        position = np.asarray(obs.position)
        if self.external_request is not None and now >= self.external_request[1]:
            self.external_request = None
            self._clear('request_expired', now)
        if self.path:
            tail = self.world_path[self.index:self.index + 24]
            self.index += int(np.argmin(np.sum((tail-position)**2, axis=1)))
        if self.suspended:
            self.progress_position = position.copy()
            self.progress_step = now
            self.suspended = False
        changed = self._refresh(grid, now)
        start = self.snapshot.cell(position)
        if self.path:
            if np.linalg.norm(position - self.snapshot.world(self.goal)) <= self.p.goal_radius:
                self._clear('goal_reached', now)
                self.external_request = None
            elif changed and not all(self.walkable[cell] for cell in self.path[self.index:]):
                self._clear('path_blocked', now, failed=True)
            elif changed and self.anchor is not None:
                row, col = self.anchor
                r = self.p.standoff_cells
                near = frontier_mask(self.snapshot.state)[max(0, row-r):row+r+1, max(0, col-r):col+r+1]
                if not near.any():
                    self._clear('goal_observed', now)
        if self.path:
            if np.linalg.norm(position - self.progress_position) >= self.p.progress_distance:
                self.progress_position = position.copy()
                self.progress_step = now
            elif now - self.progress_step >= self.p.progress_timeout:
                self._clear('no_progress', now, failed=True)
            if (self.path and self.external_request is None
                    and now - self.last_search >= self.p.search_period and changed):
                # A bounded refresh keeps far-away tasks from outliving map discoveries.
                self._clear('map_reconsidered', now)
        if not self.path and now >= self.next_search:
            self._select(position, peers, heading, now)
        if not self.path or start is None or not self.walkable[start]:
            return None
        if np.linalg.norm(position - self.snapshot.world(self.path[self.index])) > self.p.off_path_distance:
            self._clear('off_path', now)
            return None
        chosen = None
        candidates = []
        for cell in self.path[self.index:self.index + int(self.p.lookahead / self.snapshot.resolution) + 2]:
            if np.linalg.norm(position - self.snapshot.world(cell)) > self.p.lookahead:
                break
            candidates.append(cell)
        # Usually one LOS check suffices; check shorter segments only at bends.
        for cell in reversed(candidates):
            if line_is_clear(self.walkable, start, cell):
                chosen = cell
                break
        if chosen is None:
            self._clear('tracking_segment_blocked', now)
            return None
        distance = float(np.linalg.norm(position - self.snapshot.world(chosen)))
        if distance < 5 and chosen != self.goal and self.index + 1 < len(self.path):
            next_cell = self.path[self.index + 1]
            if line_is_clear(self.walkable, start, next_cell):
                chosen = next_cell
        self.status = 'tracking'
        return Waypoint(self.snapshot.world(chosen), self.snapshot.world(self.goal), self.p.cruise_speed)

    def diagnostics(self):
        return dict(status=self.status, goal=self.goal, remaining_cells=max(0, len(self.path)-self.index),
                    expansions=self.last_expansions, squeezed=bool(self.squeezed),
                    counters=dict(self.counts))
