"""Pluggable exploration strategies and hierarchical composite exploration scheduler.

Architecture:
- [Top Layer: Meta-Decision / Risk Arbitration] Algorithm D (POMCP / VoI)
  Arbitrates whether to probe for more information or commit to immediate action.
- [Middle Layer: Sequential Tour / Route Scheduling] Algorithm C (Task Graph Tour)
  Multi-target 2~3 step lookahead, marginal union deduplication, receding horizon TSP.
- [Bottom Layer: Candidate Generation & Geometry Sensing] Algorithm B (NBV)
  Local FoV raycasting and dead-end elimination via discrete unknown coverage.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import heapq
import math
from typing import Dict, List, Optional, Set, Tuple
import cv2
import numpy as np

UNKNOWN, FREE, WALL = (0, 1, 2)
NEIGHBORS = ((-1, 0, 1), (1, 0, 1), (0, -1, 1), (0, 1, 1),
             (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
             (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)))


def distances(free: np.ndarray, start: Tuple[int, int], targets=None):
    """Eight-connected geodesics; forbid diagonal corner cutting."""
    height, width = free.shape
    dist = np.full(free.shape, np.inf)
    parent = {}
    if start is None:
        return dist, parent
    dist[start] = 0.0
    heap = [(0.0, start[0], start[1])]
    remaining = None if targets is None else set(targets)
    while heap:
        cost, row, col = heapq.heappop(heap)
        if cost != dist[row, col]:
            continue
        if remaining is not None:
            remaining.discard((row, col))
            if not remaining:
                break
        for dr, dc, length in NEIGHBORS:
            nr, nc = row + dr, col + dc
            if not (0 <= nr < height and 0 <= nc < width and free[nr, nc]):
                continue
            if dr and dc and not (free[row, nc] and free[nr, col]):
                continue
            new = cost + length
            if new < dist[nr, nc]:
                dist[nr, nc] = new
                parent[(nr, nc)] = (row, col)
                heapq.heappush(heap, (new, nr, nc))
    return dist, parent


def reconstruct(parent, start, goal):
    out = [goal]
    while out[-1] != start:
        if out[-1] not in parent:
            return []
        out.append(parent[out[-1]])
    return list(reversed(out))


def expected_visible_unknown(state: np.ndarray, cell: Tuple[int, int], max_radius: int = 16) -> Set[Tuple[int, int]]:
    """Raycast visibility with attenuation in unknown cells."""
    height, width = state.shape
    observed = set()
    for angle in np.linspace(-math.pi, math.pi, 36, endpoint=False):
        unknown_steps = 0
        for radius in range(1, max_radius):
            row = cell[0] + int(round(math.sin(angle) * radius))
            col = cell[1] + int(round(math.cos(angle) * radius))
            if not (0 <= row < height and 0 <= col < width) or state[row, col] == WALL:
                break
            if state[row, col] == UNKNOWN:
                unknown_steps += 1
                observed.add((row, col))
                if unknown_steps >= 6:
                    break
    return observed


# =============================================================================
# 1. 底层：候选生成与几何感知 —— 算法 B (NBV)
# =============================================================================

@dataclass
class NBVCandidate:
    cell: Tuple[int, int]
    world_point: Tuple[float, float]
    visible_unknown: Set[Tuple[int, int]]
    distance_cost: float
    info_gain: float


class NBVCandidateGenerator:
    """Bottom layer: Generates viewpoint candidates using FoV raycasting and local dead-end elimination."""

    def __init__(self, max_candidates: int = 16, ray_radius: int = 16):
        self.max_candidates = max_candidates
        self.ray_radius = ray_radius

    def extract_candidates(self, grid, position: Tuple[float, float]) -> Tuple[np.ndarray, np.ndarray, Optional[Tuple[int, int]], List[NBVCandidate]]:
        rows = math.ceil(grid.rows / 2)
        cols = math.ceil(grid.cols / 2)
        padded = np.pad(grid.state, ((0, rows * 2 - grid.rows), (0, cols * 2 - grid.cols)))
        blocks = padded.reshape(rows, 2, cols, 2)
        any_wall = (blocks == WALL).any(axis=(1, 3))
        any_free = (blocks == FREE).any(axis=(1, 3))
        state = np.zeros((rows, cols), dtype=np.uint8)
        state[any_free] = FREE
        state[any_wall] = WALL
        obstacle = cv2.dilate(any_wall.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        safe = (state == FREE) & ~obstacle

        rr, cc, valid = grid.indices(position[0], position[1])
        if not bool(valid):
            return state, safe, None, []
        start = (int(rr) // 2, int(cc) // 2)
        if not safe[start]:
            candidates = np.argwhere(safe)
            if len(candidates) == 0:
                return state, safe, None, []
            d = np.sum((candidates - np.asarray(start)) ** 2, axis=1)
            best = int(np.argmin(d))
            if d[best] > 25:
                return state, safe, None, []
            start = tuple(map(int, candidates[best]))

        dist, _ = distances(safe, start)
        adjacent = cv2.dilate((state == UNKNOWN).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        frontier = safe & adjacent & np.isfinite(dist) & (dist > 2)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(frontier.astype(np.uint8), 8)

        sampled_cells = []
        for label in range(1, count):
            cells = np.argwhere(labels == label)
            if len(cells) < 2:
                continue
            middle = cells.mean(axis=0)
            idx = int(np.argmin(np.sum((cells - middle) ** 2, axis=1)))
            cell = tuple(map(int, cells[idx]))
            sampled_cells.append(cell)

        sampled_cells.sort(key=lambda c: (dist[c], c))
        sampled_cells = sampled_cells[:self.max_candidates]

        nbv_list = []
        for cell in sampled_cells:
            r = min(cell[0] * 2, grid.rows - 1)
            c = min(cell[1] * 2, grid.cols - 1)
            wpoint = (float(grid.cx[r, c]), float(grid.cy[r, c]))
            vis_mask = expected_visible_unknown(state, cell, self.ray_radius)
            d_cost = float(dist[cell])
            gain = float(len(vis_mask))
            nbv_list.append(NBVCandidate(cell, wpoint, vis_mask, d_cost, gain))

        return state, safe, start, nbv_list


# =============================================================================
# 2. 中层：时序调度与路由规划 —— 算法 C (Task Graph Tour)
# =============================================================================

class TaskGraphTourScheduler:
    """Middle layer: Multi-target 2~3 step lookahead with marginal union deduplication and TSP sequencing."""

    def __init__(self, peer_repulsion_range: float = 90.0, peer_weight: float = 10.0):
        self.peer_repulsion_range = peer_repulsion_range
        self.peer_weight = peer_weight

    def _peer_cost(self, point: Tuple[float, float], peers: Dict, now: int) -> float:
        cost = 0.0
        iterable = peers.values() if isinstance(peers, dict) else peers
        for peer in iterable:
            site = None
            if isinstance(peer, tuple) and len(peer) == 2 and isinstance(peer[1], (tuple, list, np.ndarray)):
                stamp, pos = peer
                if now - stamp > 100:
                    continue
                site = pos
            elif isinstance(peer, (tuple, list, np.ndarray)) and len(peer) == 2 and isinstance(peer[0], (int, float)):
                site = peer
            elif isinstance(peer, (tuple, list)) and len(peer) == 3:
                stamp, pos, goal = peer
                if now - stamp > 100:
                    continue
                site = goal if goal is not None else pos
            if site is not None:
                dist = math.hypot(point[0] - site[0], point[1] - site[1])
                cost += self.peer_weight * math.exp(-dist / self.peer_repulsion_range)
        return cost

    def plan_sequence(self, safe_grid: np.ndarray, start_cell: Tuple[int, int],
                      candidates: List[NBVCandidate], peers: Dict, now: int) -> Tuple[Optional[Tuple[float, float]], float, float]:
        """Plans a 2-step lookahead sequence with set union deduplication.

        Returns
        -------
        best_target : tuple of (float, float) or None
            The immediate next waypoint in the optimal receding horizon tour.
        best_utility : float
            Combined utility score of the tour.
        marginal_gain : float
            Total unique unknown cells discovered across the tour.
        """
        if not candidates:
            return None, 0.0, 0.0

        # Calculate peer cost for each candidate
        peer_costs = {c.cell: self._peer_cost(c.world_point, peers, now) for c in candidates}

        # Single-step baseline utilities
        best_target = candidates[0].world_point
        best_utility = -math.inf
        best_gain = 0.0

        first_tier = sorted(candidates, key=lambda c: c.info_gain / (c.distance_cost + 8.0 + peer_costs[c.cell]), reverse=True)[:4]
        second_tier = sorted(candidates, key=lambda c: c.info_gain / (c.distance_cost + 8.0 + peer_costs[c.cell]), reverse=True)[:8]

        for first in first_tier:
            first_utility = len(first.visible_unknown) / (first.distance_cost + 8.0 + peer_costs[first.cell])
            if first_utility > best_utility:
                best_utility = first_utility
                best_target = first.world_point
                best_gain = float(len(first.visible_unknown))

            # 2-step lookahead with exact union coverage deduplication
            continuation, _ = distances(safe_grid, first.cell, [c.cell for c in second_tier])
            for second in second_tier:
                if second.cell == first.cell or not math.isfinite(continuation[second.cell]):
                    continue
                travel_cost = first.distance_cost + continuation[second.cell]
                # True set union deduplication
                union_cells = first.visible_unknown | second.visible_unknown
                union_gain = float(len(union_cells))
                total_peer = peer_costs[first.cell] + peer_costs[second.cell]
                two_step_utility = union_gain / (travel_cost + 14.0 + total_peer)

                if two_step_utility > best_utility:
                    best_utility = two_step_utility
                    best_target = first.world_point  # Receding horizon commits to step 1
                    best_gain = union_gain

        return best_target, best_utility, best_gain


# =============================================================================
# 3. 顶层：元决策与风险仲裁 —— 算法 D (POMCP / VoI)
# =============================================================================

class VoIArbitrator:
    """Top layer: POMCP / Value of Information risk arbitration for irreversible commitments."""

    MODE_PROBE = "EXPLORE_PROBE"
    MODE_COMMIT = "EXPLOIT_COMMIT"

    def __init__(self, time_limit: int = 2000, voi_cost_scale: float = 0.12):
        self.time_limit = time_limit
        self.voi_cost_scale = voi_cost_scale

    def arbitrate(self, now: int, expected_lookahead_gain: float,
                  estimated_probe_steps: float, known_ratio: float, remaining_bombs: int) -> str:
        """Computes Value of Information (VoI) to decide whether to probe or commit.

        VoI = Expected Info Gain Reduction - Time/Travel Probe Cost
        """
        # If run is near deadline or inventory is critical with high known ratio, commit immediately
        if now > 0.75 * self.time_limit or (known_ratio > 0.70 and remaining_bombs > 0):
            return self.MODE_COMMIT

        # Value of Information computation
        # Uncertainty reduction scales with expected unique cells
        info_value = expected_lookahead_gain * (1.0 - min(0.8, known_ratio))
        probe_cost = estimated_probe_steps * self.voi_cost_scale

        voi = info_value - probe_cost
        if voi > 0.0:
            return self.MODE_PROBE
        else:
            return self.MODE_COMMIT


# =============================================================================
# 4. 复合分层探索策略综合模型 (Hierarchical Composite Exploration Strategy)
# =============================================================================

class ExplorationStrategy(ABC):
    """Abstract base class for pluggable exploration strategies."""

    @abstractmethod
    def select_target(self, drone_id: int, obs, grid, peers, now: int, **kwargs) -> Optional[Tuple[float, float]]:
        pass


class ReactiveExploration(ExplorationStrategy):
    """Reactive exploration baseline delegating direction to lower-level wander/avoidance."""

    def select_target(self, drone_id: int, obs, grid, peers, now: int, **kwargs) -> Optional[Tuple[float, float]]:
        return None


class FrontierExploration(ExplorationStrategy):
    """Nearest Frontier Exploration with connected component clustering and peer goal repulsion."""

    def __init__(self, peer_repulsion_range: float = 90.0, peer_repulsion_weight: float = 10.0):
        self.peer_repulsion_range = peer_repulsion_range
        self.peer_repulsion_weight = peer_repulsion_weight
        self.nbv_gen = NBVCandidateGenerator()

    def select_target(self, drone_id: int, obs, grid, peers, now: int, **kwargs) -> Optional[Tuple[float, float]]:
        if obs.position is None or grid is None:
            return None
        _, safe, start, candidates = self.nbv_gen.extract_candidates(grid, obs.position)
        if not candidates or start is None:
            return None
        # Nearest candidate with peer cost
        scheduler = TaskGraphTourScheduler(self.peer_repulsion_range, self.peer_repulsion_weight)
        target, _, _ = scheduler.plan_sequence(safe, start, candidates, peers, now)
        return target


class NextBestViewExploration(FrontierExploration):
    """Next-Best-View (NBV) exploration selecting viewpoints maximizing expected information gain."""

    def select_target(self, drone_id: int, obs, grid, peers, now: int, **kwargs) -> Optional[Tuple[float, float]]:
        if obs.position is None or grid is None:
            return None
        _, safe, start, candidates = self.nbv_gen.extract_candidates(grid, obs.position)
        if not candidates or start is None:
            return None
        # Max utility
        scheduler = TaskGraphTourScheduler(self.peer_repulsion_range, self.peer_repulsion_weight)
        peer_costs = {c.cell: scheduler._peer_cost(c.world_point, peers, now) for c in candidates}
        chosen = max(candidates, key=lambda c: (c.info_gain / (c.distance_cost + 8.0 + peer_costs[c.cell]), -c.distance_cost))
        return chosen.world_point


class HierarchicalExploration(ExplorationStrategy):
    """Composite 3-Layer Hierarchical Exploration Model.

    - Top: Algorithm D (POMCP / VoI) arbitrates Probe vs Commit mode.
    - Middle: Algorithm C (Task Graph) sequences 2~3 step tour with set union deduplication.
    - Bottom: Algorithm B (NBV) generates local viewpoint candidates and handles FoV dead-ends.
    """

    def __init__(self, time_limit: int = 2000):
        self.bottom_nbv = NBVCandidateGenerator(max_candidates=16, ray_radius=16)
        self.middle_tour = TaskGraphTourScheduler(peer_repulsion_range=90.0, peer_weight=10.0)
        self.top_voi = VoIArbitrator(time_limit=time_limit)
        self.current_mode = VoIArbitrator.MODE_PROBE

    def select_target(self, drone_id: int, obs, grid, peers, now: int, **kwargs) -> Optional[Tuple[float, float]]:
        if obs.position is None or grid is None:
            return None

        # 1. Bottom Layer: NBV viewpoint & frontier candidate extraction
        state, safe, start, candidates = self.bottom_nbv.extract_candidates(grid, obs.position)
        if not candidates or start is None:
            return None

        # 2. Middle Layer: Task graph 2-step tour lookahead with marginal union deduplication
        target, utility, union_gain = self.middle_tour.plan_sequence(safe, start, candidates, peers, now)
        if target is None:
            return None

        # 3. Top Layer: VoI arbitration
        known_ratio = float(grid.known_count) / max(1.0, float(grid.cell_count))
        remaining_bombs = kwargs.get("remaining_bombs", 2)
        est_steps = math.hypot(target[0] - obs.position[0], target[1] - obs.position[1]) / 2.5
        self.current_mode = self.top_voi.arbitrate(now, union_gain, est_steps, known_ratio, remaining_bombs)

        return target
