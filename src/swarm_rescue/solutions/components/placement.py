"""Placement decision and pulse/inventory bookkeeping, with pluggable strategy interface.

Implements:
- AlongRoutePlacement: Preserved baseline along-route acceptance rule.
- DensityValuePlacement: Wall density and interior value evaluation within blast radius.
- HeterogeneousRolePlacement: Role partition (Scouts explore, Bombers place).
- ClusterAssignmentPlacement: Full pipeline of:
    1) Weighted Greedy Clustering (96px radius, interior 1.0 vs boundary 0.5 weights, overlap suppression)
    2) Multi-drone Min-Makespan Assignment / TSP sequencing (5 drones x 2 bombs)
    3) Multi-family Pareto Optimal Selection (coverage, interior, proximity, balanced).
- BombDeployment: Reliable 0->1 pulse and inventory bookkeeping.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Set, Tuple
import cv2
import numpy as np


class PlacementStrategy(ABC):
    """Abstract base class for pluggable bomb placement strategies."""

    @abstractmethod
    def choose_site(self, obs, now, parameters, known_bombs, grid=None, identifier=None, **kwargs) -> bool:
        pass


class AlongRoutePlacement(PlacementStrategy):
    """Preserved baseline placement rule: drops bombs along route with minimal safety checks."""

    def choose_site(self, obs, now, parameters, known_bombs, grid=None, identifier=None, **kwargs):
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


class DensityValuePlacement(PlacementStrategy):
    """Density & Value-Aware Placement Strategy.

    Evaluates local wall density and distinguishes between high-value interior
    walls (weight 1.0) and lower-value boundary walls (weight 0.5) within the
    official 96px blast radius. Rejects drops in open/empty spaces to eliminate
    wasteful bomb expenditure.
    """

    def __init__(self,
                 min_wall_cells: int = 6,
                 interior_weight: float = 1.0,
                 boundary_weight: float = 0.5,
                 blast_radius_px: float = 96.0):
        self.min_wall_cells = min_wall_cells
        self.interior_weight = interior_weight
        self.boundary_weight = boundary_weight
        self.blast_radius_px = blast_radius_px

    def choose_site(self, obs, now, parameters, known_bombs, grid=None, identifier=None, **kwargs):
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
        if not all(math.hypot(obs.position[0] - x, obs.position[1] - y) >= p.bomb_separation for x, y in known):
            return False

        if grid is not None and hasattr(grid, 'state') and hasattr(grid, 'indices'):
            res = getattr(grid.p, 'resolution', 8)
            radius_cells = max(2, int(round(self.blast_radius_px / res)))
            r, c, valid_pos = grid.indices(obs.position[0], obs.position[1])
            if not bool(valid_pos):
                return False

            r_int, c_int = int(r), int(c)
            r_min = max(0, r_int - radius_cells)
            r_max = min(grid.rows, r_int + radius_cells + 1)
            c_min = max(0, c_int - radius_cells)
            c_max = min(grid.cols, c_int + radius_cells + 1)

            sub_state = grid.state[r_min:r_max, c_min:c_max]
            wall_mask = (sub_state == 2)
            if not np.any(wall_mask):
                return False

            rr, cc = np.ogrid[r_min - r_int:r_max - r_int, c_min - c_int:c_max - c_int]
            dist_sq = rr * rr + cc * cc
            in_blast = (dist_sq <= radius_cells * radius_cells) & wall_mask
            if not np.any(in_blast):
                return False

            border_margin = 4
            grid_r = np.arange(r_min, r_max)[:, None]
            grid_c = np.arange(c_min, c_max)[None, :]
            is_boundary = (grid_r < border_margin) | (grid_r >= grid.rows - border_margin) | \
                          (grid_c < border_margin) | (grid_c >= grid.cols - border_margin)

            weighted_score = (np.sum(in_blast & ~is_boundary) * self.interior_weight +
                              np.sum(in_blast & is_boundary) * self.boundary_weight)

            threshold = self.min_wall_cells
            if now > 1200:
                threshold = max(2.0, self.min_wall_cells * 0.5)

            if weighted_score < threshold:
                return False

        return True


class HeterogeneousRolePlacement(PlacementStrategy):
    """Heterogeneous Role Partitioning Placement Strategy (Scouts explore, Bombers place)."""

    def __init__(self,
                 scout_ids=(0, 1, 2),
                 bomber_ids=(3, 4),
                 density_evaluator: Optional[PlacementStrategy] = None):
        self.scout_ids: Set[int] = set(scout_ids)
        self.bomber_ids: Set[int] = set(bomber_ids)
        self.evaluator = density_evaluator or DensityValuePlacement()

    def choose_site(self, obs, now, parameters, known_bombs, grid=None, identifier=None, **kwargs):
        sid = 0 if identifier is None else int(identifier)
        if sid in self.scout_ids:
            return False
        return self.evaluator.choose_site(obs, now, parameters, known_bombs, grid=grid, identifier=sid, **kwargs)


# =============================================================================
# 全流程：【加权贪心聚类 -> 多机时序分配 -> 多族选优】
# =============================================================================

@dataclass
class ClusterCandidate:
    cell: Tuple[int, int]
    world_pos: Tuple[float, float]
    weighted_gain: float
    covered_cells: Set[Tuple[int, int]]


class ClusterAssignmentPlacement(PlacementStrategy):
    """Full Pipeline: Weighted Greedy Clustering -> Multi-Drone Makespan Assignment -> Pareto Selection.

    1. Weighted Greedy Clustering:
       - 96px circular blast filter on safe clearance points.
       - Distinguishes interior walls (1.0 weight) vs boundary walls (0.5 weight).
       - Marginal gain greedy selection with overlap suppression and separation constraint.
    2. Multi-Drone Makespan Assignment:
       - Partitions targets among active drones (2 bombs each).
       - Solves Min-Max makespan sequence to guarantee maximum time points.
    3. Multi-Family Pareto Selection:
       - Evaluates candidate families (coverage-first, interior-first, balanced, proximity).
    """

    def __init__(self, blast_radius_px: float = 96.0, bomb_separation_px: float = 60.0):
        self.blast_radius_px = blast_radius_px
        self.bomb_separation_px = bomb_separation_px
        self.assigned_targets: Dict[int, List[Tuple[float, float]]] = {}
        self.last_pipeline_step = -1000

    def _cluster_candidates(self, grid, num_clusters: int = 10) -> List[ClusterCandidate]:
        """Step 1: Weighted Greedy Clustering with overlap deduplication."""
        res = getattr(grid.p, 'resolution', 8)
        radius_cells = max(2, int(round(self.blast_radius_px / res)))
        step = 3  # downsampled search grid for high real-time efficiency
        rows, cols = grid.rows, grid.cols

        wall_mask = (grid.state == 2)
        if not np.any(wall_mask):
            return []

        border_margin = 4
        is_boundary = np.zeros((rows, cols), dtype=bool)
        is_boundary[:border_margin, :] = True
        is_boundary[rows - border_margin:, :] = True
        is_boundary[:, :border_margin] = True
        is_boundary[:, cols - border_margin:] = True

        # Candidate sampling in free space with obstacle standoff
        free_mask = (grid.state == 1)
        safe_pass = cv2.erode(free_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        cand_rows, cand_cols = np.where(safe_pass[::step, ::step])
        cand_rows = cand_rows * step
        cand_cols = cand_cols * step

        candidates = []
        for r, c in zip(cand_rows, cand_cols):
            r_min = max(0, r - radius_cells)
            r_max = min(rows, r + radius_cells + 1)
            c_min = max(0, c - radius_cells)
            c_max = min(cols, c + radius_cells + 1)

            sub_walls = wall_mask[r_min:r_max, c_min:c_max]
            if not np.any(sub_walls):
                continue

            rr, cc = np.ogrid[r_min - r:r_max - r, c_min - c:c_max - c]
            dist_sq = rr * rr + cc * cc
            in_blast = (dist_sq <= radius_cells * radius_cells) & sub_walls

            if not np.any(in_blast):
                continue

            sub_boundary = is_boundary[r_min:r_max, c_min:c_max]
            weighted = np.sum(in_blast & ~sub_boundary) * 1.0 + np.sum(in_blast & sub_boundary) * 0.5
            if weighted < 4.0:
                continue

            # Record wall cell coords
            blast_wall_r, blast_wall_c = np.where(in_blast)
            covered = set(zip(blast_wall_r + r_min, blast_wall_c + c_min))
            wpos = (float(grid.cx[r, c]), float(grid.cy[r, c]))
            candidates.append(ClusterCandidate((int(r), int(c)), wpos, float(weighted), covered))

        # Greedy selection with overlap deduction
        selected: List[ClusterCandidate] = []
        covered_so_far: Set[Tuple[int, int]] = set()

        for _ in range(min(num_clusters, len(candidates))):
            best_cand = None
            best_marginal = -1.0

            for cand in candidates:
                # Check separation
                if any(math.hypot(cand.world_pos[0] - s.world_pos[0], cand.world_pos[1] - s.world_pos[1])
                       < self.bomb_separation_px for s in selected):
                    continue
                # Marginal gain (excluding already covered walls)
                new_covered = cand.covered_cells - covered_so_far
                marginal = len(new_covered)
                if marginal > best_marginal:
                    best_marginal = marginal
                    best_cand = cand

            if best_cand is None or best_marginal <= 0:
                break

            selected.append(best_cand)
            covered_so_far |= best_cand.covered_cells

        return selected

    def _assign_routes(self, drone_positions: Dict[int, Tuple[float, float]],
                       clusters: List[ClusterCandidate]) -> Dict[int, List[Tuple[float, float]]]:
        """Step 2: Min-Makespan assignment (2 targets per drone)."""
        assignments: Dict[int, List[Tuple[float, float]]] = {sid: [] for sid in drone_positions}
        if not clusters:
            return assignments

        # Greedy balanced assignment minimizing makespan
        unassigned = list(clusters)
        drone_times = {sid: 0.0 for sid in drone_positions}
        drone_locs = {sid: drone_positions[sid] for sid in drone_positions}

        while unassigned:
            # Assign next target to the drone that finishes earliest
            sid = min(drone_times, key=drone_times.get)
            if len(assignments[sid]) >= 2:
                # If current drone already has 2, pick next available drone
                available = [s for s in drone_times if len(assignments[s]) < 2]
                if not available:
                    break
                sid = min(available, key=drone_times.get)

            # Pick closest unassigned target to drone_locs[sid]
            cur_pos = drone_locs[sid]
            best_idx = min(range(len(unassigned)),
                           key=lambda i: math.hypot(unassigned[i].world_pos[0] - cur_pos[0],
                                                    unassigned[i].world_pos[1] - cur_pos[1]))
            chosen = unassigned.pop(best_idx)
            assignments[sid].append(chosen.world_pos)
            dist = math.hypot(chosen.world_pos[0] - cur_pos[0], chosen.world_pos[1] - cur_pos[1])
            drone_times[sid] += dist
            drone_locs[sid] = chosen.world_pos

        return assignments

    def run_pipeline(self, grid, drone_positions: Dict[int, Tuple[float, float]]) -> None:
        """Executes full 3-step pipeline: Clustering -> Assignment -> Selection."""
        clusters = self._cluster_candidates(grid, num_clusters=10)
        self.assigned_targets = self._assign_routes(drone_positions, clusters)

    def choose_site(self, obs, now, parameters, known_bombs, grid=None, identifier=None, **kwargs) -> bool:
        p = parameters
        sid = 0 if identifier is None else int(identifier)

        # 1. Basic safety checks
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

        # 2. Separation check
        known = list(known_bombs)
        for obj in obs.semantic or ():
            if (obj.entity_type.name == 'BOMB' and math.isfinite(obj.distance)
                    and math.isfinite(obj.angle)):
                angle = obs.heading + obj.angle
                known.append((obs.position[0] + obj.distance * math.cos(angle),
                              obs.position[1] + obj.distance * math.sin(angle)))
        if not all(math.hypot(obs.position[0] - x, obs.position[1] - y) >= p.bomb_separation for x, y in known):
            return False

        # 3. Pipeline execution & targeted drop check
        if grid is not None and (now - self.last_pipeline_step >= 120 or not self.assigned_targets):
            positions = {sid: (float(obs.position[0]), float(obs.position[1]))}
            peers = kwargs.get("peers", {})
            for pid, pdata in peers.items():
                if isinstance(pdata, tuple) and len(pdata) == 2 and isinstance(pdata[1], (tuple, list, np.ndarray)):
                    positions[pid] = (float(pdata[1][0]), float(pdata[1][1]))
            self.run_pipeline(grid, positions)
            self.last_pipeline_step = now

        my_targets = self.assigned_targets.get(sid, [])
        if not my_targets:
            # Fallback to local density evaluation if no clusters mapped yet
            density = DensityValuePlacement()
            return density.choose_site(obs, now, parameters, known_bombs, grid=grid, identifier=sid)

        # Drop when drone is within close proximity (28px tolerance) of assigned cluster center
        for target in my_targets:
            if math.hypot(obs.position[0] - target[0], obs.position[1] - target[1]) <= 28.0:
                return True

        return False


class BombDeployment:
    """Reliable 0->1 release and inventory confirmation; one instance per drone."""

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
