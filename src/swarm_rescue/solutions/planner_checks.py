"""Executable navigation contracts; synthetic maps use no simulator truth API."""
from dataclasses import replace
import heapq
import math
from types import SimpleNamespace
import unittest

import numpy as np

from swarm_rescue.solutions.components.frontier_planner import (
    FrontierPlanner, GridSnapshot, PlannerParameters, extract_frontiers,
    frontier_mask, line_is_clear, reachable_paths, reconstruct_path, traversable,
    Waypoint,
)
from swarm_rescue.solutions.components.path_navigation import PathMotionAdapter, WaypointMotion, PathTeamBehavior
from swarm_rescue.solutions.experiment_mapping import ExplorationMap, FREE, UNKNOWN, WALL
from swarm_rescue.solutions.experiment_motion import Measurements, Motion
from swarm_rescue.solutions.team_parameters import DEFAULTS


def grid_for(state):
    h, w = state.shape
    grid = ExplorationMap((w * 8, h * 8), DEFAULTS)
    grid.state[:] = state
    return grid


def observation(grid, cell):
    snap = GridSnapshot.from_grid(grid)
    return Measurements(np.array(snap.world(cell)), 0., np.zeros(2), np.zeros(2),
                        np.full(181, 300.), [])


def astar_reference(mask, start, goal):
    """Independent goal-directed reference for BFS distance comparisons."""
    queue = [(0, 0, start)]
    best = {start: 0}
    while queue:
        _, cost, cell = heapq.heappop(queue)
        if cost != best[cell]:
            continue
        if cell == goal:
            return cost
        row, col = cell
        for nxt in ((row-1, col), (row+1, col), (row, col-1), (row, col+1)):
            if not (0 <= nxt[0] < mask.shape[0] and 0 <= nxt[1] < mask.shape[1]) or not mask[nxt]:
                continue
            candidate = cost + 1
            if candidate < best.get(nxt, math.inf):
                best[nxt] = candidate
                distance = abs(goal[0]-nxt[0]) + abs(goal[1]-nxt[1])
                heapq.heappush(queue, (candidate+distance, candidate, nxt))
    return None


class Checks(unittest.TestCase):
    def assert_path(self, mask, search, goal):
        path = reconstruct_path(search, goal)
        self.assertTrue(path)
        self.assertEqual(len(path)-1, search[0][goal])
        for i, cell in enumerate(path):
            self.assertTrue(mask[cell])
            if i:
                self.assertEqual(sum(abs(a-b) for a,b in zip(cell, path[i-1])), 1)
        return path

    def test_frontiers_are_free_adjacent_to_unknown_and_grouped(self):
        state = np.zeros((30, 40), np.uint8)
        state[5:25, 5:35] = FREE
        state[10:20, 19:22] = WALL
        mask = frontier_mask(state)
        self.assertFalse(np.any(mask & (state != FREE)))
        groups = extract_frontiers(state, 3)
        self.assertEqual(len(groups), 1)
        self.assertGreater(len(groups[0].cells), 80)
        self.assertFalse(mask[12, 18])  # a wall boundary is not a frontier

    def test_open_space_has_reachable_standoff_goals(self):
        state = np.zeros((60, 80), np.uint8)
        state[5:55, 5:75] = FREE
        grid = grid_for(state)
        obs = observation(grid, (30, 40))
        planner = FrontierPlanner(0)
        before = grid.state.copy()
        waypoint = planner.update(grid, obs, 12, heading=0.)
        self.assertIsNotNone(waypoint)
        self.assertTrue(planner.walkable[planner.goal])
        self.assertTrue(all(state[cell] == FREE for cell in planner.path))
        np.testing.assert_array_equal(grid.state, before)
        self.assertTrue(line_is_clear(planner.walkable, planner.snapshot.cell(obs.position),
                                      planner.snapshot.cell(waypoint.position)))

    def test_clearance_inflates_walls_unknown_and_map_bounds(self):
        state = np.full((60, 80), FREE, np.uint8)
        state[:, 40] = WALL
        state[:5] = UNKNOWN
        snap = GridSnapshot.from_grid(grid_for(state))
        p = PlannerParameters()
        mask = traversable(snap, p)
        self.assertFalse(mask[30, 39])
        self.assertFalse(mask[5, 20])
        self.assertFalse(mask[0, 20])
        for row, col in np.argwhere(mask):
            self.assertGreater(abs(col-40)*8, p.robot_radius+p.safety_margin)
        self.assertIsNone(reachable_paths(mask, (30, 39)))

    def test_complex_corridor_dead_end_ring_and_unreachable(self):
        for name in ('corridor', 'dead_end', 'ring', 'unreachable'):
            with self.subTest(name=name):
                state = np.full((90, 100), WALL, np.uint8)
                state[10:25, 10:90] = FREE
                state[10:80, 75:90] = FREE
                state[65:80, 10:90] = FREE
                if name == 'ring':
                    state[10:80, 10:25] = FREE
                if name == 'dead_end':
                    state[35:50, 50:90] = FREE
                if name == 'unreachable':
                    state[40:55, 75:90] = WALL
                mask = traversable(GridSnapshot.from_grid(grid_for(state)), PlannerParameters())
                start, goal = (17, 18), (72, 18)
                result = reachable_paths(mask, start)
                self.assertIsNotNone(result)
                expected = astar_reference(mask, start, goal)
                if name == 'unreachable':
                    self.assertIsNone(expected)
                    self.assertEqual(result[0][goal], -1)
                    self.assertFalse(reconstruct_path(result, goal))
                else:
                    path = self.assert_path(mask, result, goal)
                    self.assertEqual(len(path)-1, expected)

    def test_unknown_is_not_a_shortcut_and_diagonal_cannot_cut_corner(self):
        mask = np.zeros((10, 10), bool)
        mask[2, 2] = mask[3, 3] = True
        self.assertFalse(line_is_clear(mask, (2, 2), (3, 3)))
        self.assertEqual(reachable_paths(mask, (2, 2))[0][3, 3], -1)
        state = np.full((40, 60), FREE, np.uint8)
        state[:, 28:32] = UNKNOWN
        safe = traversable(GridSnapshot.from_grid(grid_for(state)), PlannerParameters())
        self.assertEqual(reachable_paths(safe, (20, 10))[0][20, 50], -1)

    def test_reached_observed_blocked_and_newly_reachable_goals(self):
        state = np.zeros((60, 80), np.uint8)
        state[5:55, 5:75] = FREE
        grid = grid_for(state)
        p = replace(PlannerParameters(), search_period=1000, retry_period=12)
        planner = FrontierPlanner(0, p)
        obs = observation(grid, (30, 40))
        self.assertIsNotNone(planner.update(grid, obs, 12, heading=0.))
        old_goal = planner.goal
        reached = observation(grid, old_goal)
        planner.update(grid, reached, 24, heading=0.)
        self.assertEqual(planner.counts['goal_reached'], 1)
        self.assertNotEqual(planner.goal, old_goal)
        if planner.path:
            block = planner.path[-1]
            grid.state[block] = WALL
            planner.update(grid, reached, 36, heading=0.)
            self.assertGreater(planner.counts['path_blocked'], 0)
            self.assertTrue(all(planner.walkable[cell] for cell in planner.path))
        grid.state[:] = FREE
        planner.update(grid, obs, 60)
        self.assertFalse(planner.path)
        self.assertEqual(planner.status, 'no_reachable_frontier')
        grid.state[:, 75:] = UNKNOWN
        planner.update(grid, obs, 108)
        self.assertTrue(planner.path)

    def test_missing_sensors_and_search_budget_fail_safely(self):
        grid = grid_for(np.full((30, 40), FREE, np.uint8))
        obs = observation(grid, (15, 20))
        planner = FrontierPlanner(0, replace(PlannerParameters(), max_expansions=2))
        self.assertIsNone(planner.update(grid, obs, 12))
        self.assertFalse(planner.path)
        for field in ('position', 'heading', 'velocity', 'lidar'):
            current = observation(grid, (15, 20))
            setattr(current, field, None)
            self.assertIsNone(planner.update(grid, current, 24))
            self.assertEqual(planner.status, 'sensor_missing')

    def test_queries_are_throttled_and_no_progress_expires_task(self):
        state = np.zeros((60, 80), np.uint8)
        state[5:55, 5:75] = FREE
        grid = grid_for(state)
        obs = observation(grid, (30, 40))
        planner = FrontierPlanner(0)
        for now in range(12, 150):
            planner.update(grid, obs, now, heading=0.)
        self.assertEqual(planner.counts['searches'], 1)
        planner.update(grid, obs, 163)
        self.assertEqual(planner.counts['no_progress'], 1)

    def test_snapshot_coordinate_edges_and_optional_preference(self):
        grid = ExplorationMap((813, 617), DEFAULTS)
        snap = GridSnapshot.from_grid(grid)
        for cell in ((0,0), (snap.state.shape[0]-1,snap.state.shape[1]-1)):
            self.assertEqual(snap.cell(snap.world(cell)), cell)
        self.assertIsNone(snap.cell((1000, 0)))
        self.assertFalse(snap.state.flags.writeable)
        state = np.zeros((60,80),np.uint8)
        state[5:55,5:75] = FREE
        grid = grid_for(state)
        planner = FrontierPlanner(0, preference=lambda position, target, heading: math.inf)
        self.assertIsNotNone(planner.update(grid, observation(grid,(30,40)),12))

    def test_motion_fallback_matches_original_and_safety_keeps_priority(self):
        state = np.full((60,80), FREE, np.uint8)
        grid = grid_for(state)
        original, guided = Motion(0,5,DEFAULTS), WaypointMotion(0,5,DEFAULTS)
        adapter = PathMotionAdapter()
        angles = np.linspace(-math.pi, math.pi, 181)
        for now in range(2,120):
            obs = observation(grid, (30,30+now//15))
            obs.velocity = np.array([2.,0.])
            if 30 < now < 45:
                obs.lidar[85:96] = 60.
            expected = original.command(obs,grid,[],now,angles)
            actual,_ = adapter.command(guided,obs,grid,[],now,angles,(),None)
            self.assertEqual(actual,expected)
        for field in ('position','heading','velocity','lidar'):
            obs = observation(grid,(30,30))
            setattr(obs,field,None)
            cmd,mode = adapter.command(guided,obs,grid,[],150,angles,(),None)
            self.assertEqual(mode,'sensor_missing')
            self.assertTrue(all(math.isfinite(v) and abs(v)<=1 for v in cmd.values()))
        obs = observation(grid,(30,30))
        obs.velocity = np.array([2.,0.])
        obs.lidar[85:96] = 25.
        wp = Waypoint((100.,0.),(200.,0.),2.5)
        cmd,mode = adapter.command(guided,obs,grid,[],200,angles,(),wp)
        self.assertEqual(mode,'emergency')
        self.assertEqual(guided.guided_steps,0)
        guided.emergency_until=0
        guided.escape_until=250
        obs.lidar[:]=300.
        cmd,mode=adapter.command(guided,obs,grid,[],220,angles,(),wp)
        self.assertEqual(mode,'escape')

    def test_path_steering_resumes_after_avoidance_and_ignores_known_transit_gain(self):
        grid=grid_for(np.full((60,80),FREE,np.uint8))
        obs=observation(grid,(30,30))
        motion=WaypointMotion(0,5,DEFAULTS)
        adapter=PathMotionAdapter()
        angles=np.linspace(-math.pi,math.pi,181)
        wp=Waypoint((100.,0.),(200.,0.),2.5)
        motion.turn_until=50
        motion.travel_angle=math.pi/2
        adapter.command(motion,obs,grid,[],30,angles,(),wp)
        self.assertAlmostEqual(motion.travel_angle,math.pi/2)
        cmd,mode=adapter.command(motion,obs,grid,[],60,angles,(),wp)
        self.assertEqual(mode,'cruise')
        self.assertLess(abs(motion.travel_angle),.1)
        # Walking through a known corridor towards a frontier is legitimate:
        # low *local* map gain alone must not force an unrelated escape.
        cmd,mode=adapter.command(motion,obs,grid,[],300,angles,(),wp)
        self.assertNotEqual(mode,'escape')
        self.assertGreater(motion.guided_steps,0)

    def test_team_cannot_revisit_or_spread_outside_planned_corridor(self):
        team=PathTeamBehavior(0,DEFAULTS)
        team.tracking=True
        self.assertIsNone(team._revisit(None,None,None,None,None,None,None))
        state=np.full((60,80),FREE,np.uint8)
        state[:,40:]=UNKNOWN
        team.planning_grid=GridSnapshot.from_grid(grid_for(state))
        team.walkable=traversable(team.planning_grid,PlannerParameters())
        obs=observation(grid_for(state),(30,34))
        motion=WaypointMotion(0,5,DEFAULTS)
        motion.travel_angle=0.
        angles=np.linspace(-math.pi,math.pi,181)
        cmd=team._clear_command(obs,motion,obs.lidar,angles,np.array([2.,0.]))
        self.assertIsNone(cmd)

    def test_transfer_timeout_is_cleared_even_before_safety_maneuver(self):
        team=PathTeamBehavior(0,DEFAULTS)
        team.rendezvous_until=100
        team.rendezvous_resume=.4
        motion=Motion(0,5,DEFAULTS)
        radio=SimpleNamespace(debt_since=1,last_ack=-10000)
        team.maintain_transfer(radio,motion,200)
        self.assertEqual(team.rendezvous_until,0)
        self.assertEqual(team.rendezvous_timed_out,1)
        self.assertAlmostEqual(motion.travel_angle,.4)

    def test_external_placement_goal_is_bounded_and_uses_same_reachability(self):
        state=np.full((60,80),FREE,np.uint8)
        state[:,40:]=UNKNOWN
        grid=grid_for(state)
        planner=FrontierPlanner(0)
        obs=observation(grid,(30,20))
        point=GridSnapshot.from_grid(grid).world((30,30))
        planner.request_goal(point,12,ttl=100)
        self.assertIsNotNone(planner.update(grid,obs,12))
        self.assertEqual(planner.goal,(30,30))
        searches=planner.counts['searches']
        planner.request_goal(point,24,ttl=100)
        planner.update(grid,obs,24)
        self.assertEqual(planner.counts['searches'],searches)
        planner.request_goal(GridSnapshot.from_grid(grid).world((30,60)),36,ttl=20)
        self.assertIsNone(planner.update(grid,obs,36))
        self.assertEqual(planner.status,'external_unreachable')
        planner.update(grid,obs,72)
        self.assertIsNone(planner.external_request)
        self.assertEqual(planner.counts['request_expired'],1)

    def test_sensor_pause_preserves_task_and_resume_does_not_force_new_search(self):
        state=np.zeros((60,80),np.uint8)
        state[5:55,5:75]=FREE
        grid=grid_for(state)
        planner=FrontierPlanner(0)
        obs=observation(grid,(30,40))
        planner.update(grid,obs,12)
        task=planner.goal
        planner.update(grid,Measurements(),24)
        self.assertEqual(planner.goal,task)
        planner.update(grid,obs,36)
        self.assertEqual(planner.goal,task)
        self.assertEqual(planner.counts['searches'],1)

    @staticmethod
    def _chicane():
        """Two staggered walls with only an S-shaped ~80 px slot between them.

        Mirrors Map08's walls at x=-230 / x=-130: going west means crossing the
        eastern wall high, dropping inside the slot, then crossing the western
        wall low. with a 4-cell wall the conservative 35 px erosion removes the
        slot entirely even though the hull (24 px) fits easily.
        """
        state=np.zeros((40,50),np.uint8)
        state[:,6:]=FREE
        state[0:25,18:22]=WALL
        state[15:,30:34]=WALL
        return grid_for(state)

    def test_conservative_inflation_seals_a_real_narrow_passage(self):
        grid=self._chicane()
        obs=observation(grid,(20,42))
        disabled=replace(PlannerParameters(),squeeze_robot_radius=17.,
                         squeeze_safety_margin=7.)
        planner=FrontierPlanner(0,disabled)
        self.assertIsNone(planner.update(grid,obs,12,heading=0.))
        self.assertEqual(planner.status,'no_reachable_frontier')
        self.assertFalse(planner.squeezed)
        self.assertEqual(planner.counts['squeeze_searches'],1)
        self.assertGreater(planner.counts['no_reachable_frontier'],0)

    def test_squeeze_reopens_the_passage_for_one_path_only(self):
        grid=self._chicane()
        obs=observation(grid,(20,42))
        planner=FrontierPlanner(0)
        self.assertIsNotNone(planner.update(grid,obs,12,heading=0.))
        self.assertEqual(planner.status,'tracking')
        self.assertTrue(planner.squeezed)
        self.assertEqual(planner.counts['squeeze_paths'],1)
        self.assertLess(planner.goal[1],18)  # west of the first wall
        self.assertTrue(all(planner.walkable[cell] for cell in planner.path))
        # A path ending restores the conservative mask; the relaxation is never
        # a persistent property of the planner or of the next search.
        planner._clear('goal_reached',24)
        self.assertFalse(planner.squeezed)
        self.assertIs(planner.walkable,planner.base_walkable)

    def test_no_frontiers_at_all_does_not_invoke_squeeze(self):
        grid=grid_for(np.full((40,50),FREE,np.uint8))
        planner=FrontierPlanner(0)
        self.assertIsNone(planner.update(grid,observation(grid,(20,42)),12,heading=0.))
        self.assertEqual(planner.status,'no_reachable_frontier')
        self.assertEqual(planner.counts['squeeze_searches'],0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
