"""Placement-only visibility geometry; independent of simulator windows."""
from types import SimpleNamespace
import unittest
import numpy as np
from swarm_rescue.solutions.components.station_visibility import StationVisibility


def grid_for(state):
    h,w=state.shape
    def indices(x,y):
        r=int((h*8/2-y)//8);c=int((x+w*8/2)//8)
        return r,c,0<=r<h and 0<=c<w
    return SimpleNamespace(state=state,nonwall=SimpleNamespace(mask=state==3),indices=indices)


class StationZoneChecks(unittest.TestCase):
    def test_no_station_does_not_invent_zone(self):
        gate=StationVisibility(grid_for(np.ones((20,20),np.uint8)))
        self.assertFalse(gate.forbidden([0.,0.]))

    def test_complete_visible_region_has_no_fixed_radius_or_angular_gaps(self):
        state=np.ones((20,100),np.uint8);state[8:11,2:5]=3
        gate=StationVisibility(grid_for(state));gate.refresh()
        for target in [(1,98),(9,50),(18,95),(8,4)]:
            self.assertTrue(gate.forbidden_cell(target),target)

    def test_walls_and_unknown_both_stop_visibility(self):
        for barrier in [0,2]:
            state=np.ones((20,40),np.uint8);state[8:11,2:5]=3;state[:,20]=barrier
            gate=StationVisibility(grid_for(state));gate.refresh()
            self.assertTrue(gate.forbidden_cell((9,18)))
            self.assertFalse(gate.forbidden_cell((9,30)))

    def test_zone_does_not_flood_around_wall_corner(self):
        state=np.ones((20,40),np.uint8);state[2:5,2:5]=3;state[:16,20]=2
        gate=StationVisibility(grid_for(state));gate.refresh()
        self.assertFalse(gate.forbidden_cell((4,30)))
        self.assertTrue(gate.passable[18,20])

    def test_diagonal_contact_cannot_leak_through_blocked_sides(self):
        state=np.ones((10,10),np.uint8);state[1,1]=3
        state[1,2]=2;state[2,1]=2
        gate=StationVisibility(grid_for(state));gate.refresh()
        self.assertFalse(gate.clear(np.array([[1,1]]),(2,2)))

    def test_received_semantic_changes_invalidate_cached_queries(self):
        state=np.ones((20,40),np.uint8);g=grid_for(state);gate=StationVisibility(g)
        self.assertFalse(gate.forbidden([0.,0.]))
        state[8:11,2:5]=3;g.nonwall.mask=state==3
        self.assertTrue(gate.forbidden([0.,0.]))
        state[:,18]=2
        self.assertFalse(gate.forbidden([0.,0.]))

    def test_queries_never_change_fact_map_or_navigation(self):
        state=np.ones((20,40),np.uint8);state[8:11,2:5]=3
        g=grid_for(state);before=state.copy();gate=StationVisibility(g)
        gate.forbidden([0.,0.]);gate.forbidden([-100.,20.])
        np.testing.assert_array_equal(state,before)
        self.assertTrue(gate.passable[10,20])


if __name__=='__main__':unittest.main()
