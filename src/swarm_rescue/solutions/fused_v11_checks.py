"""Targeted opportunity/physical-feedback checks, no full matches."""
import unittest
from types import SimpleNamespace
from collections import Counter,deque
import numpy as np
from swarm_rescue.solutions.components.opportunity_portfolio import PixelWallValue,PortfolioTiming,weighted_pair,ray_status
from swarm_rescue.solutions.components.placement_intents import PlacementIntents


class Checks(unittest.TestCase):
    def test_pair_deducts_wall_overlap_and_preserves_a_disjoint_second(self):
        weights=np.array([300.,300.,200.,200.])
        choices=[dict(target=(x,0),cost=0.,detour=0.,mask=np.array(mask,bool),value=value)
            for x,mask,value in [(0,[1,1,0,0],600),(30,[1,1,0,0],600),(60,[0,0,1,1],400)]]
        chosen=weighted_pair(choices,weights,2)
        self.assertEqual(chosen['union'],1000.)
        self.assertEqual(weighted_pair(choices,weights,1)['union'],600.)

    def test_exact_pixel_frame_nonwall_and_confirmed_coverage(self):
        state=np.ones((40,40),np.uint8);state[0,:]=2;state[20,20:23]=2;state[20,24]=3
        res=8;rr,cc=np.indices(state.shape)
        grid=SimpleNamespace(state=state,p=SimpleNamespace(resolution=res),rows=40,cols=40,width=320,height=320,
            nonwall=SimpleNamespace(mask=np.zeros_like(state,bool)))
        verification=SimpleNamespace(weights=lambda:np.ones_like(state,float))
        value=PixelWallValue(PlacementIntents(0,5),verification)
        obs=SimpleNamespace(position=np.array([12.,-4.]),heading=0.,semantic=())
        before=value.final(grid,obs,(),100)
        self.assertEqual(before['total'],3*64)
        events=((1,1,90,tuple(obs.position)),)
        self.assertEqual(value.final(grid,obs,events,100)['remaining'],0)
        mass=value.mass(grid)
        self.assertEqual(mass[0,20],36.)  # seven half-price rows + one full row
        self.assertEqual(mass[20,24],0.)

    def test_free_circle_overlap_has_no_penalty(self):
        weights=np.array([1.,1.]);choices=[dict(target=(x,0),cost=0.,detour=0.,mask=np.array(mask,bool),value=1.)
            for x,mask in [(0,[1,0]),(24,[0,1])]]
        self.assertEqual(weighted_pair(choices,weights,2)['union'],2.)

    def test_two_ray_support_and_obstruction_feedback(self):
        angles=np.array([-.03,0.,.03]);obs=SimpleNamespace(position=np.zeros(2),heading=0.,lidar=np.array([120.,120.,120.]))
        self.assertEqual(ray_status(obs,angles,(80,0)),'clear')
        obs.lidar=np.array([40.,120.,40.])
        self.assertEqual(ray_status(obs,angles,(80,0)),'blocked')

    def test_stock_deadline_relaxes_but_zero_value_never_releases(self):
        timing=PortfolioTiming();timing.initial_inventory=2;timing.limit=5000
        first,_=timing.threshold(200,2,2000,2000,1000)
        last,_=timing.threshold(2300,2,80,2000,1000)
        self.assertGreater(first,last)
        self.assertFalse(timing.decide(2300,2,80,2000,0,0,True))
        self.assertTrue(timing.decide(2300,2,80,2000,300,300,True))

    def test_arrived_valid_mission_can_settle_without_chasing_a_new_ideal(self):
        timing=PortfolioTiming();timing.initial_inventory=2;timing.limit=5000
        timing.plan=dict(created=400,alternatives=[dict(value=6000.)],current_union=4000.,union=6500.)
        self.assertFalse(timing.decide(400,2,2100,2000,3000,3000,True))
        self.assertEqual(timing.last['reason'],'retain_local_pair')
        timing.settle_at_target=True
        self.assertTrue(timing.decide(400,2,2100,2000,3000,3000,True))
        self.assertFalse(timing.decide(400,2,2100,2000,0,0,True))
        self.assertFalse(timing.decide(400,2,2100,2000,3000,3000,False))

    def test_new_class_keeps_inventory_confirmation_and_submission(self):
        from swarm_rescue.solutions.fused_v11_place_drone import FusedV11PlaceDrone
        from swarm_rescue.solutions.fused_v10_place_drone import FusedV10PlaceDrone
        for name in ('_confirm_placement','_try_place_bomb','_maybe_submit','_build_submission_grid'):
            self.assertIs(getattr(FusedV11PlaceDrone,name),getattr(FusedV10PlaceDrone,name))

    def test_paused_task_is_not_a_motion_failure_and_reserve_allows_settlement(self):
        from swarm_rescue.solutions.fused_v11_place_drone import FusedV11PlaceDrone
        record=SimpleNamespace(status='paused',task=SimpleNamespace(target=(100.,0.),key='demo'))
        closed=[];parameters=object()
        drone=SimpleNamespace(carried_bombs_count=lambda:1,
            opportunity=SimpleNamespace(initial_inventory=2,threshold=lambda *args:(100.,True)),
            _misc_data=SimpleNamespace(max_timestep_limit=2000),radio=SimpleNamespace(bombs={}),
            portfolio_angles=np.array([-.03,0,.03]),missions=SimpleNamespace(records={'demo':record},active=None),
            local_key='demo',remaining_budget=0.,p=SimpleNamespace(emergency_step_fraction=.93),
            wall_value=SimpleNamespace(final=lambda *args:dict(remaining=1000.),scale=1000.,disproved=lambda gain:False),
            grid=None,resource_critical=False,approach_progress=(0,100.),motion=SimpleNamespace(),
            approach_motion_parameters=parameters,approach_planner_parameters=parameters,PLANNER_PARAMETERS=parameters,
            router=SimpleNamespace(navigator=SimpleNamespace(p=parameters)),planner=SimpleNamespace(goal=None),
            _close_local=lambda now,reason:closed.append(reason),intents=SimpleNamespace(finish=lambda *args:None),
            portfolio_events=deque(),portfolio_counts=Counter())
        obs=SimpleNamespace(position=np.zeros(2),lidar=np.array([150.,150.,150.]),heading=0.)
        FusedV11PlaceDrone._placement_task_impl(drone,obs,1000)
        self.assertEqual(closed,[])
        self.assertIsNone(drone.approach_progress)
        drone.missions.active=record;drone.approach_progress=(960,100.)
        FusedV11PlaceDrone._placement_task_impl(drone,obs,1000)
        self.assertEqual(closed,['measured_approach_no_progress'])


if __name__=='__main__':unittest.main()
