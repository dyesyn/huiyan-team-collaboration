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

    def test_critical_budget_clamp_deliberately_opens_the_release_window(self):
        """The clamp is a release valve, not an accounting slip.

        A hurt drone hands ``decide`` ``50*carried`` steps instead of the round
        budget, so ``release_progress`` reads "the round is ending" and lets it
        spend. That looks like a bug (Map08 dropped its first bomb at step 228
        with 6 % of the map known) and was "fixed" on 2026-11-15 by passing the
        true budget separately: Map09 lost 5.2 subtotal points, Map08 gained
        0.1, Map06 nothing -- see doc/复赛-我方改动记录.md §15.3. The valve stays,
        so this test pins the behaviour instead of leaving it implicit.
        """
        def timing():
            t=PortfolioTiming();t.initial_inventory=2;t.limit=5000
            t.field=SimpleNamespace(known_fraction=.06)
            return t
        healthy=timing()
        self.assertAlmostEqual(healthy.release_progress(228,4000),228/4228/.58)
        self.assertFalse(healthy.release_open(228,4000))
        hurt=timing()
        self.assertTrue(hurt.release_open(228,100.))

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
        for name in ('_confirm_placement','_try_place_bomb','_build_submission_grid'):
            self.assertIs(getattr(FusedV11PlaceDrone,name),getattr(FusedV10PlaceDrone,name))
        # ``_maybe_submit`` is deliberately overridden: the deadline submitter
        # is elected on the known-count already carried in every packet.
        self.assertIsNot(getattr(FusedV11PlaceDrone,'_maybe_submit'),
                         getattr(FusedV10PlaceDrone,'_maybe_submit'))

    def test_deadline_submitter_defers_to_a_better_informed_peer(self):
        from swarm_rescue.solutions.fused_v11_place_drone import FusedV11PlaceDrone
        # (identifier, stamp, position, inventory, known_count, active)
        Radio=lambda **peers:SimpleNamespace(peers=peers)
        drone=SimpleNamespace(identifier=0,grid=SimpleNamespace(known_count=13846),
            radio=Radio(**{'2':(2,1990,(0.,0.),1,17998,True)}),
            qualified_submission=SimpleNamespace(total=30000),
            _misc_data=SimpleNamespace(max_timestep_limit=5400),
            ELECTION_MARGIN=.98,ELECTION_LAST_RESORT=.985,ELECTION_MAX_DEFERRALS=2,
            ELECTION_TTL=360.,ELECTION_ISOLATION=240,ELECTION_HANDOVER_DEFERRALS=1,
            ELECTION_ISOLATION_COVERAGE=.60,ELECTION_MIN_COVERAGE=.30,
            # Pin the legacy single-handover contract; the staged budget that
            # fixes an all-dark team is covered by its own test below.
            ELECTION_MAX_HANDOVERS=1,ELECTION_COVERAGE_STEP=.05,
            election_deferrals=0,handover_deferrals=0,election_last=None)
        elect=lambda now,deferrable=True:FusedV11PlaceDrone._elect(
            drone,now,deferrable,FusedV11PlaceDrone._election_view(drone,now))
        view=FusedV11PlaceDrone._election_view(drone,2000)
        self.assertEqual(view['best'],17998)
        self.assertEqual(view['age'],10)
        self.assertFalse(elect(2000))
        self.assertEqual(drone.election_deferrals,1)
        # The best-informed drone never defers to anybody.
        drone.radio=Radio(**{'1':(1,1990,(0.,0.),1,17998,True)})
        drone.grid=SimpleNamespace(known_count=17998)
        self.assertTrue(elect(2000))
        # A near tie is the same map twice; waiting would only lose time marks.
        drone.grid=SimpleNamespace(known_count=17900)
        self.assertTrue(elect(2000))
        # Neither does a fallback that is not a deadline.
        drone.grid=SimpleNamespace(known_count=1000)
        self.assertTrue(elect(2000,False))
        # Nor one that leaves no room left to hand over.
        self.assertTrue(elect(int(.99*5400)))
        # Nor does a drone that hears nobody take the round before handing over
        # one turn: its own map looks complete to it precisely because no peer
        # is audible, and that drone scored 58.9 against 75.6 on Map06.
        drone.radio=Radio()
        drone.grid=SimpleNamespace(known_count=13694)   # 13694/30000 = 46%
        drone.election_deferrals=0
        self.assertFalse(elect(2000))
        self.assertEqual(drone.handover_deferrals,1)
        self.assertTrue(elect(2000))
        # A silent leader stays visible past the radio's 120-step prune window,
        # which is the case that matters: it is usually the drone in a dead zone.
        drone.election_deferrals=0
        drone.radio=Radio(**{'2':(2,1700,(0.,0.),1,17998,True)})
        self.assertFalse(elect(2000))
        drone.radio=Radio(**{'2':(2,1500,(0.,0.),1,17998,True)})
        self.assertTrue(elect(2000))
        # A dark drone that has already covered the map takes the round: it has
        # nothing to gain from a peer it cannot hear.
        drone.radio=Radio()
        drone.grid=SimpleNamespace(known_count=19000)   # 63%
        drone.handover_deferrals=0
        self.assertTrue(elect(2000))
        # A stalled drone steps aside even while it can hear a peer, because two
        # stuck drones that only hear each other would otherwise hand each other
        # the round: on Map08 that submitter had 14.6% coverage and scored 43.7
        # where 61.5 was available.
        drone.radio=Radio(**{'1':(1,1990,(0.,0.),1,4272,True)})
        drone.grid=SimpleNamespace(known_count=4274)    # 14.3% of 30000
        drone.handover_deferrals=0
        self.assertFalse(elect(2000))
        self.assertEqual(drone.handover_deferrals,1)
        self.assertTrue(elect(2000))
        # Nor a third deferral: the wait has to end even if nobody answers.
        drone.grid=SimpleNamespace(known_count=1000)
        drone.election_deferrals=2
        self.assertTrue(elect(2000))

    def test_dark_team_staggers_handovers_by_absolute_coverage(self):
        """An all-dark team must not be won by the first slot that comes round.

        On a slow Map06 round (2014 steps) every drone sat below 0.60 coverage,
        each deferred exactly once, and the 37.8% drone's second slot arrived
        before the 54.3% drone's -- costing 17 map points. The budget now grows
        with the coverage deficit, so the better map submits first even with no
        peer packets at all.
        """
        from swarm_rescue.solutions.fused_v11_place_drone import FusedV11PlaceDrone as C
        def handovers(coverage):
            drone=SimpleNamespace(identifier=0,grid=SimpleNamespace(known_count=int(coverage*30000)),
                radio=SimpleNamespace(peers={}),qualified_submission=SimpleNamespace(total=30000),
                _misc_data=SimpleNamespace(max_timestep_limit=5400),
                election_deferrals=0,handover_deferrals=0,election_last=None)
            for name in dir(C):
                if name.startswith('ELECTION_'):
                    setattr(drone,name,getattr(C,name))
            count=0
            while not C._elect(drone,2000,True,C._election_view(drone,2000)):
                count+=1
                self.assertLess(count,20,'deferral cap must always end the exchange')
            return count,drone.handover_deferrals
        thin,budget_thin=handovers(.378)
        full,budget_full=handovers(.543)
        self.assertGreater(thin,full)
        self.assertEqual(thin,budget_thin)
        self.assertEqual(full,budget_full)
        self.assertGreaterEqual(thin,4)
        self.assertLessEqual(thin,C.ELECTION_MAX_DEFERRALS)

    def test_all_dark_deadline_never_crowns_a_worse_drone(self):
        """Replay the reg06 failure at every possible slot phase.

        Coverage vector is the actual step-2014 snapshot of that round:
        [52.8, 48.4, 37.8, 38.2, 54.3]%. The old single-handover rule made
        whichever drone's slot came round first the submitter -- d2 at 37.8%
        in the observed phase. Staging must never make that worse at any phase.
        """
        from swarm_rescue.solutions.fused_v11_place_drone import FusedV11PlaceDrone as C
        coverages=[.528,.484,.378,.382,.543]
        def run(legacy,phase):
            drones=[];holds=[-1]*5
            for i,coverage in enumerate(coverages):
                drone=SimpleNamespace(identifier=i,
                    grid=SimpleNamespace(known_count=int(coverage*30000)),
                    radio=SimpleNamespace(peers={}),
                    qualified_submission=SimpleNamespace(total=30000),
                    _misc_data=SimpleNamespace(max_timestep_limit=5400),
                    election_deferrals=0,handover_deferrals=0,election_last=None)
                for name in dir(C):
                    if name.startswith('ELECTION_'):
                        setattr(drone,name,getattr(C,name))
                if legacy:  # the rule that produced reg06
                    drone.ELECTION_MAX_HANDOVERS=1
                    drone.ELECTION_MAX_DEFERRALS=2
                drones.append(drone)
            for now in range(phase,phase+200):
                index=(now//2)%5
                if now<holds[index]:
                    continue
                drone=drones[index]
                view=dict(step=now,own=drone.grid.known_count,best=drone.grid.known_count,
                          ratio=1.,coverage=coverages[index],age=400)
                if C._elect(drone,now,True,view):
                    return coverages[index],now
                holds[index]=now+2   # submit_defer_until, one two-step slot
            self.fail('deferral cap never ended the exchange')
        better=0
        for phase in range(2000,2010):
            old,old_step=run(True,phase)
            new,new_step=run(False,phase)
            self.assertGreaterEqual(new,old)
            better+=new>old+1e-9
            self.assertLess(new_step-phase,120)
        self.assertGreaterEqual(better,6)
        # The observed reg06 phase must hand the round to the best map.
        self.assertEqual(run(False,2005)[0],max(coverages))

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
