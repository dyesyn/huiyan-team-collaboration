"""Focused checks for local evidence, four-state protection and existing wire."""
import json
from types import SimpleNamespace as NS
import unittest
import numpy as np

from swarm_rescue.solutions.components.probability_mapping import ProbabilityMapping
from swarm_rescue.solutions.components.four_state_mapping import FourStateMapping
from swarm_rescue.solutions.components.four_state_radio import FourStateRadio
from swarm_rescue.solutions.components.frontier_planner import GridSnapshot, traversable, PlannerParameters
from swarm_rescue.solutions.team_parameters import DEFAULTS
from swarm_rescue.solutions.team_evidence import WallEvidence


def grid():
    return ProbabilityMapping((640,480),DEFAULTS)


def sample(g, values, now, flat=(2440,), position=(0.,0.)):
    return g.accumulate(np.asarray(flat),np.asarray(values,np.uint8),position,0.,now,0)


class Checks(unittest.TestCase):
    def test_wall_forms_after_two_confirming_scans_and_can_be_cleared(self):
        g=grid();sample(g,[2],0);self.assertEqual(g.state.flat[2440],0)
        sample(g,[2],12);self.assertEqual(g.state.flat[2440],2)
        for now in range(24,200,12):sample(g,[1],now)
        self.assertEqual(g.state.flat[2440],1)
        self.assertEqual(g.known_count,1);self.assertEqual(g.probability_counts['wall_to_free'],1)
        # The live state clears (planning must see the bombed corridor open) but
        # the wall set keeps it: the map is scored against the pre-round arena.
        self.assertTrue(g.wall_memory.flat[2440])
        self.assertTrue(g.wall_cells().flat[2440])

    def test_wall_memory_keeps_demotions_but_submission_does_not_report_them(self):
        """Memory is evidence accounting, not an output policy.

        Replaying the 2026-11-15 Map06 window run (``scripts/wall_memory_audit``)
        showed the demoted set is 78 % phantom walls, so reporting it costs more
        phantom charge than it earns in credit. The mechanism is kept so the
        experiment stays reproducible; ``_build_submission_grid`` reports the
        live state.
        """
        from swarm_rescue.solutions.components.submission_output import submission_grid
        g=grid();sample(g,[2],0);sample(g,[2],12)
        cell=divmod(2440,g.cols)
        self.assertEqual(g.state[cell],2)
        for now in range(24,200,12):sample(g,[1],now)
        self.assertEqual(g.state[cell],1)
        row,col=cell[0]*g.p.resolution+4,cell[1]*g.p.resolution+4
        live=submission_grid(g);remembered=submission_grid(g,g.wall_cells())
        self.assertEqual(int(live[row,col]),0)
        self.assertEqual(int(remembered[row,col]),1)
        self.assertGreater(int(remembered.sum())-int(live.sum()),100)
        # An explicit clear-through correction retires the memory too.
        g.classify([2440],1,300,0)
        self.assertFalse(g.wall_memory[cell])
        self.assertEqual(int(submission_grid(g,g.wall_cells()).sum()),int(live.sum()))

    def test_same_scan_duplicates_and_correlated_views_are_bounded(self):
        g=grid();sample(g,[2]*100,0,flat=[2440]*100)
        self.assertAlmostEqual(g.log_odds.flat[2440],.9)
        for now in (0,3,6,9):sample(g,[2],now)
        self.assertAlmostEqual(g.log_odds.flat[2440],.9);self.assertEqual(g.known_count,0)
        sample(g,[2],12);self.assertEqual(g.state.flat[2440],2)
        moved=grid();sample(moved,[2],0);sample(moved,[2],3,position=(12.,0.))
        self.assertEqual(moved.state.flat[2440],2)
        for now in range(24,1000,12):sample(g,[2],now)
        self.assertEqual(g.log_odds.flat[2440],4.)

    def test_real_ray_pipeline_deduplicates_and_unknown_does_not_stall(self):
        g=grid();pos=np.array([-100.,0.]);ray=np.array([100.]*10);angles=np.zeros(10)
        for now in (0,12,24):g.observe(pos,0.,ray,angles,[],now,0)
        cell=tuple(map(int,g.indices(0,0)[:2]));self.assertEqual(g.state[cell],2)
        free=grid();reference=FourStateMapping((640,480),DEFAULTS)
        rays=np.full(181,300.);angles=np.linspace(-np.pi,np.pi,181);pos=np.array([0.,0.])
        reference.observe(pos,0.,rays,angles,[],0,0)
        for now in (0,12,24):free.observe(pos,0.,rays,angles,[],now,0)
        self.assertEqual(free.known_count,reference.known_count)
        self.assertEqual(free.known_count,np.count_nonzero(free.state))
        self.assertFalse(np.any(free.state==2))

    def test_nonwall_semantics_and_explicit_correction_survive_filter(self):
        g=grid();semantic=[NS(entity_type=NS(name='DISPOSAL_CENTER'),distance=100.,angle=0.)]
        pos=np.array([-100.,0.]);g.observe(pos,0.,np.array([100.]),np.array([0.]),semantic,0,0)
        cell=tuple(map(int,g.indices(0,0)[:2]));flat=cell[0]*g.cols+cell[1]
        self.assertEqual(g.state[cell],3)
        old=g.packet()
        for now in range(12,120,12):sample(g,[2],now,flat=[flat])
        for now in range(120,240,12):sample(g,[1],now,flat=[flat])
        self.assertEqual(g.state[cell],3);self.assertEqual(g.log_odds[cell],0)
        self.assertFalse(traversable(GridSnapshot.from_grid(g),PlannerParameters())[cell])
        g.classify([flat],1,250,0);g.merge(old,251)
        self.assertEqual(g.state[cell],1);self.assertEqual(g.semantic_stamp[cell],251)

    def test_existing_radio_relays_states_without_probability_or_double_counting(self):
        radios=[]
        for sid in range(3):
            g=grid();g.identifier=sid
            radios.append(FourStateRadio(sid,g,DEFAULTS,WallEvidence(sid,g,DEFAULTS,3),3))
        a,b,c=radios
        for now in (0,12):sample(a.grid,[2],now)
        a.grid.classify([2441],3,13,0)
        a._originate(13);a.prepare(14,(0,0),2,force=True);packet=a.message()
        self.assertEqual(len(packet),10);self.assertEqual(packet[9][-1],'four-state-v1')
        b.receive(((None,packet),),15);before=b.grid.known_count
        b.receive(((None,packet),),16);self.assertEqual(before,b.grid.known_count)
        self.assertEqual(b.grid.local_new,0);self.assertEqual(b.grid.remote_new,2)
        b.prepare(200,(0,0),2,force=True);c.receive(((None,b.message()),),201)
        self.assertEqual(c.grid.state.flat[2440],2);self.assertEqual(c.grid.state.flat[2441],3)
        self.assertEqual(c.grid.stamp.flat[2440],12)
        self.assertEqual(c.grid.semantic_stamp.flat[2441],14)
        self.assertFalse(c.grid.log_odds.any())
        self.assertEqual(c.grid.known_count,2)

    def test_new_remote_class_resets_local_history_not_duplicate_state(self):
        a,b=grid(),grid();sample(a,[2],0);sample(a,[2],12)
        b.classify([2440],1,20,1);a.merge(b.packet(),21)
        self.assertEqual(a.state.flat[2440],1);self.assertEqual(a.log_odds.flat[2440],0.)
        sample(a,[2],24);before=a.log_odds.flat[2440]
        a.merge(b.packet(),25);self.assertEqual(a.log_odds.flat[2440],before)
        sample(a,[2],36);self.assertEqual(a.state.flat[2440],2)

    def test_strict_export_value_and_legacy_interfaces_remain(self):
        g=grid();sample(g,[2],0);sample(g,[2],12);g.classify([2441],3,13,0)
        evidence=WallEvidence(0,g,DEFAULTS,3)
        output=g.build_submission(14,evidence)
        expected=np.repeat(np.repeat((g.state==2).astype(np.uint8),8,0),8,1)
        np.testing.assert_array_equal(output,expected)
        self.assertEqual(output.shape,(480,640));self.assertEqual(set(np.unique(output)),{0,1})
        from swarm_rescue.solutions.components.fused_v5_placement import VerifiedWallValue
        from swarm_rescue.solutions.components.local_wall_verification import LocalWallVerification
        from swarm_rescue.solutions.components.placement_intents import PlacementIntents
        from swarm_rescue.solutions.experiment_motion import Measurements
        obs=Measurements(np.array([0.,0.]),0.,np.zeros(2),np.zeros(2),np.full(181,300.),[])
        value=VerifiedWallValue(PlacementIntents(0,3),LocalWallVerification(g))
        value.refresh(g,obs,(),14)
        self.assertEqual(value.final(g,obs,(),14)['total'],64.)
        self.assertTrue(callable(g.update));json.dumps(g.probability_diagnostics())


if __name__=='__main__':unittest.main()
