"""Targeted four-state transport/merge, BFS, value, export and eligibility checks."""
from types import SimpleNamespace as NS
import json
import unittest
import numpy as np

from swarm_rescue.solutions.components.four_state_mapping import FourStateMapping,NON_WALL_OBSTACLE
from swarm_rescue.solutions.components.four_state_radio import FourStateRadio
from swarm_rescue.solutions.components.full_knowledge_submission import FullKnowledgeSubmission
from swarm_rescue.solutions.components.fused_v5_placement import VerifiedWallValue
from swarm_rescue.solutions.components.local_wall_verification import LocalWallVerification
from swarm_rescue.solutions.components.placement_intents import PlacementIntents
from swarm_rescue.solutions.components.frontier_planner import GridSnapshot,traversable,reachable_paths,reconstruct_path,PlannerParameters
from swarm_rescue.solutions.team_parameters import DEFAULTS
from swarm_rescue.solutions.team_evidence import WallEvidence
from swarm_rescue.solutions.experiment_motion import Measurements


def grid():return FourStateMapping((640,480),DEFAULTS)
def radio(sid):
    g=grid();g.identifier=sid
    return FourStateRadio(sid,g,DEFAULTS,WallEvidence(sid,g,DEFAULTS,3),3)
def mark(g,cell,value,now,local=True):
    return g._apply(np.array([cell[0]*g.cols+cell[1]]),np.array([value],np.uint8),
                    np.array([now],np.int32),np.array([0],np.int16),now,local=local)
def semantic():return [NS(entity_type=NS(name='DISPOSAL_CENTER'),distance=100.,angle=0.)]


class Checks(unittest.TestCase):
    def test_semantic_writes_fourth_state_and_unknown_hit_stays_wall(self):
        g=grid();pos=np.array([-100.,0.]);g.observe(pos,0.,np.array([100.]),np.array([0.]),semantic(),0,0)
        cell=tuple(map(int,g.indices(0,0)[:2]));self.assertEqual(g.state[cell],3)
        self.assertEqual(g.known_count,np.count_nonzero(g.state));self.assertGreater(g.known_count,0)
        other=grid();other.observe(pos,0.,np.array([100.]),np.array([0.]),[],0,0)
        self.assertEqual(other.state[cell],2)
        replica=grid();replica.merge(g.packet(),1);self.assertEqual(replica.state[cell],3)

    def test_confirmed_nonwall_survives_free_wall_and_surface_cache_expiry(self):
        g=grid();g.nonwall.update(np.array([-100.,0.]),0.,semantic(),6)
        cell=tuple(map(int,g.indices(0,0)[:2]))
        for t,value in [(20,1),(30,2),(40,0)]:mark(g,cell,value,t)
        self.assertEqual(g.state[cell],3)
        g.nonwall.update(None,None,[],2000)
        self.assertFalse(g.surface_builder.mask.any());self.assertTrue(g.nonwall.mask[cell])
        h=grid();mark(h,cell,2,100);h.merge(g.packet(),2001)
        self.assertEqual(h.state[cell],3)

    def test_explicit_correction_versions_survive_out_of_order_merge(self):
        a,b=grid(),grid();cell=(30,40);flat=cell[0]*a.cols+cell[1]
        a.classify([flat],3,10,0);old=a.packet();b.merge(old,11)
        a.classify([flat],1,20,0);new=a.packet();b.merge(new,21);b.merge(old,22)
        self.assertEqual(b.state[cell],1);self.assertEqual(b.semantic_stamp[cell],21)
        # Ordinary observations with no knowledge of the correction cannot
        # revive the older class, even if their observation time is newer.
        c=grid();c.classify([flat],3,15,1);b.merge(c.packet(),23)
        self.assertEqual(b.state[cell],1)
        a.classify([flat],3,30,0);b.merge(a.packet(),31);self.assertEqual(b.state[cell],3)

    def test_two_separated_clear_through_views_can_correct_nonwall(self):
        g=grid();cell=(30,40);g.classify([cell[0]*g.cols+cell[1]],3,1,0)
        angles=np.linspace(-np.pi,np.pi,181);rays=np.full(181,300.)
        for now,x in [(6,-100),(12,-100),(18,-100)]:g.observe(np.array([float(x),0.]),0.,rays,angles,[],now,0)
        self.assertEqual(g.state[cell],3)
        g.observe(np.array([-60.,0.]),0.,rays,angles,[],24,0)
        self.assertEqual(g.state[cell],1);self.assertGreater(g.semantic_counts['explicit_corrections'],0)
        json.dumps(list(g.nonwall_verifier.events))

    def test_event_relay_duplicate_and_reconnect_preserve_all_versions(self):
        a,b,c=radio(0),radio(1),radio(2);cell=(30,40)
        a.grid.classify([cell[0]*a.grid.cols+cell[1]],3,10,0)
        a._originate(10);a.prepare(12,(0,0),2,force=True);packet=a.message()
        self.assertEqual(len(packet),10);self.assertEqual(len(packet[9]),4)
        b.receive(((None,packet),),13);known=b.grid.known_count;b.receive(((None,packet),),14)
        self.assertEqual(b.grid.known_count,known);self.assertEqual(b.grid.state[cell],3)
        b.prepare(200,(0,0),2,force=True);c.receive(((None,b.message()),),201)
        self.assertEqual(c.grid.state[cell],3);self.assertEqual(c.grid.stamp[cell],10)
        self.assertEqual(c.grid.source[cell],0);self.assertEqual(c.grid.semantic_stamp[cell],11)
        a.grid.classify([cell[0]*a.grid.cols+cell[1]],1,220,0)
        a._originate(220);a.prepare(222,(0,0),2,force=True);p=a.message()
        b.receive(((None,p),),223);b.prepare(224,(0,0),2,force=True);c.receive(((None,b.message()),),225)
        self.assertEqual(c.grid.state[cell],1);self.assertEqual(c.grid.semantic_stamp[cell],221)

    def test_bfs_value_and_binary_export_use_the_fourth_state_consistently(self):
        g=grid();g.state[:]=1;g.classify([30*g.cols+40],3,10,0)
        snap=GridSnapshot.from_grid(g);safe=traversable(snap,PlannerParameters(safety_margin=3.))
        self.assertFalse(safe[30,40]);path=reconstruct_path(reachable_paths(safe,(30,20)),(30,60))
        self.assertTrue(path);self.assertNotIn((30,40),path)
        obs=Measurements(np.array([0.,0.]),0.,np.zeros(2),np.zeros(2),np.full(181,300.),[])
        field=VerifiedWallValue(PlacementIntents(0,3),LocalWallVerification(g));field.refresh(g,obs,(),11)
        self.assertEqual(field.final(g,obs,(),11)['remaining'],0)
        g.state[30,41]=2;field.refresh(g,obs,(),40)
        self.assertEqual(field.final(g,obs,(),40)['total'],64.)
        output=g.submission();self.assertEqual(output.shape,(480,640));self.assertEqual(set(np.unique(output)),{0,1})
        self.assertEqual(int(output[240:248,320:328].sum()),0)  # no padding leak
        self.assertGreater(output[240:248,328:336].sum(),0)
        expected=np.repeat(np.repeat((g.state==2).astype(np.uint8),8,0),8,1)
        np.testing.assert_array_equal(output,expected)
        np.testing.assert_array_equal(g.build_submission(40,WallEvidence(0,g,DEFAULTS,3)),expected)

    def test_invalid_encoding_and_future_semantic_versions_are_rejected(self):
        a,b=radio(0),radio(1);a.grid.classify([30*a.grid.cols+40],3,10,0)
        a._originate(10);a.prepare(12,(0,0),2,force=True);p=a.message()
        b.receive(((None,p[:9]+(p[9][:3],)),),13);self.assertEqual(b.grid.known_count,0)
        tile=a.grid.tile((30//a.p.tile_size)*a.grid.tile_cols+40//a.p.tile_size)
        bad=tile[:4]+(np.full(len(tile[1]),100,np.int32).tobytes(),)
        b.grid.merge((bad,),13);self.assertEqual(b.grid.known_count,0)

    def test_exact_eligibility_has_no_id_or_relative_rank_exception(self):
        for sid in range(5):
            p=FullKnowledgeSubmission(sid,5,641,481,8);self.assertEqual(p.total,81*61)
            for known in [int(.60*p.total),p.total-1]:
                self.assertFalse(any(p.decide(t,known,[(0,0,None,0,0)],requested=True) for t in range(40)))
            answers=[p.decide(t,p.total,requested=True) for t in range(40)]
            self.assertEqual(sum(a is not None for a in answers),1)
            self.assertIn('full knowledge autonomous submission',answers)

    def test_actual_deadline_slots_are_unique_bounded_and_one_shot(self):
        policies=[FullKnowledgeSubmission(sid,5,640,480,8) for sid in range(5)]
        for now in range(4650,4660):
            allowed=[sid for sid,p in enumerate(policies) if p.decide(now,100,requested=True,hard=True)]
            self.assertLessEqual(len(allowed),1)
        self.assertTrue(all(p.attempted for p in policies))
        self.assertFalse(any(p.decide(4660,100,hard=True) for p in policies))


if __name__=='__main__':unittest.main()
