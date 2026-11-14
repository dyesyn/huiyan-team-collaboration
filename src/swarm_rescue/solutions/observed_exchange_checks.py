"""Tolerance boundaries, full one-hop facts, immutable snapshots and real transport."""
from types import SimpleNamespace
import hashlib
import pickle
import unittest
import numpy as np
import pymunk
from swarm_rescue.solutions.components.observed_finish import observed_finish, ObservedFinishPlanner
from swarm_rescue.solutions.components.full_exchange import fact_snapshot, source_snapshot, merge_full, FullExchangeWire, snapshot_token
from swarm_rescue.solutions.components.source_support import SourceTraceMap
from swarm_rescue.solutions.components.probability_mapping import ProbabilityMapping
from swarm_rescue.solutions.team_parameters import TeamParameters
from swarm_rescue.simulation.drone.communicator import Communicator
from swarm_rescue.simulation.gui_map.playground import Playground


class Grid(SourceTraceMap,ProbabilityMapping):pass


def make_grid(identifier=0,shape=(40,50)):
    grid=Grid((shape[1]*8,shape[0]*8),TeamParameters(lidar_range=230.))
    grid.origin_support.owner=identifier;grid.origin_support.n=5
    return grid


class FinishChecks(unittest.TestCase):
    def test_no_free_or_small_map_does_not_finish(self):
        for state in [np.zeros((30,30),np.uint8),np.pad(np.ones((3,3),np.uint8),10)]:
            self.assertFalse(observed_finish(SimpleNamespace(state=state,p=SimpleNamespace(resolution=8)))['complete'])

    def test_speckle_accepted_but_large_unknown_room_remains(self):
        s=np.ones((40,40),np.uint8);s[[0,-1]]=2;s[:,[0,-1]]=2
        g=SimpleNamespace(state=s,p=SimpleNamespace(resolution=8))
        s[20,20]=0;before=s.copy()
        self.assertTrue(observed_finish(g)['complete']);np.testing.assert_array_equal(s,before)
        s[18:23,18:23]=0
        self.assertFalse(observed_finish(g)['complete'])

    def test_false_free_inside_observed_wall_band_is_not_a_flyable_debt(self):
        s=np.ones((50,50),np.uint8);s[12:38,12:38]=2;s[16:34,16:34]=0;s[16,20:25]=1
        g=SimpleNamespace(state=s,p=SimpleNamespace(resolution=8))
        cert=observed_finish(g)
        self.assertGreater(cert['strict_open_edges'],0)
        self.assertTrue(cert['complete'])

    def test_forty_pixel_opening_to_unknown_room_is_not_sealed(self):
        s=np.ones((50,70),np.uint8);s[:,35:]=0;s[:,34]=2;s[22:27,31:39]=1
        g=SimpleNamespace(state=s,p=SimpleNamespace(resolution=8))
        self.assertFalse(observed_finish(g)['complete'])

    def test_new_large_unknown_resets_tolerance_stability(self):
        s=np.ones((40,40),np.uint8);g=SimpleNamespace(state=s,p=SimpleNamespace(resolution=8))
        planner=ObservedFinishPlanner(0);planner.update_completion(g,100)
        self.assertEqual(planner.closed_since,100)
        s[15:25,15:25]=0;planner.update_completion(g,110)
        self.assertIsNone(planner.closed_since)


class ExchangeChecks(unittest.TestCase):
    def test_one_snapshot_merges_all_facts_and_original_sources(self):
        a=make_grid(0);b=make_grid(1)
        a.classify(np.arange(100,800),1,20,0);a.classify([820,821],3,21,0)
        facts,sources=fact_snapshot(a),source_snapshot(a)
        before=b.known_count
        gained,fused=merge_full(b,facts,sources,25,5,0)
        self.assertEqual(gained,702);self.assertEqual(fused,702)
        np.testing.assert_array_equal(a.state,b.state)
        np.testing.assert_array_equal(a.stamp,b.stamp)
        np.testing.assert_array_equal(a.semantic_stamp,b.semantic_stamp)
        np.testing.assert_array_equal(a.origin_support.values[0],b.origin_support.values[0])
        np.testing.assert_array_equal(a.origin_support.versions[0],b.origin_support.versions[0])
        self.assertEqual(merge_full(b,facts,sources,26,5,0),(0,0))
        self.assertEqual(b.known_count-before,702)

    def test_received_facts_do_not_create_local_probability_samples(self):
        a=make_grid(0);b=make_grid(1);a.classify(np.arange(100,800),1,20,0)
        previous=b.probability_counts['accepted_samples']
        merge_full(b,fact_snapshot(a),source_snapshot(a),25,5,0)
        self.assertEqual(b.probability_counts['accepted_samples'],previous)
        self.assertEqual(b.origin_support.local_version,0)

    def test_older_full_snapshot_cannot_overwrite_new_semantic_correction(self):
        a=make_grid(0);b=make_grid(1)
        a.classify([120],1,20,0);b.classify([120],3,24,1)
        merge_full(b,fact_snapshot(a),source_snapshot(a),25,5,0)
        self.assertEqual(b.state.ravel()[120],3)
        self.assertEqual(b.stamp.ravel()[120],24)

    def test_outgoing_fact_bytes_are_immutable(self):
        a=make_grid();a.classify([120],1,20,0)
        snapshot=(fact_snapshot(a),source_snapshot(a));before=pickle.dumps(snapshot)
        a.classify([120],2,22,0)
        self.assertEqual(pickle.dumps(snapshot),before)

    def test_future_source_or_clock_is_rejected(self):
        a=make_grid();a.classify([120],1,50,0);b=make_grid(1)
        with self.assertRaises(ValueError):merge_full(b,fact_snapshot(a),source_snapshot(a),25,5,0)
        self.assertEqual(b.known_count,0)

    def test_token_includes_source_identity(self):
        self.assertNotEqual(snapshot_token(b'facts',((0,b'plane'),)),
                            snapshot_token(b'facts',((1,b'plane'),)))

    def test_per_source_compression_cache_matches_uncached_snapshot(self):
        a=make_grid(0);b=make_grid(1);a.classify(np.arange(100,800),1,20,0)
        merge_full(b,fact_snapshot(a),source_snapshot(a),25,5,0)
        cache=SimpleNamespace(source_revision=None,source_planes={},source_blobs=())
        first=source_snapshot(b,cache)
        self.assertEqual(first,source_snapshot(b))
        old_blob=dict(first)[0]
        b.classify([920],2,26,1)
        second=source_snapshot(b,cache)
        self.assertEqual(second,source_snapshot(b))
        self.assertIs(dict(second)[0],old_blob)

    def test_repeated_full_content_is_skipped_but_newer_local_semantics_kept(self):
        a=make_grid(0);b=make_grid(1);a.classify(np.arange(100,800),1,20,0)
        class Native:
            received_packets=0
            def receive(self,*args):self.received_packets+=1
        protocol=SimpleNamespace(receive=lambda *args:None)
        owner=SimpleNamespace(identifier=1,_team_size=5,grid=b)
        wire=FullExchangeWire(Native(),protocol,owner)
        facts,sources=fact_snapshot(a),source_snapshot(a)
        import zlib
        meta=zlib.compress(b'{"nodes":[]}')
        native=('team-v2',0,1,(),(),(),(),(),(),())
        shape=(b.rows,b.cols,b.p.resolution,'four-state-v1')
        def packet(seq):return (wire.tag,0,seq,20,shape,facts,sources,meta,native,snapshot_token(facts,sources))
        wire.receive(((None,packet(1)),),25)
        self.assertEqual(b.known_count,700)
        b.classify([120],3,26,1)
        wire.receive(((None,packet(2)),),27)
        self.assertEqual(b.known_count,700);self.assertEqual(b.state.ravel()[120],3)
        self.assertEqual(wire.counts['unchanged_full_snapshot_skipped'],1)


class TransportChecks(unittest.TestCase):
    def communicator(self,agent,x):
        class ProbeCommunicator(Communicator):
            @property
            def position(self):return self.probe_position
        comm=object.__new__(ProbeCommunicator)
        comm._disabled=False;comm._anchor=SimpleNamespace(agent=agent)
        comm._transmission_range=180.;comm._received_messages=[]
        comm.probe_position=pymunk.Vec2d(x,0.)
        return comm

    def test_real_dispatcher_delivers_large_message_in_one_call(self):
        class Agent:pass
        a,b=Agent(),Agent();ca=self.communicator(a,0);cb=self.communicator(b,100)
        a.communicators=[ca];b.communicators=[cb]
        world=SimpleNamespace(agents=[a,b])
        blob=np.random.default_rng(11).bytes(2*1024*1024)
        packet=('probe',blob)
        Playground._transmit_messages(world,{a:{ca:(None,packet)}})
        self.assertEqual(len(cb.received_messages),1)
        self.assertEqual(hashlib.sha256(cb.received_messages[0][1][1]).digest(),hashlib.sha256(blob).digest())

    def test_real_range_and_disabled_devices_still_apply(self):
        a=SimpleNamespace();b=SimpleNamespace();ca=self.communicator(a,0);cb=self.communicator(b,179.)
        self.assertTrue(cb.in_transmission_range(ca));cb.probe_position=pymunk.Vec2d(180.,0.)
        self.assertFalse(cb.in_transmission_range(ca));cb.probe_position=pymunk.Vec2d(100.,0.)
        cb.disable();self.assertIsNone(cb.receive(ca,('test',1)))
        ca.disable();self.assertIsNone(ca.send(('test',1)))

    def test_one_broadcast_epoch_does_not_instantly_relay_two_hops(self):
        class Agent:pass
        a,b,c=Agent(),Agent(),Agent()
        ca,cb,cc=self.communicator(a,0),self.communicator(b,150),self.communicator(c,300)
        for agent,comm in [(a,ca),(b,cb),(c,cc)]:agent.communicators=[comm]
        world=SimpleNamespace(agents=[a,b,c])
        first=('origin-A',b'complete-snapshot')
        Playground._transmit_messages(world,{a:{ca:(None,first)},b:{cb:(None,('origin-B',b'old'))}})
        self.assertTrue(any(p==first for _,p in cb.received_messages))
        self.assertFalse(any(p==first for _,p in cc.received_messages))
        Playground._transmit_messages(world,{b:{cb:(None,first)}})
        self.assertTrue(any(p==first for _,p in cc.received_messages))


if __name__=='__main__':unittest.main()
