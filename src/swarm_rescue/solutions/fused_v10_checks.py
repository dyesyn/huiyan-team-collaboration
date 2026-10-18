"""Map event scheduling and unchanged maturity/qualification contracts."""
from collections import Counter
import unittest
import numpy as np

from swarm_rescue.solutions.components.fair_map_radio import FairMapRadio
from swarm_rescue.solutions.components.four_state_radio import FourStateRadio
from swarm_rescue.solutions.components.probability_mapping import ProbabilityMapping
from swarm_rescue.solutions.components.adaptive_submission import AdaptiveSubmission
from swarm_rescue.solutions.team_parameters import DEFAULTS
from swarm_rescue.solutions.team_evidence import WallEvidence


def radio(sid=0,kind=FairMapRadio):
    g=ProbabilityMapping((1660,1122),DEFAULTS);g.identifier=sid
    return kind(sid,g,DEFAULTS,WallEvidence(sid,g,DEFAULTS,5),5)


def seed_backlog(r):
    for sid in range(1,5):
        tiles={t:r.grid.tile(t) for t in range(400)}
        r.events[sid]=(1,400,tiles);r._enqueue(sid,1,tiles)
    r.grid.state[:]=1;r.grid.known_count=r.grid.cell_count
    r._originate(10)


class Checks(unittest.TestCase):
    def test_latest_local_event_is_served_in_first_packet_under_relay_backlog(self):
        old=radio(kind=FourStateRadio);new=radio()
        for r in (old,new):seed_backlog(r);r.prepare(12,(0,0),2,force=True)
        self.assertFalse(any(s==0 for s,_,_,_ in old.outgoing[6]))
        counts=Counter({s:len(ts) for s,_,_,ts in new.outgoing[6]})
        self.assertEqual(counts[0],3);self.assertEqual(sum(counts.values()),6)
        self.assertEqual(new.own_first_delay[-1]['delay'],2)
        self.assertEqual(new.scheduler_counts['local_pending_without_service'],0)

    def test_each_relay_gets_service_and_queue_remains_unique(self):
        r=radio();seed_backlog(r);served=Counter()
        for now in range(12,28,2):
            r.prepare(now,(0,0),2,force=True)
            for s,_,_,tiles in r.outgoing[6]:served[s]+=len(tiles)
            self.assertEqual(set(r.pending),r.queued)
            self.assertEqual(len(r.pending),len(r.queued))
        self.assertGreaterEqual(served[0],24)
        self.assertTrue(all(served[i]>0 for i in range(1,5)))

    def test_origination_inside_prepare_also_bypasses_old_retries(self):
        r=radio();seed_backlog(r)
        r.grid.local_new=1000;r.evidence.local_new=1000;r.last_event=-1000
        r.prepare(20,(0,0),2,force=True)
        self.assertEqual(r.own_event,2)
        self.assertTrue(any(s==0 and q==2 for s,q,_,_ in r.outgoing[6]))
        self.assertFalse(any(s==0 and q==1 for s,q,_ in r.pending))

    def test_fallback_when_only_one_source_is_available_uses_full_packet(self):
        r=radio();r.grid.state[:]=1;r.grid.known_count=r.grid.cell_count;r._originate(10)
        r.prepare(12,(0,0),2,force=True)
        self.assertEqual(sum(len(ts) for _,_,_,ts in r.outgoing[6]),6)
        self.assertEqual(len(r.outgoing),10);self.assertEqual(r.outgoing[9][-1],'four-state-v1')

    def test_legacy_four_state_peer_accepts_new_packets_and_reconnects(self):
        a=radio();b=radio(1,FourStateRadio);c=radio(2)
        a.grid.classify([2440],3,10,0);a._originate(10);a.prepare(12,(0,0),0,force=True)
        packet=a.message();b.receive(((None,packet),),13);known=b.grid.known_count
        b.receive(((None,packet),),14);self.assertEqual(b.grid.known_count,known)
        self.assertEqual(b.grid.state.flat[2440],3)
        b.prepare(200,(0,0),0,force=True);c.receive(((None,b.message()),),201)
        self.assertEqual(c.grid.state.flat[2440],3);self.assertEqual(c.grid.semantic_stamp.flat[2440],11)
        self.assertFalse(c.grid.log_odds.any())
        self.assertEqual(int(c.grid.submission().sum()),0)

    def test_observations_do_not_bypass_qualification_and_actual_deadline_is_bounded(self):
        for sid in range(5):
            p=AdaptiveSubmission(sid,5,1660,1122,8,step_limit=5000)
            for now in range(3000,3400):
                self.assertIsNone(p.decide(now,p.required-1,team_empty=True))
            replies=[now for now in range(4650,4660) if p.decide(now,100,hard=True)]
            self.assertEqual(len(replies),1)
        g=ProbabilityMapping((640,480),DEFAULTS)
        g.accumulate(np.array([2440]),np.array([2]),(0,0),0.,0,0)
        self.assertEqual(g.state.flat[2440],0);self.assertEqual(g.known_count,0)


if __name__=='__main__':unittest.main()
