"""Adaptive stop checks: sustained novelty, noise, cap, semantics and deadlines."""
import unittest
from types import SimpleNamespace as NS
import json
import numpy as np
from swarm_rescue.solutions.components.adaptive_submission import AdaptiveSubmission,MapNovelty


def policy(sid=0,width=1250,height=800,T=2000):
    return AdaptiveSubmission(sid,5,width,height,8,step_limit=T)


class Checks(unittest.TestCase):
    def test_97_is_eligibility_not_immediate_submission(self):
        p=policy();known=p.required
        self.assertIsNone(p.decide(900,known,team_empty=True))
        for now in range(901,1020):self.assertIsNone(p.decide(now,known,team_empty=True))
        answers=[now for now in range(1020,1070) if p.decide(now,known,team_empty=True)]
        self.assertEqual(answers,[1030]);self.assertEqual(p.last['minimum_ratio'],.97)
        json.dumps(p.last);json.dumps(list(p.checks))

    def test_below_qualification_cannot_stop_except_deadline(self):
        p=policy()
        for now in range(400,1800):self.assertIsNone(p.decide(now,p.required-1,team_empty=True))
        self.assertIsNotNone(p.decide(1860,0,hard=True,own_inventory=2,task_busy=True))

    def test_persistent_real_novelty_continues_but_single_updates_do_not_reset_cap(self):
        p=policy();start=900
        accepted=[]
        for now in range(start,start+p.max_delay+10):
            # High distinct patch gain keeps the proxy positive, not the clock.
            answer=p.decide(now,p.required,wall_patches=10*(now-start),team_empty=True)
            if answer:accepted.append((now,answer))
        self.assertEqual(accepted,[(1070,'adaptive maximum delay')])
        self.assertEqual(p.eligible_since,start)

    def test_brief_gap_is_not_two_quiet_windows(self):
        p=policy();known=p.required
        for now in range(900,1010):
            patches=0 if now<990 else 100
            self.assertIsNone(p.decide(now,known,wall_patches=patches,team_empty=True))
        self.assertFalse(p.stop_ready)

    def test_geometry_scales_window_and_official_budget_sets_exact_time_cost(self):
        self.assertEqual([policy().window,policy(width=1660,height=1122,T=5000).window,
                          policy(width=1200,height=1200,T=7200).window],[84,120,108])
        self.assertEqual(policy().time_cost(100,600,2000),0)
        self.assertAlmostEqual(policy().time_cost(590,800,2000),1.42857,places=4)
        self.assertAlmostEqual(policy().time_cost(590,2000,2000),10.,places=6)

    def test_repeated_wall_refresh_is_not_new_evidence_and_nonwall_is_not_wall(self):
        g=NS(rows=10,cols=10,state=np.zeros((10,10),np.uint8));n=MapNovelty(g)
        g.state[1,1]=2;n.update(g,0);self.assertEqual(n.wall,1)
        g.state[1,2]=2;n.update(g,12);self.assertEqual(n.wall,1)
        g.state[1,1]=3;n.update(g,24);self.assertEqual(n.corrections,1)
        n.update(g,36);self.assertEqual(n.corrections,1)
        g.state[8,8]=3;n.update(g,48);self.assertEqual(n.wall,1)

    def test_all_ids_keep_slots_resources_are_bounded_and_no_repeat_submission(self):
        for sid in range(5):
            p=policy(sid);answers=[]
            for now in range(900,1090):
                if p.decide(now,p.required,own_inventory=2,task_busy=True):answers.append(now)
            self.assertEqual(len(answers),1)
            self.assertLessEqual(answers[0],900+p.max_delay+9)
            self.assertTrue(p.attempted)


if __name__=='__main__':unittest.main()
