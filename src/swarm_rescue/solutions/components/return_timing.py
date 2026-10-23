"""Causal per-agent finish forecast. Score labels and other agents' private state are absent."""
import math
from collections import deque
import numpy as np


def delivery_duration(travel, wait, transfer, relay, pending):
    # Smoothing runs during flight/wait; only residual readiness delays sending.
    return max(float(travel)+float(wait), float(pending))+float(transfer)+float(relay)


class FinishForecast:
    def __init__(self, window):
        self.window=int(window);self.samples=deque(maxlen=24);self.last={};self.next_step=0

    def update(self, now, limit, signals, known, cells, stock, received):
        if now<self.next_step and self.last:return self.last
        self.next_step=now+24;W=self.window;limit=max(now+1,int(limit))
        benefit=max(0.,signals.get('map_gain',0.)+signals.get('buffer_gain',0.))
        self.samples.append((now,benefit,known))
        # Cost in /80 units after the official time-score plateau. This is a
        # forecast of native S1, not a new stopping threshold or .8L return rule.
        cost=max(1e-5,20.*W/limit)
        positive=[x for x in self.samples if x[1]>cost and now-x[0]<=3*W]
        decay=1.
        if len(positive)>1 and positive[-1][0]-positive[0][0]>=W/2:
            slope=math.log(positive[0][1]/positive[-1][1])*W/(positive[-1][0]-positive[0][0])
            decay=float(np.clip(slope,.35,2.))
        tail=W*max(0.,math.log(max(benefit,cost)/cost))/decay
        if not signals:tail=4*W  # explicitly uncertain cold start, not a finish assertion
        remaining=None
        if len(self.samples)>1:
            old=self.samples[0];dt=now-old[0];rate=max(0.,known-old[2])/max(1,dt)
            if rate>0:remaining=max(0.,cells-known)/rate
        if remaining is not None:tail=min(tail,remaining+W)
        bomb_eta=signals.get('task_eta',0.) if signals.get('task_busy') else 0.
        if stock and signals.get('bomb_gain',0.)>cost:bomb_eta=max(bomb_eta,W)
        settle=2*max(24,W//2)
        local_early=max(now+bomb_eta,limit/2,now+.55*tail+settle)
        local_nominal=max(local_early,now+tail+settle+bomb_eta)
        if signals.get('ready'):local_early=now;local_nominal=now+max(24,W//2)
        hard=limit- max(24,int(.03*limit))
        local_early=min(hard,local_early);local_nominal=min(hard,max(local_early,local_nominal))
        # Discount stale plans continuously towards own estimate. The original
        # generation time is never rewritten by a forwarding receiver.
        plans=[]
        for p in received:
            age=now-p['generated'];weight=max(0.,1.-age/(4.*W))
            if weight and p['early']>=now-W:
                plans.append((weight*p['early']+(1-weight)*local_early,
                              weight*p['nominal']+(1-weight)*local_nominal,p['generated']))
        early=min([local_early]+[x[0] for x in plans]);nominal=min([local_nominal]+[x[1] for x in plans])
        self.last=dict(now_step=int(now),last_team_plan_step=max([p['generated'] for p in received],default=None),
            team_finish_early=float(max(now,early)),team_finish_nominal=float(max(now,nominal)),
            local_early=float(local_early),local_nominal=float(local_nominal),benefit_proxy=benefit,
            decay_per_window=decay,remaining_at_recent_rate=remaining,stock=int(stock),model='S1 marginal-rate decay, stale-plan discount')
        return self.last


def latest_departure(now, finish, travel, window, transfer, relay, pending, margin, finish_latest=None):
    """Solve a departure deadline; pre-appointment slack is not travel debt.

    One may keep exploring until departure and let smoothing run in parallel.
    Window end includes enough overlap to finish the estimated transfer.
    """
    contact_by=float(finish)-float(transfer)-float(relay)-float(margin)
    contact_from=float(now)
    if window is not None:
        contact_from=max(contact_from,float(window[0]))
        contact_by=min(contact_by,float(window[1])-float(transfer))
    suggested=contact_by-float(travel)
    if finish_latest is not None:
        contact_by=float(finish_latest)-float(transfer)-float(relay)-float(margin)
        if window is not None:contact_by=min(contact_by,float(window[1])-float(transfer))
    earliest_ready=max(float(now)+float(travel),float(now)+float(pending),contact_from)
    return dict(latest_return_step=suggested,contact_by=contact_by,
        feasible=earliest_ready<=contact_by,earliest_ready=earliest_ready,
        reason=None if earliest_ready<=contact_by else 'WINDOW_OR_DELIVERY_DEADLINE_INFEASIBLE')
