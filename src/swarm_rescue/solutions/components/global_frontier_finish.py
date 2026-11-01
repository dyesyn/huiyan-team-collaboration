"""Independent global-map finish features and multi-horizon net-value decision."""
from collections import deque
import numpy as np
from swarm_rescue.solutions.components.full_map_frontier import FullMapFrontier
INTERVAL=50
WINDOW=200
HORIZONS=(200,400)
FEATURES=('new_known_pp','wall_gain_pp','wall_loss_pp','global_visible_unknown_pp','global_frontier_pp','known_pp')

def information_rank(identifier,known,records):
    reports={int(identifier):int(known)}
    for r in records:
        if r[5]:reports[int(r[0])]=int(r[4])
    candidate=min(reports,key=lambda sid:(-reports[sid],sid))
    return dict(candidate=candidate,own_known=int(known),best_reported_known=reports[candidate],
                reported_gap=max(0,reports[candidate]-known),reported_peers=len(reports)-1)

class FinishTracker:
    def __init__(self,width,height,resolution,ray_range):
        self.descriptor=FullMapFrontier(width,height,resolution,ray_range);self.history=deque();self.last=None

    def update(self,step,state):
        if self.last is not None and step-self.last['step']<INTERVAL:return self.last
        while len(self.history)>1 and self.history[1][0]<=step-WINDOW:self.history.popleft()
        old=self.history[0] if self.history else (step,state)
        summary=self.descriptor.extract(state);weights=self.descriptor.weights
        features=[float(weights[(old[1]==0)&(state!=0)].sum()),float(weights[(old[1]!=2)&(state==2)].sum()),
                  float(weights[(old[1]==2)&(state!=2)].sum()),summary['visible_unknown_pp'],summary['frontier_pp'],summary['known_pp']]
        self.last=dict(step=int(step),history_span=int(step-old[0]),features=features,global_frontier=summary)
        self.history.append((int(step),state.copy()))
        return self.last

def time_cost_map_pp(step,limit,horizon):
    def score(t):return 100*max(0.,min(1.,2*(limit-t)/limit))
    return .2*(score(step)-score(min(limit,step+horizon)))

def predict(model,features):
    vector=(np.asarray(features)-np.asarray(model['center']))/np.asarray(model['scale'])
    return {int(h):float(head['intercept']+vector@np.asarray(head['coefficients'])) for h,head in model['heads'].items()}

class FinishState:
    def __init__(self,model):self.model=model;self.last_step=None;self.last={};self.quiet=0;self.ready=False
    def update(self,sample,limit,eligible):
        t=sample['step']
        if self.last_step==t:return self.last
        self.last_step=t
        predicted=predict(self.model,sample['features']) if sample['history_span']>=WINDOW else {}
        net={h:v-time_cost_map_pp(t,limit,h) for h,v in predicted.items() if t+h<=limit}
        maximum=max(net.values()) if net else None
        low=bool(eligible and maximum is not None and maximum<=self.model['threshold_pp'])
        self.quiet=self.quiet+1 if low else 0;self.ready=self.quiet>=self.model['persistence']
        self.last=dict(step=t,history_span=sample['history_span'],features=list(sample['features']),
            global_frontier=sample['global_frontier'],predicted_map_gain_pp=predicted,net_pp=net,max_net_pp=maximum,
            threshold_pp=self.model['threshold_pp'],eligible=bool(eligible),quiet=self.quiet,ready=self.ready)
        return self.last
