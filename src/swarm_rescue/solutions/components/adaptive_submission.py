"""Bounded finish decisions from legal map novelty and the official time budget.

The gain proxy is an intentionally simple normalized novelty measure, not a
predicted official map score. No map ID, truth, learned model or team oracle.
"""
from collections import deque
import math
import numpy as np

from swarm_rescue.solutions.components.ratio_submission import RatioSubmission

# Official red-team rule (semifinal): full time marks at or below this
# fraction of the step limit, zero at the limit.
TIME_BEST_RATIO = .3


class MapNovelty:
    """Unique 32px wall patches suppress repeated ray/timestamp refresh noise."""
    def __init__(self,grid):
        self.shape=((grid.rows+3)//4,(grid.cols+3)//4)
        self.seen_wall=np.zeros(self.shape,bool)
        self.seen_correction=np.zeros(self.shape,bool)
        self.ever_wall_cells=np.zeros_like(grid.state,dtype=bool)
        self.last_step=-10000;self.wall=0;self.corrections=0

    def update(self,grid,now,force=False):
        if not force and now-self.last_step<12:return
        self.last_step=now
        state=np.pad(grid.state,((0,(-grid.rows)%4),(0,(-grid.cols)%4)))
        pooled=state.reshape(self.shape[0],4,self.shape[1],4)
        walls=(pooled==2).any(axis=(1,3))
        corrected_cells=(grid.state==3)&self.ever_wall_cells
        self.ever_wall_cells|=(grid.state==2)
        corrected=np.pad(corrected_cells,((0,(-grid.rows)%4),(0,(-grid.cols)%4))).reshape(pooled.shape).any(axis=(1,3))
        self.wall+=int(np.count_nonzero(walls&~self.seen_wall))
        self.seen_wall|=walls
        corrected &= ~self.seen_correction
        self.corrections+=int(np.count_nonzero(corrected));self.seen_correction|=corrected


class AdaptiveSubmission(RatioSubmission):
    def __init__(self,*args,step_limit,cruise_speed=2.8):
        super().__init__(*args,minimum_ratio=.97)
        _,_,width,height,_=args
        self.step_limit=step_limit
        # A quarter of a map-length traversal; scale only the evidence window,
        # never claim that the optimal completion time scales with map area.
        self.window=int(np.clip(12*round(math.sqrt(width*height)/(4*max(.1,cruise_speed)*12)),48,144))
        limit=step_limit or 8*self.window
        self.max_delay=int(max(2*self.window,min(4*self.window,.08*limit)))
        self.patch_count=math.ceil(math.ceil(width/args[4])/4)*math.ceil(math.ceil(height/args[4])/4)
        self.anchor=None;self.next_check=None;self.quiet=0;self.stop_ready=False
        self.checks=deque(maxlen=32)

    @staticmethod
    def time_cost(start,end,limit):
        """Score points lost to elapsed steps beyond the full-score line.

        The engine pays full time marks up to ``TIME_BEST_RATIO * limit`` and
        zero at the limit, so the marginal cost is ``10 / ((1 - ratio) * limit)``
        points per step (time carries 10% of the round). The semifinal rule
        moved the line from 0.5 to 0.3; keeping 0.5 here would treat a whole
        stretch that now costs points as free.
        """
        if not limit or limit<=0:return 0.
        return (10./(1-TIME_BEST_RATIO))*max(0.,end-max(start,TIME_BEST_RATIO*limit))/limit

    def decide(self,now,known,peers=(),requested=True,hard=False,urgent=False,
               own_inventory=0,team_empty=False,task_busy=False,
               wall_patches=0,correction_patches=0,remote_new=0):
        eligible=self.eligible(known)
        sample=(int(now),int(known),int(wall_patches),int(correction_patches),int(remote_new))
        if eligible and self.eligible_since is None:
            self.eligible_since=now
            if self.first_eligible_step is None:self.first_eligible_step=now
            self.anchor=sample;self.next_check=now+self.window;self.quiet=0;self.stop_ready=False
        elif not eligible:
            self.eligible_since=None;self.anchor=None;self.stop_ready=False;self.quiet=0
        age=0 if self.eligible_since is None else now-self.eligible_since
        if eligible and not self.stop_ready and now>=self.next_check:
            # Overlapping W-length checks every W/2: two low-gain windows
            # prevent a brief communication/safety pause from ending a run.
            history=getattr(self,'history',())
            candidates=[a for a in history if self.eligible_since<=a[0]<=now-self.window]
            old=candidates[-1] if candidates else self.anchor
            known_gain=max(0,known-old[1])
            wall_gain=max(0,wall_patches-old[2])+max(0,correction_patches-old[3])
            proxy=50*(known_gain/self.total+wall_gain/self.patch_count)
            cost=self.time_cost(old[0],now,self.step_limit)
            low=proxy<=cost+1e-9
            self.quiet=self.quiet+1 if low else 0
            self.checks.append(dict(step=int(now),from_step=old[0],known_gain=known_gain,
                wall_patch_gain=wall_gain,remote_gain=max(0,remote_new-old[4]),proxy=proxy,time_cost=cost,low=low,quiet=self.quiet))
            self.stop_ready=self.quiet>=2
            self.next_check=now+max(12,self.window//2)
        if not hasattr(self,'history'):self.history=deque(maxlen=512)
        if not self.history or now-self.history[-1][0]>=12:self.history.append(sample)
        capped=eligible and age>=self.max_delay
        stock_ready=(own_inventory<=0 and team_empty) or age>=self.stock_grace_steps
        task_ready=not task_busy or age>=self.task_grace_steps
        slot=(now//2)%self.team_size==self.identifier
        decision=('already_submitted' if self.attempted else 'actual_deadline' if hard or urgent else
            'below_absolute_threshold' if not eligible else 'stock_settlement' if not stock_ready else
            'task_settlement' if not task_ready else 'continued_gain' if not (self.stop_ready or capped) else
            'slot_wait' if not slot else 'delay_cap' if capped else 'saturated')
        self.last=dict(step=int(now),known=int(known),total=self.total,required=self.required,
            known_ratio=known/self.total,minimum_ratio=self.minimum_ratio,eligible=eligible,eligible_since=self.eligible_since,
            eligible_age=int(age),slot=slot,hard=bool(hard or urgent),own_inventory=int(own_inventory),team_empty=bool(team_empty),
            task_busy=bool(task_busy),stock_ready=bool(stock_ready),task_ready=bool(task_ready),window=self.window,
            max_delay=self.max_delay,quiet=self.quiet,stop_ready=bool(self.stop_ready),capped=bool(capped),decision=decision,
            wall_patches=int(wall_patches),correction_patches=int(correction_patches),remote_new=int(remote_new))
        if self.attempted or not slot:return None
        if hard or urgent:reason='ordered actual deadline fallback'
        elif eligible and stock_ready and task_ready and (self.stop_ready or capped):
            reason='adaptive maximum delay' if capped else 'adaptive exploration saturation'
        else:return None
        self.attempted=True
        return reason
