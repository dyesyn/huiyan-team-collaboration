"""Absolute known-cell eligibility and bounded resource/task settlement for v7."""
import math

from swarm_rescue.solutions.components.full_knowledge_submission import FullKnowledgeSubmission


class RatioSubmission(FullKnowledgeSubmission):
    def __init__(self,*args,minimum_ratio=.98,stock_grace_steps=120,task_grace_steps=24):
        super().__init__(*args)
        if not math.isfinite(minimum_ratio) or not 0<minimum_ratio<=1:
            raise ValueError('minimum_ratio must be finite and in (0, 1]')
        if stock_grace_steps<0 or task_grace_steps<0:raise ValueError('negative settlement budget')
        self.minimum_ratio=float(minimum_ratio)
        self.required=math.ceil(self.minimum_ratio*self.total)
        self.stock_grace_steps=stock_grace_steps
        self.task_grace_steps=task_grace_steps
        self.eligible_since=None
        self.first_eligible_step=None

    def eligible(self,known):
        return known>=self.required

    def decide(self,now,known,peers=(),requested=True,hard=False,urgent=False,
               own_inventory=0,team_empty=False,task_busy=False):
        eligible=self.eligible(known)
        if eligible:
            if self.eligible_since is None:self.eligible_since=now
            if self.first_eligible_step is None:self.first_eligible_step=now
        else:self.eligible_since=None
        age=0 if self.eligible_since is None else now-self.eligible_since
        stock_ready=(own_inventory<=0 and team_empty) or age>=self.stock_grace_steps
        task_ready=not task_busy or age>=self.task_grace_steps
        slot=(now//2)%self.team_size==self.identifier
        decision=('already_submitted' if self.attempted else
                  'actual_deadline' if hard or urgent else
                  'below_absolute_threshold' if not eligible else
                  'stock_settlement' if not stock_ready else
                  'task_settlement' if not task_ready else
                  'slot_wait' if not slot else 'ready')
        self.last=dict(step=int(now),known=int(known),total=self.total,required=self.required,
            known_ratio=known/self.total,minimum_ratio=self.minimum_ratio,eligible=eligible,
            eligible_since=self.eligible_since,eligible_age=int(age),slot=slot,hard=bool(hard or urgent),
            own_inventory=int(own_inventory),team_empty=bool(team_empty),task_busy=bool(task_busy),
            stock_ready=bool(stock_ready),task_ready=bool(task_ready),decision=decision)
        if self.attempted or not slot:return None
        if hard or urgent:reason='ordered actual deadline fallback'
        elif eligible and stock_ready and task_ready:reason='absolute ratio autonomous submission'
        else:return None
        self.attempted=True
        return reason
