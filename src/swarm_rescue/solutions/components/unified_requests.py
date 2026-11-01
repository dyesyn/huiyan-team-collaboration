"""Public immutable goals; no evaluator geometry or future task manifest."""
from dataclasses import dataclass

@dataclass(frozen=True)
class PublicRequest:
    identifier: str
    target: tuple
    wall_anchor: tuple
    issued_step: int
    deadline_step: int
    tolerance: float = 14.

    def __post_init__(self):
        import math
        if not self.identifier or len(self.target)!=2 or len(self.wall_anchor)!=2 or not all(math.isfinite(x) for x in (*self.target,*self.wall_anchor)):
            raise ValueError('invalid public request')
        if not 0<=self.issued_step<self.deadline_step or self.tolerance<=0:raise ValueError('invalid public clock/tolerance')
        object.__setattr__(self,'target',tuple(self.target))
        object.__setattr__(self,'wall_anchor',tuple(self.wall_anchor))

class MissionInput:
    def __init__(self,goal):
        self.goal=None if goal is None else tuple(goal)
        self.requests=()

    def deliver(self,request):
        if any(x.identifier==request.identifier for x in self.requests):raise ValueError('duplicate task ID')
        self.requests=(*self.requests,request)
