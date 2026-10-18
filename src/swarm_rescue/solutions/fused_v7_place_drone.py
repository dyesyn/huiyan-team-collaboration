"""V7 only changes submission eligibility/timing; all v6 control is inherited."""
from swarm_rescue.solutions.fused_v6_place_drone import FusedV6PlaceDrone
from swarm_rescue.solutions.components.ratio_submission import RatioSubmission


class FusedV7PlaceDrone(FusedV6PlaceDrone):
    def __init__(self,submission_ratio=.98,**kwargs):
        super().__init__(**kwargs)
        self.qualified_submission=RatioSubmission(int(self.identifier),self._team_size,
            self.grid.width,self.grid.height,self.p.resolution,minimum_ratio=submission_ratio)
        self.last_submission_decision=None

    def _maybe_submit(self,now):
        if self.removed or self._exploration_map_submission is not None:return
        misc=self._misc_data
        reserve=max(self.p.walltime_reserve,self.p.walltime_reserve_fraction*(misc.max_walltime_limit or 0))
        hard=bool(misc.max_timestep_limit is not None and now>=self.p.emergency_step_fraction*misc.max_timestep_limit
            or misc.max_walltime_limit is not None and self.elapsed_walltime>=misc.max_walltime_limit-reserve)
        active=self.missions.active
        busy=(self.pending_pulse is not None or active is not None and active.status=='active'
              and active.task.kind in ('placement','handoff'))
        reason=self.qualified_submission.decide(now,self.grid.known_count,hard=hard,
            own_inventory=self.carried_bombs_count(),
            team_empty=all(i in self.radio.zero_inventory for i in range(self._team_size)),task_busy=busy)
        state=self.qualified_submission.last
        decision=(state['eligible'],state['stock_ready'],state['task_ready'],state['hard'])
        if now%50==0 or reason or decision!=self.last_submission_decision:
            self.submission_trace.append(dict(**state,reason=reason))
        self.last_submission_decision=decision
        if reason:
            self.end_reason=reason
            self.submit_exploration_map(self._build_submission_grid())

    def diagnostics(self):
        result=super().diagnostics()
        policy=self.qualified_submission
        result['fusion_v6']['final_eligibility']=policy.eligible(self.grid.known_count)
        result['fusion_v7']=dict(minimum_ratio=policy.minimum_ratio,required_cells=policy.required,
            first_eligible_step=policy.first_eligible_step,stock_grace_steps=policy.stock_grace_steps,
            task_grace_steps=policy.task_grace_steps,last_decision=policy.last)
        return result
