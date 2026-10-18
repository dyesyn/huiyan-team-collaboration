"""V8: only the exploration finish function changes; v7 control is inherited."""
from swarm_rescue.solutions.fused_v7_place_drone import FusedV7PlaceDrone
from swarm_rescue.solutions.components.adaptive_submission import AdaptiveSubmission,MapNovelty


class FusedV8PlaceDrone(FusedV7PlaceDrone):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.qualified_submission=AdaptiveSubmission(int(self.identifier),self._team_size,
            self.grid.width,self.grid.height,self.p.resolution,
            step_limit=self._misc_data.max_timestep_limit,cruise_speed=self.p.cruise_speed)
        self.finish_novelty=MapNovelty(self.grid)
        self.last_submission_decision=None

    def _maybe_submit(self,now):
        if self.removed or self._exploration_map_submission is not None:return
        policy=self.qualified_submission
        self.finish_novelty.update(self.grid,now,force=policy.eligible(self.grid.known_count) and policy.eligible_since is None)
        misc=self._misc_data
        reserve=max(self.p.walltime_reserve,self.p.walltime_reserve_fraction*(misc.max_walltime_limit or 0))
        hard=bool(misc.max_timestep_limit is not None and now>=self.p.emergency_step_fraction*misc.max_timestep_limit
            or misc.max_walltime_limit is not None and self.elapsed_walltime>=misc.max_walltime_limit-reserve)
        active=self.missions.active
        busy=(self.pending_pulse is not None or active is not None and active.status=='active'
              and active.task.kind in ('placement','handoff'))
        reason=policy.decide(now,self.grid.known_count,hard=hard,own_inventory=self.carried_bombs_count(),
            team_empty=all(i in self.radio.zero_inventory for i in range(self._team_size)),task_busy=busy,
            wall_patches=self.finish_novelty.wall,correction_patches=self.finish_novelty.corrections,
            remote_new=self.grid.remote_new)
        state=policy.last
        decision=(state['eligible'],state['decision'],state['quiet'],state['hard'])
        if now%50==0 or reason or decision!=self.last_submission_decision:
            self.submission_trace.append(dict(**state,reason=reason))
        self.last_submission_decision=decision
        if reason:
            self.end_reason=reason
            self.submit_exploration_map(self._build_submission_grid())

    def diagnostics(self):
        result=super().diagnostics();policy=self.qualified_submission
        result['fusion_v8']=dict(window=policy.window,max_delay=policy.max_delay,
            first_eligible_step=policy.first_eligible_step,checks=list(policy.checks),
            novel_wall_patches=self.finish_novelty.wall,corrected_patches=self.finish_novelty.corrections,
            last_decision=policy.last)
        return result
