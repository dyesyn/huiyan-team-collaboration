"""Experiment adapter: changes finish only; no reads of navigation frontier state."""
from collections import deque
import time
from copy import deepcopy
from swarm_rescue.solutions.components.global_frontier_finish import FinishTracker,FinishState,information_rank
from swarm_rescue.solutions.global_finish_profile import MODEL
from swarm_rescue.solutions.unified_frontier_drone import UnifiedFrontierDrone
from swarm_rescue.simulation.utils.constants import MAX_RANGE_LIDAR_SENSOR

class GlobalFrontierFinishDrone(UnifiedFrontierDrone):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.finish_model=deepcopy(MODEL)
        self.finish_tracker=FinishTracker(self.grid.width,self.grid.height,self.p.resolution,MAX_RANGE_LIDAR_SENSOR)
        self.finish_state=FinishState(self.finish_model)
        self.finish_trace=deque(maxlen=512);self.finish_times=[];self.old_shadow_attempt=None

    def _maybe_submit(self,now):
        if self.removed or self._exploration_map_submission is not None:return
        start=time.perf_counter()
        try:self._full_map_maybe_submit(now)
        finally:self.finish_times.append(time.perf_counter()-start)

    def _full_map_maybe_submit(self,now):
        policy=self.qualified_submission;misc=self._misc_data
        self.finish_novelty.update(self.grid,now,force=policy.eligible(self.grid.known_count) and policy.eligible_since is None)
        reserve=max(self.p.walltime_reserve,self.p.walltime_reserve_fraction*(misc.max_walltime_limit or 0))
        hard=bool(misc.max_timestep_limit is not None and now>=self.p.emergency_step_fraction*misc.max_timestep_limit
                  or misc.max_walltime_limit is not None and self.elapsed_walltime>=misc.max_walltime_limit-reserve)
        if hard:
            policy.attempted=False
            return super()._maybe_submit(now)
        active=self.missions.active
        busy=bool(self.pending_pulse is not None or active is not None and active.status=='active' and active.task.kind in ('placement','handoff'))
        empty=all(i in self.radio.zero_inventory for i in range(self._team_size))
        old=policy.decide(now,self.grid.known_count,hard=False,own_inventory=self.carried_bombs_count(),team_empty=empty,task_busy=busy,
            wall_patches=self.finish_novelty.wall,correction_patches=self.finish_novelty.corrections,remote_new=self.grid.remote_new)
        if old and self.old_shadow_attempt is None:self.old_shadow_attempt=dict(step=int(now),reason=old)
        policy.attempted=False
        stock_ready=bool(empty and self.carried_bombs_count()==0 and not busy)
        rank=information_rank(self.identifier,self.grid.known_count,self.radio.peers.values())
        if now%50==0:
            sample=self.finish_tracker.update(now,self.grid.state)
            forecast=self.finish_state.update(sample,misc.max_timestep_limit,stock_ready)
            # Include received source times in diagnostics, never fabricate freshness.
            self.finish_trace.append(dict(**forecast,information_rank=rank,
                peer_reports=[dict(id=r[0],step=r[1],known=r[4],active=r[5]) for r in self.radio.peers.values()]))
        slot=(now//2)%self._team_size==int(self.identifier)
        if stock_ready and self.finish_state.ready and rank['candidate']==int(self.identifier) and slot:
            self.end_reason='independent full-map frontier net-gain cutoff'
            self.submit_exploration_map(self._build_submission_grid())

    def diagnostics(self):
        result=super().diagnostics()
        result['global_frontier_finish']=dict(model=self.finish_model,trace=list(self.finish_trace),old_shadow_attempt=self.old_shadow_attempt,
            direct_timing_seconds=self.finish_times,descriptor_independent_of_navigation=True,
            information_guard='all actually received last-active reports, with original source times; hard fallback bounds stale deferral',
            navigation_and_message_format_unchanged=True)
        return result
