"""Original S1 + source trace + autonomous timed information return (isolated experiment)."""
import time
from swarm_rescue.solutions.integrated_drone import IntegratedDrone
from swarm_rescue.solutions.finish_experiment import experiment_class
from swarm_rescue.solutions.components.source_support import SourceTraceMap
from swarm_rescue.solutions.components.source_group_radio import SourceGroupRadio
from swarm_rescue.solutions.components.timed_group_network import TimedGroupNetwork
from swarm_rescue.solutions.components.autonomous_return import AutonomousReturn,ReturnTaskArbiter

S1Base=experiment_class(IntegratedDrone,'S1')
class ReturnMap(SourceTraceMap,S1Base.MAP_CLASS):pass

class S1AutonomousReturnDrone(S1Base):
    MAP_CLASS=ReturnMap
    def __init__(self,**kw):
        super().__init__(**kw)
        self.source_network=TimedGroupNetwork(self)
        self.radio=SourceGroupRadio(self.radio,self.source_network)
        self.return_flow=AutonomousReturn(self,self.source_network)
        # Passive export hook only; there is NO old SourceCoordination controller.
        self.source_coord=self.return_flow
        self.missions=ReturnTaskArbiter(self.missions,self.return_flow)

    def _motion_command(self,obs,now,angles,sites):
        mark=time.perf_counter();self.return_flow.update(obs,now);self._record_time('return_coordination',mark)
        command=super()._motion_command(obs,now,angles,sites)
        self.return_flow.arbitrate(now)
        return command

    def _placement_task_impl(self,obs,now):
        # Do not start a NEW placement mission behind an already committed
        # return. Existing placement always finishes before a return can start.
        if self.return_flow.active is not None and self.return_flow.active['key'] is not None:
            return ()
        return super()._placement_task_impl(obs,now)

    def _maybe_submit(self,now):
        if self.removed or self._exploration_map_submission is not None:return
        mark=time.perf_counter();misc=self._misc_data
        reserve=max(self.p.walltime_reserve,self.p.walltime_reserve_fraction*(misc.max_walltime_limit or 0))
        hard=bool(misc.max_timestep_limit is not None and now>=self.p.emergency_step_fraction*misc.max_timestep_limit
            or misc.max_walltime_limit is not None and self.elapsed_walltime>=misc.max_walltime_limit-reserve)
        reason=self.marginal_finish.decide(self,now,hard)
        self.dynamic_last=self.marginal_finish.last;self.dynamic_checks=self.marginal_finish.checks
        if reason and not hard and self.return_flow.gate(now):
            self.marginal_finish.attempted=False;reason=None
        if now%48==0 or reason:self.submission_trace.append({**self.dynamic_last,'reason':reason})
        if reason:
            output=self._build_submission_grid()
            status=self.grid.origin_support.status(now);status.update(self.grid.origin_support.areas(now,True))
            self.return_flow.log('submit',now,reason=reason,source_status=status)
            self.end_reason=reason;self.submit_exploration_map(output)
        self._record_time('return_finish',mark)

    def diagnostics(self):
        out=super().diagnostics()
        out['source_support']=self.grid.origin_support.status(int(self.elapsed_timestep))
        out['autonomous_return']=dict(state=self.return_flow.state,time_state=self.return_flow.time_state,
            active=self.return_flow.active,finished=self.return_flow.finished,counts=dict(self.source_network.counts),
            groups=list(self.source_network.groups.values()))
        return out
