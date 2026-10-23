"""S1/S2/S3 only: finish decision and pending-scan planning interfaces."""
import time
from swarm_rescue.solutions.components.marginal_finish import MarginalFinish
from swarm_rescue.solutions.components.temporary_exploration import (
    TemporaryMapInput,FrontierViewAdapter,RouterViewAdapter)


def experiment_class(base,variant):
    dynamic = variant in ('S1','S3')
    temporary = variant in ('S2','S3')
    class LiveMap(TemporaryMapInput,base.MAP_CLASS):
        pass
    class Experiment(base):
        MAP_CLASS = LiveMap if temporary else base.MAP_CLASS

        def __init__(self,**kw):
            super().__init__(**kw)
            self.marginal_finish = MarginalFinish(self.grid,self.p) if dynamic else None
            self.dynamic_last = {}
            self.dynamic_checks = []
            if temporary:
                self.frontiers = FrontierViewAdapter(self.frontiers)
                self.router = RouterViewAdapter(self.router)

        def _motion_command(self,obs,now,angles,sites):
            self._finish_observation = obs
            return super()._motion_command(obs,now,angles,sites)

        def _maybe_submit(self,now):
            if not dynamic:
                return super()._maybe_submit(now)
            if self.removed or self._exploration_map_submission is not None:
                return
            start = time.perf_counter()
            misc = self._misc_data
            reserve = max(self.p.walltime_reserve,self.p.walltime_reserve_fraction*(misc.max_walltime_limit or 0))
            hard = bool(misc.max_timestep_limit is not None and now>=self.p.emergency_step_fraction*misc.max_timestep_limit
                or misc.max_walltime_limit is not None and self.elapsed_walltime>=misc.max_walltime_limit-reserve)
            reason = self.marginal_finish.decide(self,now,hard)
            self.dynamic_last = self.marginal_finish.last
            self.dynamic_checks = self.marginal_finish.checks
            if now%48==0 or reason:
                self.submission_trace.append(dict(**self.dynamic_last,reason=reason))
            if reason:
                self.end_reason = reason
                self.submit_exploration_map(self._build_submission_grid())
            self._record_time('dynamic_finish',start)

        def diagnostics(self):
            d = super().diagnostics()
            d['dynamic_finish'] = dict(enabled=dynamic,last=self.dynamic_last)
            d['temporary_exploration'] = dict(enabled=temporary,last=self.grid.temporary.last if temporary else {})
            return d
    Experiment.__name__ = 'Integrated'+variant+'Drone'
    return Experiment
