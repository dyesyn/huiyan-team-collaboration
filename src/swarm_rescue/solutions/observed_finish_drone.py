"""Lower observation requirements for submission; original facts/bombs retained."""
from swarm_rescue.solutions.boundary_reactive_drone import BoundaryReactiveDrone
from swarm_rescue.solutions.components.observed_finish import ObservedFinishPlanner, observed_finish


class ObservedFinishDrone(BoundaryReactiveDrone):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.boundary=ObservedFinishPlanner(int(self.identifier))
        self.swarm_planner=self.boundary

    def _boundary_inputs(self, obs, now, angles):
        result=super()._boundary_inputs(obs,now,angles)
        self.boundary.update_completion(self.grid,now)
        return result

    def _completion_certificate(self):
        return observed_finish(self.grid)

    def _submit_boundary(self, now, reason):
        if reason.startswith('observed boundary closure'):
            reason='noise-tolerant observed completion (operational, not exact certificate)'
        return super()._submit_boundary(now,reason)

    def diagnostics(self):
        result=super().diagnostics()
        result['version']='observed-finish-v1'
        result['operational_completion']=self._completion_certificate()
        return result
