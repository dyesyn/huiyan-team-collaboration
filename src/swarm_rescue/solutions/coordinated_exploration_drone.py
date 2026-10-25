"""Opt-in staffing: only existing Frontier rankings and native claims change."""
from swarm_rescue.solutions.components.exploration_coordination import ExplorationCoordinator
from swarm_rescue.solutions.release_parameters import RELEASE_PARAMETERS


def with_exploration_coordination(base,enabled=True):
    if not enabled:return base

    class CoordinatedDrone(base):
        def __init__(self,**kwargs):
            super().__init__(**kwargs)
            self.exploration_coordination=ExplorationCoordinator(self)
            old=self.planner
            class CoordinatedPlanner(type(old)):
                def _rank_candidates(planner,candidates,search,position,heading,now):
                    ranked=super()._rank_candidates(candidates,search,position,heading,now)
                    return self.exploration_coordination.rank(planner,ranked,search,position,now)
            self.planner=CoordinatedPlanner(int(self.identifier),self.wall_value,
                self.PLANNER_PARAMETERS,self._direction_preference)
            self.planner.review=self.wall_review;self.planner.regional=self.regional
            for key in RELEASE_PARAMETERS.values()['planner']:
                setattr(self.planner,key,getattr(old,key))
            self.frontiers.planner=self.planner

        def _motion_command(self,obs,now,angles,sites):
            self.exploration_coordination.observe(obs,now,angles)
            command=super()._motion_command(obs,now,angles,sites)
            self.exploration_coordination.publish(now)
            return command

    CoordinatedDrone.__name__='Coordinated'+base.__name__
    return CoordinatedDrone
