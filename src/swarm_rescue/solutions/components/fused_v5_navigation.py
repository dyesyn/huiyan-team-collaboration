"""Same v3 planning, with a derived non-wall collision view for every BFS."""
from swarm_rescue.solutions.components.frontier_planner import FrontierPlanner
from swarm_rescue.solutions.components.local_cycle import CycleAwarePlanner
from swarm_rescue.solutions.components.nonwall_semantics import NavigationView


class SemanticNavigation:
    def update(self,grid,obs,now,peers=(),heading=None):
        revision=grid.nonwall.revision
        if revision!=getattr(self,'semantic_revision',None):
            self.last_check=-10000
            self.semantic_revision=revision
        return super().update(NavigationView(grid),obs,now,peers,heading)


class SemanticCyclePlanner(SemanticNavigation,CycleAwarePlanner):
    pass


class SemanticTaskPlanner(SemanticNavigation,FrontierPlanner):
    pass
