"""Independent v6: four-state grid transport and exact full-map eligibility."""
from collections import deque
import numpy as np

from swarm_rescue.solutions.fused_v5_place_drone import FusedV5PlaceDrone
from swarm_rescue.solutions.components.four_state_mapping import FourStateMapping
from swarm_rescue.solutions.components.four_state_radio import FourStateRadio
from swarm_rescue.solutions.components.full_knowledge_submission import FullKnowledgeSubmission
from swarm_rescue.solutions.components.fused_v5_placement import VerifiedWallValue
from swarm_rescue.solutions.components.submission import SubmissionPolicy


class FusedV6PlaceDrone(FusedV5PlaceDrone):
    MAP_CLASS=FourStateMapping

    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.grid.identifier=int(self.identifier)
        self.radio=FourStateRadio(int(self.identifier),self.grid,self.p,self.evidence,self._team_size)
        self.intents=self.radio.intents
        self.wall_value=VerifiedWallValue(self.intents,self.verification)
        self.planner.field=self.wall_value
        self.qualified_submission=FullKnowledgeSubmission(int(self.identifier),self._team_size,
            self.grid.width,self.grid.height,self.p.resolution)
        self.submission_trace=deque(maxlen=80)

    def _maybe_submit(self,now):
        if self.removed or self._exploration_map_submission is not None:return
        misc=self._misc_data
        reserve=max(self.p.walltime_reserve,self.p.walltime_reserve_fraction*(misc.max_walltime_limit or 0))
        hard=bool(misc.max_timestep_limit is not None and now>=self.p.emergency_step_fraction*misc.max_timestep_limit
            or misc.max_walltime_limit is not None and self.elapsed_walltime>=misc.max_walltime_limit-reserve)
        requested=SubmissionPolicy.reason(self.p,now,misc.max_timestep_limit,misc.max_walltime_limit,
            self.elapsed_walltime,all(i in self.radio.zero_inventory for i in range(self._team_size)),
            self.grid.known_count,self.qualified_submission.total,self.grid.recent_gain(now),True,
            self.team.rendezvous_until) is not None
        reason=self.qualified_submission.decide(now,self.grid.known_count,requested=requested,hard=hard)
        if now%50==0 or reason:
            self.submission_trace.append(dict(**self.qualified_submission.last,reason=reason))
        if reason:
            self.end_reason=reason
            self.submit_exploration_map(self._build_submission_grid())

    def diagnostics(self):
        result=super().diagnostics()
        result['fusion_v6']=dict(state_counts=np.bincount(self.grid.state.ravel(),minlength=4).tolist(),
            semantic_counts=dict(self.grid.semantic_counts),encoding_rejections=self.radio.encoding_rejections,
            semantic_revision=self.grid.semantic_revision,submission_trace=list(self.submission_trace),
            final_eligibility=self.grid.known_count==self.qualified_submission.total,
            total_cells=self.qualified_submission.total,
            nonwall_correction_counts=dict(self.grid.nonwall_verifier.counts),
            nonwall_correction_events=list(self.grid.nonwall_verifier.events))
        return result
