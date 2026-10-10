"""Pluggable components for mapping, exploration, placement, and submission."""
from swarm_rescue.solutions.components.mapping import RadarMapping
from swarm_rescue.solutions.components.placement import (
    PlacementStrategy,
    AlongRoutePlacement,
    DensityValuePlacement,
    HeterogeneousRolePlacement,
    ClusterAssignmentPlacement,
    BombDeployment,
)
from swarm_rescue.solutions.components.exploration import (
    ExplorationStrategy,
    ReactiveExploration,
    FrontierExploration,
    NextBestViewExploration,
    HierarchicalExploration,
    NBVCandidateGenerator,
    TaskGraphTourScheduler,
    VoIArbitrator,
)
from swarm_rescue.solutions.components.submission import SubmissionPolicy

__all__ = [
    "RadarMapping",
    "PlacementStrategy",
    "AlongRoutePlacement",
    "DensityValuePlacement",
    "HeterogeneousRolePlacement",
    "ClusterAssignmentPlacement",
    "BombDeployment",
    "ExplorationStrategy",
    "ReactiveExploration",
    "FrontierExploration",
    "NextBestViewExploration",
    "HierarchicalExploration",
    "NBVCandidateGenerator",
    "TaskGraphTourScheduler",
    "VoIArbitrator",
    "SubmissionPolicy",
]
