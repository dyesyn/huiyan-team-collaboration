"""Frozen S0: peer 786c9bc + phase-compatible ContactBudget + F1 lag 96."""
from swarm_rescue.solutions.coop_contact_drone import BaselineV2CoopContactCompatibleDrone
from swarm_rescue.solutions.components.command_pose_adapter import with_command_pose
class IntegratedDrone(with_command_pose(BaselineV2CoopContactCompatibleDrone)):
    pass
