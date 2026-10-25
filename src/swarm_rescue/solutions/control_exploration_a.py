"""Assembly used by the five-map MPC R2 / staffing / contact-budget candidate.

Earlier controllers and the stable F1/contact/S1 base remain importable.
"""
from swarm_rescue.solutions.baseline_v3 import BaselineV3Drone
from swarm_rescue.solutions.predictive_motion_v2_drone import with_predictive_motion_v2
from swarm_rescue.solutions.marginal_exploration_drone import with_marginal_exploration
from swarm_rescue.solutions.contact_budget_adaptation import with_contact_budget_adaptation


class ControlExplorationADrone(with_contact_budget_adaptation(
        with_marginal_exploration(with_predictive_motion_v2(BaselineV3Drone)))):
    """MPC R2, spatial staffing, native budget gate; quality 0.90/1.15."""
    pass
