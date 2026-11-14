"""786c9bc CoopRole + verified Wall-contact/ContactBudget, no pose filter."""
from swarm_rescue.solutions.baseline_v2 import BaselineV2CoopRoleDrone
from swarm_rescue.solutions.contact_budget_drone import ContactBudgetDrone
from swarm_rescue.solutions.components.coop_contact_adapter import with_cooperative_contact


class BaselineV2CoopContactCompatibleDrone(with_cooperative_contact(ContactBudgetDrone,BaselineV2CoopRoleDrone,preserve_contact_shields=False)):
    pass
