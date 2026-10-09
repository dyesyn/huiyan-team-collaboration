"""Team exploration settings. Distances in px, durations in physics steps."""
from dataclasses import dataclass
from swarm_rescue.solutions.experiment_parameters import Parameters


@dataclass(frozen=True)
class TeamParameters(Parameters):
    memory_enabled: bool = True
    rendezvous_enabled: bool = True
    cooperation_enabled: bool = True
    wall_cooperation_enabled: bool = False
    island_filter_enabled: bool = False
    visit_period: int = 6
    visit_min_age: int = 180
    visit_radius: float = 24.
    visit_horizon: int = 1000
    revisit_cooldown: int = 200
    event_period: int = 120
    event_known_trigger: int = 256
    event_wall_trigger: int = 24
    burst_period: int = 2
    inventory_retry: int = 20
    rendezvous_age: int = 300
    rendezvous_duration: int = 240
    rendezvous_cooldown: int = 240
    contact_hold: int = 100
    cooperation_ttl: int = 40
    cooperation_duration: int = 160
    cooperation_cooldown: int = 120
    cooperation_gap: float = 180.
    wall_detect_range: float = 170.
    wall_standoff: float = 80.
    wall_review_standoff: float = 105.
    wall_follow_gap: float = 110.
    witness_ttl: int = 1500
    witness_radius: int = 2
    witness_packet_blocks: int = 6
    isolated_wall_max_cells: int = 2
    min_exploration_fraction: float = .5
    stagnant_finish_fraction: float = .65


DEFAULTS = TeamParameters()
