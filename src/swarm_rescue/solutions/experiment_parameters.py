"""Experiment v1 defaults. Distances: px; speeds: px per physics step."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Parameters:
    resolution: int = 8
    mapping_period: int = 3
    lidar_range: float = 300.0
    no_hit_margin: float = 8.0
    ray_free_margin: float = 8.0
    semantic_angle_margin: float = 0.13
    semantic_distance_margin: float = 20.0
    semantic_distance_scale: float = 0.05
    disposal_angle_margin: float = 0.19
    disposal_distance_margin: float = 60.0
    disposal_distance_scale: float = 0.15
    known_bomb_mask_radius: float = 18.0
    submission_padding: int = 2
    cruise_speed: float = 2.5
    turn_speed: float = 1.6
    escape_speed: float = 1.2
    velocity_gain: float = 0.65
    braking_gain: float = 0.85
    speed_feedforward: float = 1.0 / 12.0
    heading_gain: float = 1.4
    moving_threshold: float = 0.6
    obstacle_distance: float = 90.0
    emergency_distance: float = 42.0
    close_distance: float = 18.0
    emergency_resume_speed: float = 0.7
    movement_cone: float = 0.32
    turn_angle: float = 1.05
    turn_hold_steps: int = 28
    emergency_hold_steps: int = 8
    stuck_window: int = 100
    stuck_displacement: float = 18.0
    low_gain_window: int = 180
    low_gain_fraction: float = 0.001
    escape_steps: int = 28
    escape_cooldown: int = 140
    teammate_penalty_fraction: float = 0.025
    direction_tie_fraction: float = 0.01
    position_ttl: int = 90
    candidate_ttl: int = 120
    candidate_period: int = 24
    candidate_advantage_fraction: float = 0.005
    tile_size: int = 8
    packet_tiles: int = 6
    message_period: int = 20
    message_min_period: int = 8
    message_known_trigger: int = 128
    message_wall_trigger: int = 12
    bomb_start_step: int = 60
    bomb_retry_steps: int = 12
    bomb_separation: float = 60.0
    bomb_wall_clearance: float = 32.0
    min_exploration_steps: int = 450
    min_exploration_fraction: float = 0.35
    known_finish_fraction: float = 0.88
    coordinated_step_fraction: float = 0.86
    emergency_step_fraction: float = 0.93
    walltime_reserve: float = 8.0
    walltime_reserve_fraction: float = 0.1
    # Dead reckoning: a single physics step cannot travel further than this.
    odometry_step_clip: float = 12.0
    # Scan-to-map refinement inside a no-GPS zone.
    match_period: int = 3
    match_max_points: int = 64
    match_min_points: int = 8
    match_coarse_shift: float = 6.0
    match_fine_shift: float = 1.5
    match_coarse_angle_deg: float = 2.0
    match_fine_angle_deg: float = 1.0
    match_shift_penalty: float = 0.002
    match_max_shift: float = 10.0
    match_min_contrast: float = 0.03
    match_min_inside: float = 0.8
    match_min_score: float = 0.15
    # Express the distance constants as a fraction of the sensor's reach.
    # Off until a paired run shows it does not cost score on the nine maps.
    scale_to_sensor: bool = False
    scale_exponent: float = 1.0
DEFAULTS = Parameters()
