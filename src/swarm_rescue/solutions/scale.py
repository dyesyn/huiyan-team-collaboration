"""Distance constants expressed against a reference, not against one map.

Every length in the controller was tuned in an engine whose lidar reached
300 px. The semifinal engine reports 230 px, and the nine official maps span
1113x750 to 1700x1100. A constant such as ``wall_standoff = 80`` therefore
means "27% of the sensor's reach" in one build and "35%" in another, and there
is no way to tell from the number which behaviour was tuned.

This module re-expresses those distances as a fraction of the sensor's actual
reach. The fractions are exactly the tuned values divided by the tuning
reference, so at ``lidar_range == 300`` the profile is the identity and the
nine maps that were tuned keep their behaviour.

The profile is *off by default*: whether these constants should follow the
sensor at all is a hypothesis, not a fact. Shorter reach argues for keeping
tighter clearances; halved health argues for the opposite. ``scale_to_sensor``
exists so that hypothesis can be tested in one paired run instead of being
argued about -- see ``scripts/run_suite.py``.
"""
import dataclasses
import math
from typing import Dict

from swarm_rescue.solutions.team_parameters import DEFAULTS as _REFERENCE

TUNING_LIDAR_RANGE = 300.0

# Distances that describe "how far from a wall I can see": all of them are
# bounded by the sensor reach, so the sensor reach is their natural reference.
SCALED_LENGTHS = (
    'wall_detect_range',
    'wall_standoff',
    'wall_review_standoff',
    'wall_follow_gap',
    'obstacle_distance',
    'emergency_distance',
    'close_distance',
    'cooperation_gap',
    'known_bomb_mask_radius',
    'visit_radius',
    'stuck_displacement',
    'bomb_separation',
    'bomb_wall_clearance',
)


def sensor_reach(lidar=None, fallback=None):
    """Best available lidar span, without raising on a half-built drone."""
    span = getattr(lidar, 'max_range', None) if lidar is not None else None
    if span is None:
        span = 230.0 if fallback is None else fallback
    try:
        span = float(span)
    except (TypeError, ValueError):
        return 230.0
    return span if math.isfinite(span) and span > 0 else 230.0


def ratios(lidar_range):
    """Distance field -> fraction of the sensor reach."""
    reach = sensor_reach(fallback=lidar_range)
    return {name: getattr(_REFERENCE, name) / TUNING_LIDAR_RANGE for name in SCALED_LENGTHS}


def scaled(parameters, lidar_range, exponent=1.0):
    """Return a ``Parameters`` with the distance fields rescaled.

    ``exponent`` interpolates between the two hypotheses: 0 keeps the tuned
    absolutes, 1 makes every distance a fixed fraction of the sensor reach.
    """
    reach = sensor_reach(fallback=lidar_range)
    ratio = (reach / TUNING_LIDAR_RANGE) ** float(exponent)
    if abs(ratio - 1.0) < 1e-9:
        return parameters
    changes: Dict[str, float] = {}
    for name in SCALED_LENGTHS:
        value = getattr(parameters, name, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            changes[name] = float(value) * ratio
    return dataclasses.replace(parameters, **changes) if changes else parameters
