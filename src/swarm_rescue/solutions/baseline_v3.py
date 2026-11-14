"""F1 mapping, measured wall-contact placement and S1 timed information delivery."""
from swarm_rescue.solutions.information_consistent_drone import InformationConsistentDrone
from swarm_rescue.solutions.release_parameters import RELEASE_PARAMETERS


BASELINE_VERSION = 'baseline-v3-f1-contact-s1-s2-01'


class BaselineV3Drone(InformationConsistentDrone):
    """The frozen S2_01 policy exposed through the public place-mode factory."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        RELEASE_PARAMETERS.apply(self)

    def diagnostics(self):
        out = super().diagnostics()
        out['release'] = dict(version=BASELINE_VERSION, candidate='S2_01',
                              D=RELEASE_PARAMETERS.divergence,
                              R=RELEASE_PARAMETERS.return_strength,
                              parameters=RELEASE_PARAMETERS.values())
        return out
