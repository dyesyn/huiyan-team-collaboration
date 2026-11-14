"""Current low-observation/full-exchange policy with station visibility veto."""
from swarm_rescue.solutions.scheduled_full_exchange_drone import ScheduledLowObservationDrone
from swarm_rescue.solutions.station_zone_drone import StationZoneMixin


class StationScheduledDrone(StationZoneMixin, ScheduledLowObservationDrone):
    def diagnostics(self):
        result = super().diagnostics()
        result['version'] = 'scheduled-low-observation-station-zone-v1'
        return result
