"""Minimal Wall-contact ablation: reserve settlement after bounded travel.

No early reservations or new withdrawal actions. The original target search,
contact stop, radio, pulse, exploration and submission behavior is retained.
"""
from dataclasses import replace
from swarm_rescue.solutions.wall_contact_drone import WallContactDrone
from swarm_rescue.solutions.components.mission_manager import TERMINAL


class ContactBudgetDrone(WallContactDrone):
    def _placement_task_impl(self,obs,now):
        record=self.missions.records.get(self.local_key)
        if record is not None and record.status not in TERMINAL:
            info=self.direct_targets[record.task.key]
            contact=info.get('contact_step')
            if contact is None and record.active_steps>=128:
                self._close_local(now,'contact_travel_timeout')
                self.intents.finish('cancelled',now)
            elif contact is not None and now-contact>=32:
                self._close_local(now,'contact_settle_timeout')
                self.intents.finish('cancelled',now)
        tasks=super()._placement_task_impl(obs,now)
        return tuple(replace(task,max_active=160,valid_until=task.valid_until+32,
                             deadline=task.deadline+32) for task in tasks)
