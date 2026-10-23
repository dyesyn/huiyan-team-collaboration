"""Compose verified contact execution with a supplied cooperative controller.

No mapper, exploration/submission policy or motion parameter is replaced.
The guarded comparison duplicates the peer's two release constraints for
contact releases. The phase-compatible variant retains these on ordinary
releases, using native marginal-value/intent/physics checks during contact.
"""
import math


def with_cooperative_contact(contact_drone,cooperative_drone,preserve_contact_shields=True):
    """Supply compatible ContactBudget and CoopRole classes from one stack."""
    class CooperativeContactDrone(contact_drone,cooperative_drone):
        def _contact_coop_veto(self,obs,now):
            if obs.position is None or self.carried_bombs_count()<=0:
                return None
            x,y=obs.position
            if now<250 and (abs(x)>self.grid.width/2.-42.
                            or abs(y)>self.grid.height/2.-42.):
                return 'coop_perimeter_shield'
            limit=self._misc_data.max_timestep_limit or 2000
            if now<.60*limit and any(math.dist(obs.position,e[3])<46.
                                    for e in self.radio.bombs.values()):
                return 'coop_confirmed_bomb_spacing'
            return None

        def _choose_bomb_site(self,obs,now):
            # Ordinary releases already traverse the peer's own override.
            # Keep the same perimeter/deconfliction test on the contact path.
            record=self.direct_record()
            if record is not None and self.direct_targets[record.task.key].get('contact_step') is not None:
                reason=self._contact_coop_veto(obs,now)
                if reason:
                    if preserve_contact_shields:
                        self.direct_counts[reason]+=1
                        self.opportunity.last.update(step=now,reason=reason,accepted=False)
                        self.direct_events.append(dict(step=now,event='contact_coop_veto',reason=reason,key=record.task.key))
                        return False
                    self.direct_counts['bypassed_'+reason]+=1
            return super()._choose_bomb_site(obs,now)

    CooperativeContactDrone.__name__='CooperativeContactBudgetDrone'
    return CooperativeContactDrone
