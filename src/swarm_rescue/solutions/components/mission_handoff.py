"""Legal per-sender receipt accounting and bounded information-task proposals."""
from collections import Counter, defaultdict, deque
import math

import numpy as np

from swarm_rescue.solutions.team_radio import TeamRadio
from swarm_rescue.solutions.components.frontier_planner import reachable_paths
from swarm_rescue.solutions.components.mission_manager import NavigationTask, TERMINAL


class MeteredTeamRadio(TeamRadio):
    """Wire-compatible observer. Source stamps and merge rules stay in TeamRadio."""
    def __init__(self, *args):
        super().__init__(*args)
        self.receipts = defaultdict(Counter)

    def receive(self, messages, now):
        for item in messages:
            before = (self.received_packets, self.received_tiles, self.grid.known_count, self.grid.wall_changes)
            super().receive((item,), now)
            if self.received_packets == before[0]:
                continue
            # Use the validated packet sender ID, never the framework sender object.
            sender = item[1][1]
            receipt = self.receipts[sender]
            receipt['packets'] += self.received_packets-before[0]
            receipt['tiles'] += self.received_tiles-before[1]
            receipt['new_cells'] += self.grid.known_count-before[2]
            receipt['wall_updates'] += self.grid.wall_changes-before[3]
            receipt['last_packet'] = now
            if self.grid.known_count > before[2]:
                receipt['last_gain'] = now


class InformationTasks:
    """Information gain is observed new coarse cells, never assumed wall accuracy.

    Passive contacts are accounted even when no dedicated task is selected.
    Last reported positions define places to search, not current peer positions.
    """
    def __init__(self, identifier):
        self.identifier = identifier
        self.next_offer = 0
        self.cooldowns = {}
        self.failed_versions = {}
        self.attempts = {}
        self.log = deque(maxlen=64)
        self.previous = {}
        self.counts = Counter()
        self.sequence = 0
        self.dedicated_started = 0
        self.natural_started = 0

    def account(self, radio, now, previous_key, position):
        attempt = self.attempts.get(previous_key)
        for sender, receipt in radio.receipts.items():
            old = self.previous.get(sender, {})
            delta = {k:receipt[k]-old.get(k,0) for k in ('packets','tiles','new_cells','wall_updates')}
            self.previous[sender] = dict(receipt)
            self.counts['all_new_cells'] += delta['new_cells']
            if attempt is None or attempt.get('started') is None:
                self.counts['passive_new_cells'] += delta['new_cells']
            else:
                for name,value in delta.items():
                    attempt[name] += value
                    if sender == attempt['peer']:
                        attempt['target_'+name] += value
                if delta['packets']:
                    attempt['senders'].add(sender)
                    attempt['linked'] = True
                if delta['tiles']:
                    attempt['data'] = True
                if delta['new_cells']:
                    attempt['last_gain'] = now
        if attempt is not None and attempt.get('started') is not None and position is not None:
            if attempt.get('last_owner') != previous_key:
                attempt['last_position'] = np.asarray(position).copy()
                attempt['last_sample'] = now
            elif now-attempt['last_sample'] >= 12:
                attempt['distance'] += float(np.linalg.norm(position-attempt['last_position']))
                attempt['last_position'] = np.asarray(position).copy()
                attempt['last_sample'] = now
            attempt['last_owner'] = previous_key
        for key,other in self.attempts.items():
            if key != previous_key:
                other['last_owner'] = None

    def start(self, task, now, position):
        attempt = self.attempts.get(task.key)
        if attempt is None or attempt.get('started') is not None:
            return
        attempt.update(started=now, last_gain=now, last_position=np.asarray(position).copy(),
                       last_sample=now, last_owner=task.key)
        self.counts['started_'+attempt['mode']] += 1
        if attempt['mode'] == 'dedicated':
            self.dedicated_started += 1
        else:
            self.natural_started += 1

    def observe(self, manager, radio, obs, now):
        for key,attempt in list(self.attempts.items()):
            record = manager.records.get(key)
            if record is None:
                continue
            if record.status in TERMINAL:
                self._close(key, record, now)
                continue
            if attempt.get('started') is None:
                continue
            direct=radio.direct.get(attempt['peer'])
            target_link = direct is not None and direct[0][1] >= attempt['started']
            attempt['target_linked'] |= target_link
            if attempt['new_cells'] >= 256 or (attempt['new_cells'] >= 32 and now-attempt['last_gain'] >= 8):
                # Any actual useful contact fulfils information delivery; stop
                # pursuing an old named contact after receiving useful data.
                manager.finish(key,now,'succeeded','valuable_new_cells')
            elif (attempt['linked'] or target_link) and now-attempt['last_gain'] >= 40:
                manager.finish(key,now,'failed','linked_without_increment')
            elif obs.position is not None and np.linalg.norm(obs.position-record.task.target) <= record.task.radius:
                if not attempt.get('arrived'):
                    attempt['arrived'] = now
                if not (attempt['linked'] or target_link) and now-attempt['arrived'] >= 12:
                    manager.finish(key,now,'failed','empty_contact')
            elif now-attempt['started'] >= 90 and not (attempt['linked'] or target_link):
                # Do not let a long detour consume the entire episode unnoticed.
                if record.active_steps >= record.task.max_active:
                    manager.finish(key,now,'failed','travel_budget')

    def _close(self, key, record, now):
        attempt=self.attempts.pop(key)
        if attempt.get('started') is not None:
            peer=attempt['peer']
            self.cooldowns[peer] = now+(180 if record.status=='succeeded' else 480)
            if record.status != 'succeeded':
                self.failed_versions[peer] = (attempt['report_stamp'], now+600)
            self.counts[record.status+'_'+attempt['mode']] += 1
            self.counts['reason_'+record.reason] += 1
            self.counts['linked_attempts'] += int(attempt['linked'] or attempt['target_linked'])
            self.counts['data_attempts'] += int(attempt['data'])
            self.counts['valuable_attempts_32'] += int(attempt['new_cells']>=32)
            self.counts['strict_target_256'] += int(attempt['target_linked'] and attempt['target_new_cells']>=256)
            self.counts['attempt_new_cells'] += attempt['new_cells']
            self.log.append(dict(key=key,peer=peer,mode=attempt['mode'],started=attempt['started'],ended=now,
                result=record.status,reason=record.reason,active_steps=record.active_steps,
                linked=attempt['linked'] or attempt['target_linked'],data=attempt['data'],
                new_cells=attempt['new_cells'],target_new_cells=attempt['target_new_cells'],
                wall_updates=attempt['wall_updates'],tiles=attempt['tiles'],distance_px=attempt['distance'],
                estimated_gain=record.task.benefit,estimated_cost=record.task.cost,senders=sorted(attempt['senders'])))

    def _offer(self, manager, peer, point, gain, cost, now, mode, stamp):
        self.sequence += 1
        key=f'information:{self.identifier}:{self.sequence}'
        duration=120 if mode=='natural' else min(300,max(90,int(math.ceil(cost/1.6))+48))
        task=NavigationTask(key,'received-contact','handoff',tuple(point),gain,cost,now,now+duration,now+duration,
                            min_hold=24,max_active=duration,radius=24.,success_event='valuable_new_cells')
        manager.offer(task,now)
        self.attempts[key]=dict(peer=peer,mode=mode,report_stamp=stamp,started=None,linked=False,target_linked=False,
            data=False,new_cells=0,wall_updates=0,packets=0,tiles=0,target_new_cells=0,target_wall_updates=0,
            target_packets=0,target_tiles=0,last_gain=now,distance=0.,senders=set())
        self.counts['offered_'+mode] += 1

    def propose(self, manager, planner, grid, obs, radio, now, parameters):
        if (now < self.next_offer or self.attempts or obs.position is None or obs.heading is None
                or obs.velocity is None or obs.lidar is None):
            return
        self.next_offer=now+24
        unknown=grid.cell_count-grid.known_count
        if unknown < 32:
            return
        # Natural opportunity: known useful sender still has an incomplete
        # event, or explicitly asks for transfer. A link alone is insufficient.
        if self.natural_started < 6:
            for state,auxiliary in radio.fresh_direct(now):
                peer=state[0]
                if now < self.cooldowns.get(peer,0):
                    continue
                receipt=radio.receipts.get(peer,{})
                event=radio.events.get(peer)
                missing=event is not None and len(event[2]) < event[1]
                useful=receipt.get('new_cells',0)>0 and now-receipt.get('last_gain',-10000)<=12
                if useful and (missing or auxiliary[4]=='rendezvous'):
                    self._offer(manager,peer,obs.position,min(unknown,256),0.,now,'natural',state[1])
                    return
        if (self.dedicated_started >= 2 or now < parameters.low_gain_window
                or grid.known_count >= parameters.stagnant_finish_fraction*grid.cell_count
                or grid.recent_gain(now,local=True) >= .005*grid.cell_count):
            return
        candidates=[]
        # One bounded search for all contacts, reusing the planner's latest
        # safety footprint; no additional map copy or per-contact BFS.
        if planner.snapshot is None:
            return
        for state in radio.peers.values():
            peer,stamp,position,_,known,active=state
            age=now-stamp
            failed=self.failed_versions.get(peer)
            if (not active or position is None or not parameters.candidate_ttl < age <= 600
                    or now < self.cooldowns.get(peer,0)
                    or failed is not None and failed[0] == stamp and now < failed[1]):
                continue
            event=radio.events.get(peer)
            missing=0 if event is None else max(0,event[1]-len(event[2]))*parameters.tile_size**2
            # A bounded estimate, not fabricated observed free/wall cells.
            origin=int(np.count_nonzero((grid.source==peer)&(grid.state!=0)))
            novelty=max(0,known-grid.known_count)+.25*max(0,known-origin)
            expected=min(unknown,missing+novelty)*math.exp(-age/360.)
            if expected >= 32:
                candidates.append((state,expected))
        if not candidates:
            return
        search=reachable_paths(planner.walkable,planner.snapshot.cell(obs.position),planner.p.max_expansions)
        self.counts['searches'] += 1
        if search is None:
            self.counts['unsafe_or_budget'] += 1
            return
        cells=np.argwhere(search[0]>=0)
        world=np.column_stack((grid.cx[cells[:,0],cells[:,1]],grid.cy[cells[:,0],cells[:,1]]))
        choices=[]
        for state,gain in candidates:
            peer,stamp,position,_,_,_=state
            distances=np.linalg.norm(world-np.asarray(position),axis=1)
            ix=int(np.argmin(distances));cell=tuple(cells[ix]);point=world[ix]
            cost=float(search[0][cell])*parameters.resolution
            if distances[ix]>120 or cost<80 or cost>400 or gain/max(1,cost/parameters.cruise_speed)<.5:
                self.counts['rejected_cost_or_reach'] += 1
                continue
            choices.append((gain/(80+cost),peer,point,gain,cost,stamp))
        if choices:
            _,peer,point,gain,cost,stamp=max(choices,key=lambda x:(x[0],-x[1]))
            self._offer(manager,peer,point,gain,cost,now,'dedicated',stamp)

    def diagnostics(self):
        return dict(counters=dict(self.counts),attempts=list(self.log),
                    active=[dict(key=k,peer=a['peer'],mode=a['mode'],new_cells=a['new_cells'],started=a['started'])
                            for k,a in self.attempts.items()])
