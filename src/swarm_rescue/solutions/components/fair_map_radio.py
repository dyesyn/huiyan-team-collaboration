"""V10: bounded source service over unchanged four-state TeamRadio events.

FIFO retries could occupy every packet until a new local snapshot superseded
its unsent predecessor. Reserve half a packet for local state, and distribute
remaining slots among relay sources. Payload, source clocks, ACKs and snapshots
are inherited; scheduling cannot deliver data through a disconnected link.
"""
from collections import Counter, deque

from swarm_rescue.solutions.components.four_state_radio import FourStateRadio


class FairMapRadio(FourStateRadio):
    def __init__(self, *args):
        super().__init__(*args)
        self.relay_cursor = 0
        self.scheduler_counts = Counter()
        self.own_first_sent = None
        self.own_first_delay = deque(maxlen=48)

    def _schedule(self):
        """Only reorder valid queued keys; no duplicate insertion or new data."""
        if not self.pending:
            return
        groups = {}
        for key in self.pending:
            source, sequence, tile = key
            cached = self.events.get(source)
            if cached is not None and cached[0] == sequence and tile in cached[2]:
                groups.setdefault(source, deque()).append(key)
            else:
                self.queued.discard(key)
        selected = []
        budget = self.p.packet_tiles
        own = groups.get(self.identifier, deque())
        for _ in range(min(len(own), max(1, budget // 2))):
            selected.append(own.popleft())
        peers = [sid for sid in range(self.team_size) if sid != self.identifier]
        if peers:
            offset = self.relay_cursor % len(peers)
            peers = peers[offset:] + peers[:offset]
        # One tile per relay source each pass, so sorted source IDs cannot
        # permanently monopolize the non-local half of a packet.
        while len(selected) < budget:
            added = False
            for sid in peers:
                queue = groups.get(sid)
                if queue and len(selected) < budget:
                    selected.append(queue.popleft())
                    added = True
            if not added:
                break
        while own and len(selected) < budget:
            selected.append(own.popleft())
        remainder = [key for sid in sorted(groups) for key in groups[sid]]
        self.pending = deque(selected + remainder)

    def _enqueue(self, source, sequence, tiles):
        super()._enqueue(source, sequence, tiles)
        if source == self.identifier:
            # Snapshot origination can happen *inside* TeamRadio.prepare(),
            # after our outer prepare scheduling. Cover that path as well.
            self._schedule()

    def _originate(self, now):
        super()._originate(now)
        self.own_first_sent = None

    def prepare(self, now, *args, **kwargs):
        if (self.pending and (kwargs.get('force', False)
                             or now - self.last_send >= min(2, self.p.burst_period))):
            self._schedule()
        previous = self.seq
        super().prepare(now, *args, **kwargs)
        if self.seq == previous:
            return
        self.relay_cursor += 1
        chunks = self.outgoing[6]
        local = sum(len(tiles) for sid, _, _, tiles in chunks if sid == self.identifier)
        relay = sum(len(tiles) for sid, _, _, tiles in chunks if sid != self.identifier)
        self.scheduler_counts['local_tiles'] += local
        self.scheduler_counts['relay_tiles'] += relay
        self.scheduler_counts['packets'] += 1
        self.scheduler_counts['mixed_packets'] += int(local > 0 and relay > 0)
        self.scheduler_counts['local_pending_without_service'] += int(
            not local and any(k[0] == self.identifier for k in self.pending))
        if local and self.own_first_sent != self.own_event:
            self.own_first_sent = self.own_event
            self.own_first_delay.append(dict(sequence=self.own_event,created=self.last_event,
                                            first_sent=now,delay=now-self.last_event))
