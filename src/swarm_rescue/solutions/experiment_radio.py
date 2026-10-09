"""Encounter broadcasts: immutable snapshots, history polling, original clocks."""
import math

class Radio:

    def __init__(self, identifier, grid, parameters):
        self.identifier = identifier
        self.grid = grid
        self.p = parameters
        self.peers = {}
        self.zero_inventory = set()
        self.bombs = {}
        self.received_seq = {}
        self.seq = 0
        self.outgoing = ('experiment-idle', identifier)
        self.sent_seq = -1
        self.last_send = -10000
        self.last_known = 0
        self.last_walls = 0
        self.last_bomb_count = 0
        self.sent_packets = 0
        self.received_packets = 0
        self.sent_tiles = 0
        self.received_tiles = 0
        self.duplicate_packets = 0

    def message(self):
        if self.sent_seq == self.seq:
            return ('experiment-idle', self.identifier)
        self.sent_seq = self.seq
        return self.outgoing

    def _remember_state(self, record, now):
        # Original source clocks and measured positions survive forwarding.
        sid, stamp, position, inventory, known, active = record
        if sid == self.identifier or not isinstance(sid, int) or (not 0 <= stamp <= now):
            return
        if inventory == 0:
            self.zero_inventory.add(sid)
        previous = self.peers.get(sid)
        if previous is None or stamp > previous[1]:
            self.peers[sid] = record

    def receive(self, messages, now):
        for _, message in messages:
            if not isinstance(message, tuple) or len(message) != 7 or message[0] != 'experiment-v1':
                continue
            _, sender, seq, records, tiles, bombs, shape = message
            if sender == self.identifier or shape != (self.grid.rows, self.grid.cols, self.p.resolution):
                continue
            if seq <= self.received_seq.get(sender, -1):
                self.duplicate_packets += 1
                continue
            self.received_seq[sender] = seq
            self.received_packets += 1
            for record in records:
                self._remember_state(record, now)
            self.grid.merge(tiles, now)
            self.received_tiles += len(tiles)
            for event in bombs:
                source, number, stamp, position = event
                if 0 <= stamp <= now and len(position) == 2 and all((math.isfinite(v) for v in position)):
                    self.bombs.setdefault((source, number), event)

    def positions(self, now):
        return [r[2] for r in self.peers.values() if r[5] and r[2] is not None and (0 <= now - r[1] <= self.p.position_ttl)]

    def fresh_candidates(self, now):
        return [r for r in self.peers.values() if r[5] and 0 <= now - r[1] <= self.p.candidate_ttl]

    def prepare(self, now, position, inventory, active=True, force=False):
        changed = self.grid.known_count - self.last_known >= self.p.message_known_trigger or self.grid.wall_changes - self.last_walls >= self.p.message_wall_trigger or len(self.bombs) != self.last_bomb_count
        if not force and (now - self.last_send < self.p.message_min_period or (not changed and now - self.last_send < self.p.message_period)):
            return
        if inventory == 0:
            self.zero_inventory.add(self.identifier)
        own = (self.identifier, now, None if position is None else tuple(map(float, position)), inventory, self.grid.known_count, active)
        records = (own,) + tuple((self.peers[k] for k in sorted(self.peers)))
        tiles = self.grid.packet() if active else ()
        self.seq += 1
        self.outgoing = ('experiment-v1', self.identifier, self.seq, records, tiles, tuple((self.bombs[k] for k in sorted(self.bombs))), (self.grid.rows, self.grid.cols, self.p.resolution))
        self.last_send = now
        self.last_known = self.grid.known_count
        self.last_walls = self.grid.wall_changes
        self.last_bomb_count = len(self.bombs)
        self.sent_packets += 1
        self.sent_tiles += len(tiles)
