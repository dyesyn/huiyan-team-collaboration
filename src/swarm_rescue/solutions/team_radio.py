"""Bounded latest-event snapshots, inventory repair and original-source states."""
from collections import deque
import math
from swarm_rescue.solutions.experiment_radio import Radio


class TeamRadio(Radio):
    def __init__(self, identifier, grid, parameters, evidence, team_size):
        super().__init__(identifier, grid, parameters)
        self.evidence = evidence
        self.team_size = team_size
        # At most one current snapshot per source; grid carries merged history.
        self.events = {}
        self.pending = deque()
        self.queued = set()
        self.direct = {}
        self.last_schedule = {}
        self.event_sequence = 0
        self.own_event = None
        self.last_event = -10000
        self.event_local_new = 0
        self.event_walls = 0
        self.event_bombs = 0
        self.debt_since = None
        self.acknowledgements = 0
        self.last_ack = -10000
        self.last_ack_peer = None
        self.forwarded_tiles = 0
        self.comm_dark = False
        self.force_reenqueue = False
        self.outgoing = ('team-idle', identifier)

    def message(self):
        message = self.outgoing
        self.outgoing = ('team-idle', self.identifier)
        return message

    def _forget_source(self, source):
        self.events.pop(source, None)
        self.pending = deque(key for key in self.pending if key[0] != source)
        self.queued = {key for key in self.queued if key[0] != source}
        self.last_schedule = {key: stamp for key, stamp in self.last_schedule.items() if key[1] != source}

    def _enqueue(self, source, sequence, tiles):
        for tile in sorted(tiles):
            key = source, sequence, tile
            if key not in self.queued:
                self.queued.add(key)
                self.pending.append(key)

    def _originate(self, now):
        self._forget_source(self.identifier)
        tiles = {}
        for tile in range(self.grid.tile_rows * self.grid.tile_cols):
            region = self.grid._slice(tile)
            if self.grid.state[region].any():
                tiles[tile] = (tile, self.grid.state[region].tobytes(),
                               self.grid.stamp[region].astype('<i4').tobytes(),
                               self.grid.source[region].astype('<i2').tobytes())
        if not tiles:
            return
        self.event_sequence += 1
        self.own_event = self.event_sequence
        self.events[self.identifier] = (self.own_event, len(tiles), tiles)
        self._enqueue(self.identifier, self.own_event, tiles)
        self.last_event = now
        self.event_local_new = self.grid.local_new
        self.event_walls = self.evidence.local_new
        self.event_bombs = len(self.bombs)
        if self.debt_since is None:
            self.debt_since = now

    def receive(self, messages, now):
        for _, message in messages:
            if not isinstance(message, tuple) or len(message) != 10 or message[0] != 'team-v2':
                continue
            _, sender, sequence, states, auxiliary, inventories, chunks, bombs, witnesses, shape = message
            if (not isinstance(sender, int) or sender == self.identifier or not 0 <= sender < self.team_size
                    or shape != (self.grid.rows, self.grid.cols, self.p.resolution)):
                continue
            if sequence <= self.received_seq.get(sender, -1):
                self.duplicate_packets += 1
                continue
            self.received_seq[sender] = sequence
            self.received_packets += 1
            for state in states:
                self._remember_state(state, now)
            if states and states[0][0] == sender and auxiliary[0] == sender:
                self.direct[sender] = (states[0], auxiliary)
            for source, event_sequence, total, raw_tiles in chunks:
                if not (isinstance(source, int) and 0 <= source < self.team_size and source != self.identifier
                        and 0 < total <= self.grid.tile_rows * self.grid.tile_cols):
                    continue
                cached = self.events.get(source)
                if cached is not None and event_sequence < cached[0]:
                    continue
                if cached is None or event_sequence > cached[0]:
                    self._forget_source(source)
                    self.events[source] = (event_sequence, total, {})
                cached = self.events[source][2]
                fresh = []
                for tile in raw_tiles:
                    if tile[0] not in cached:
                        region = self.grid._slice(tile[0]) if 0 <= tile[0] < self.grid.tile_rows * self.grid.tile_cols else None
                        if region is None:
                            continue
                        n = (region[0].stop - region[0].start) * (region[1].stop - region[1].start)
                        if len(tile[1]) != n or len(tile[2]) != 4 * n or len(tile[3]) != 2 * n:
                            continue
                        cached[tile[0]] = tile
                        fresh.append(tile)
                if fresh:
                    self.grid.merge(tuple(fresh), now)
                    self.received_tiles += len(fresh)
                    self.forwarded_tiles += len(fresh)
                    self._enqueue(source, event_sequence, (t[0] for t in fresh))
            inventory = {source: (event_sequence, total, mask) for source, event_sequence, total, mask in inventories}
            for source, (event_sequence, total, tiles) in self.events.items():
                advertised = inventory.get(source)
                match = advertised is not None and advertised[0] == event_sequence
                if source == self.identifier and match and advertised[1] == total and advertised[2].bit_count() == total:
                    if self.debt_since is not None:
                        self.acknowledgements += 1
                        self.debt_since = None
                        self.last_ack = now
                        self.last_ack_peer = sender
                key = sender, source
                if now - self.last_schedule.get(key, -10000) >= self.p.inventory_retry:
                    mask = advertised[2] if match else 0
                    self._enqueue(source, event_sequence, (tile for tile in tiles if not (mask >> tile) & 1))
                    self.last_schedule[key] = now
            for source, number, stamp, position in bombs:
                if 0 <= source < self.team_size and 0 <= stamp <= now and len(position) == 2 and all(math.isfinite(v) for v in position):
                    self.bombs.setdefault((source, number), (source, number, stamp, position))
            self.evidence.merge(witnesses, now)

    def fresh_direct(self, now, ttl=None):
        ttl = self.p.cooperation_ttl if ttl is None else ttl
        return [(state, auxiliary) for state, auxiliary in self.direct.values()
                if state[5] and state[2] is not None and 0 <= now - state[1] <= ttl]

    def outstanding_age(self, now):
        return 0 if self.debt_since is None else now - self.debt_since

    def prepare(self, now, position, inventory, active=True, force=False, velocity=None, wall=None,
                mode='independent', comm_ok=True):
        # Inside a no-communication zone every packet is dropped by the engine.
        # Consuming the transfer queue here would delete map tiles the team
        # never received, so freeze the queue and the send clock instead.
        if not comm_ok:
            self.comm_dark = True
            return
        if self.comm_dark:
            self.comm_dark = False
            self.force_reenqueue = bool(active and self.team_size > 1)
        changed = (self.grid.local_new - self.event_local_new >= self.p.event_known_trigger
                   or self.evidence.local_new - self.event_walls >= self.p.event_wall_trigger
                   or len(self.bombs) != self.event_bombs)
        event = self.events.get(self.identifier)
        transfer_window = (2 * self.p.burst_period * math.ceil(event[1] / self.p.packet_tiles) + self.p.message_period) if event else 0
        quiet = self.p.event_period if self.debt_since is None else max(self.p.event_period, transfer_window)
        if active and self.team_size > 1 and changed and now - self.last_event >= quiet:
            self._originate(now)
        if self.force_reenqueue:
            # Reconnect after a dark stretch: resend the whole snapshot rather
            # than waiting for the next novelty trigger to fire.
            self.force_reenqueue = False
            self._originate(now)
        period = self.p.burst_period if self.pending else self.p.message_period
        if not force and now - self.last_send < period:
            return
        if inventory == 0:
            self.zero_inventory.add(self.identifier)
        own = (self.identifier, now, None if position is None else tuple(map(float, position)),
               inventory, self.grid.known_count, active)
        states = (own,) + tuple(self.peers[key] for key in sorted(self.peers) if now - self.peers[key][1] <= self.p.candidate_ttl)
        aux = (self.identifier, now, None if velocity is None else tuple(map(float, velocity)), wall, mode)
        chunks = {}
        count = 0
        while active and self.pending and count < self.p.packet_tiles:
            source, event_sequence, tile = self.pending.popleft()
            self.queued.discard((source, event_sequence, tile))
            cached = self.events.get(source)
            if cached is not None and event_sequence == cached[0] and tile in cached[2]:
                chunks.setdefault((source, event_sequence, cached[1]), []).append(cached[2][tile])
                count += 1
        inventories = tuple((source, event_sequence, total, sum(1 << tile for tile in tiles))
                            for source, (event_sequence, total, tiles) in sorted(self.events.items()))
        self.seq += 1
        self.outgoing = ('team-v2', self.identifier, self.seq, states, aux, inventories,
                         tuple((*key, tuple(tiles)) for key, tiles in chunks.items()),
                         tuple(self.bombs[key] for key in sorted(self.bombs)),
                         self.evidence.packet(now) if active else (),
                         (self.grid.rows, self.grid.cols, self.p.resolution))
        self.last_send = now
        self.sent_packets += 1
        self.sent_tiles += count
