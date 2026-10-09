"""Experimental inventory-based encounter propagation over framework broadcasts.

No shared node state: all inventories and acknowledgements arrive in messages.
Tiles retain original observation clocks. At most six tiles per transmission.
"""
from collections import deque


class EncounterRadio:
    def __init__(self, identifier, grid, parameters):
        self.identifier = identifier
        self.grid = grid
        self.p = parameters
        self.events = {}
        self.created = {}
        self.peers = {}
        self.pending = deque()
        self.queued = set()
        self.last_schedule = {}
        self.last_send = -1000
        self.last_create = -1000
        self.ready = ('slice-idle', identifier)
        self.sent = self.received = self.tile_sent = self.duplicate_tiles = 0
        self.acked_at = {}
        self.sequence = 0

    def originate(self, now):
        if now - self.last_create < 12:
            return None
        event = (self.identifier, self.sequence)
        self.sequence += 1
        tiles = {}
        for tile in range(self.grid.tile_rows * self.grid.tile_cols):
            region = self.grid._slice(tile)
            if self.grid.state[region].any():
                tiles[tile] = (tile, self.grid.state[region].tobytes(),
                               self.grid.stamp[region].astype('<i4').tobytes(),
                               self.grid.source[region].astype('<i2').tobytes())
        self.events[event] = tiles
        self.created[event] = now
        self.last_create = now
        self._enqueue(event, tiles)
        return event

    def _enqueue(self, event, tile_ids):
        for tile in sorted(tile_ids):
            key = event, tile
            if key not in self.queued:
                self.queued.add(key)
                self.pending.append(key)

    def receive(self, messages, now):
        for _, message in messages:
            if not isinstance(message, tuple) or len(message) != 6 or message[0] != 'slice-encounter':
                continue
            _, sender, state, inventories, chunks, clocks = message
            if sender == self.identifier:
                continue
            self.received += 1
            inventory = {event: set(ids) for event, ids in inventories}
            self.peers[sender] = (now, state, inventory)
            for event, stamp in clocks:
                self.created.setdefault(event, stamp)
            for event, raw_tiles in chunks:
                cached = self.events.setdefault(event, {})
                fresh = []
                for tile in raw_tiles:
                    if tile[0] in cached:
                        self.duplicate_tiles += 1
                    else:
                        cached[tile[0]] = tile
                        fresh.append(tile)
                if fresh:
                    self.grid.merge(tuple(fresh), now)
                    self._enqueue(event, (t[0] for t in fresh))
            for event, tiles in self.events.items():
                if event[0] == self.identifier and tiles and set(tiles) <= inventory.get(event, set()):
                    self.acked_at.setdefault(event, now)
                # Reconsider historical data when a new/reconnected peer's
                # advertised inventory lacks it; no sender-object lookup.
                key = sender, event
                if now - self.last_schedule.get(key, -1000) >= 20:
                    self._enqueue(event, set(tiles) - inventory.get(event, set()))
                    self.last_schedule[key] = now

    def prepare(self, now, position, velocity):
        period = 2 if self.pending else 20
        if now - self.last_send < period:
            return
        batch = {}
        count = 0
        while self.pending and count < self.p.packet_tiles:
            event, tile = self.pending.popleft()
            self.queued.discard((event, tile))
            if event in self.events and tile in self.events[event]:
                batch.setdefault(event, []).append(self.events[event][tile])
                count += 1
        state = (self.identifier, now, position, velocity)
        inventories = tuple((event, tuple(sorted(tiles))) for event, tiles in sorted(self.events.items()))
        self.ready = ('slice-encounter', self.identifier, state, inventories,
                      tuple((event, tuple(tiles)) for event, tiles in batch.items()),
                      tuple(sorted(self.created.items())))
        self.last_send = now
        self.sent += 1
        self.tile_sent += count

    def message(self):
        result = self.ready
        self.ready = ('slice-idle', self.identifier)
        return result

    def fresh_states(self, now):
        return [state for stamp, state, _ in self.peers.values() if now - stamp <= 60]

    def outstanding_age(self, now):
        clocks = [stamp for event, stamp in self.created.items()
                  if event[0] == self.identifier and event not in self.acked_at]
        return now - min(clocks) if clocks else 0
