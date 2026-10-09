"""Binary, source-labelled wall observations; relay is never a new witness.

This is a small evidence ledger, not a confidence/probability map. Coarse
unknown/free/wall mapping and conflict resolution remain the original hooks.
"""
import numpy as np
from swarm_rescue.solutions.experiment_mapping import WALL


class WallEvidence:
    def __init__(self, identifier, grid, parameters, team_size):
        self.identifier = identifier
        self.grid = grid
        self.p = parameters
        self.team_size = team_size
        self.blocks = {}
        self.cursor = 0
        self.confirmed = 0
        self.filtered_cells = 0
        self.local_new = 0

    def record(self, now):
        g = self.grid
        rows, cols = np.nonzero((g.state == WALL) & (g.stamp == now) & (g.source == self.identifier))
        tiles = np.unique(rows // self.p.tile_size * g.tile_cols + cols // self.p.tile_size)
        for tile in tiles.tolist():
            region = g._slice(tile)
            local = (g.state[region] == WALL) & (g.stamp[region] == now) & (g.source[region] == self.identifier)
            key = self.identifier, tile
            previous = self.blocks.get(key)
            if previous and now - previous[0] <= self.p.witness_ttl:
                old = np.unpackbits(np.frombuffer(previous[1], np.uint8), bitorder='little')[:local.size].reshape(local.shape).astype(bool)
                self.local_new += int(np.count_nonzero(local & ~old))
                local |= old
            else:
                self.local_new += int(np.count_nonzero(local))
            self.blocks[key] = (now, np.packbits(local.ravel(), bitorder='little').tobytes())

    def merge(self, records, now):
        for source, tile, stamp, raw in records:
            if not (isinstance(source, int) and 0 <= source < self.team_size and source != self.identifier
                    and isinstance(tile, int) and 0 <= tile < self.grid.tile_rows * self.grid.tile_cols
                    and 0 <= now - stamp <= self.p.witness_ttl and isinstance(raw, bytes)):
                continue
            region = self.grid._slice(tile)
            n = (region[0].stop - region[0].start) * (region[1].stop - region[1].start)
            if len(raw) != (n + 7) // 8:
                continue
            previous = self.blocks.get((source, tile))
            if previous is None or stamp > previous[0]:
                self.blocks[source, tile] = (stamp, raw)

    def packet(self, now):
        self.blocks = {key: value for key, value in self.blocks.items() if now - value[0] <= self.p.witness_ttl}
        keys = sorted(self.blocks)
        if not keys:
            return ()
        result = []
        for _ in range(min(len(keys), self.p.witness_packet_blocks)):
            key = keys[self.cursor % len(keys)]
            self.cursor += 1
            stamp, raw = self.blocks[key]
            result.append((*key, stamp, raw))
        return tuple(result)

    def confirmed_mask(self, now):
        import cv2
        by_source = {}
        for (source, tile), (stamp, raw) in self.blocks.items():
            if now - stamp > self.p.witness_ttl:
                continue
            mask = by_source.setdefault(source, np.zeros_like(self.grid.state, dtype=np.uint8))
            region = self.grid._slice(tile)
            shape = mask[region].shape
            mask[region] |= np.unpackbits(np.frombuffer(raw, np.uint8), bitorder='little')[:shape[0] * shape[1]].reshape(shape)
        radius = self.p.witness_radius
        counts = np.zeros_like(self.grid.state, dtype=np.uint16)
        kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
        for mask in by_source.values():
            counts += cv2.dilate(mask, kernel)
        confirmed = counts >= 2
        self.confirmed = int(np.count_nonzero(confirmed & (self.grid.state == WALL)))
        return confirmed

    def submission(self, now):
        if not self.p.island_filter_enabled or self.team_size <= 1:
            return self.grid.submission()
        import cv2
        walls = (self.grid.state == WALL).astype(np.uint8)
        confirmed = self.confirmed_mask(now)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(walls, connectivity=8)
        keep = np.ones(count, dtype=bool)
        keep[0] = False
        supported = set(np.unique(labels[confirmed & (walls > 0)]).tolist())
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] <= self.p.isolated_wall_max_cells and label not in supported:
                keep[label] = False
        filtered = keep[labels]
        self.filtered_cells = int(np.count_nonzero(walls) - np.count_nonzero(filtered))
        r = self.p.resolution
        full = np.repeat(np.repeat(filtered.astype(np.uint8), r, axis=0), r, axis=1)[:self.grid.height, :self.grid.width]
        padding = self.p.submission_padding
        if padding:
            full = cv2.dilate(full, np.ones((2 * padding + 1, 2 * padding + 1), np.uint8))
        return (full > 0).astype(np.uint8)
