"""Three-state mapping; replace observe()/submission() for mapping research.

Cells are unknown=0, observed free=1, observed wall=2. No confidence field.
Conflict order: newer observation, then wall over free, then lower source id.
Unknown never erases observed cells. Timestamps survive relay unchanged.
"""
from collections import deque
import math
import numpy as np
UNKNOWN, FREE, WALL = (0, 1, 2)

def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi

class ExplorationMap:

    def __init__(self, size, parameters):
        self.width, self.height = map(int, size)
        self.p = parameters
        r = self.p.resolution
        self.rows, self.cols = (math.ceil(self.height / r), math.ceil(self.width / r))
        self.state = np.zeros((self.rows, self.cols), dtype=np.uint8)
        self.stamp = np.zeros_like(self.state, dtype=np.int32)
        self.source = np.full_like(self.state, 32767, dtype=np.int16)
        self.known_count = 0
        self.local_new = 0
        self.remote_new = 0
        self.wall_changes = 0
        self.recent = deque()
        self.local_recent = deque()
        # Correct centres even in the clipped last row/column.
        x = np.arange(self.cols) * r + np.minimum(r, self.width - np.arange(self.cols) * r) / 2 - self.width / 2
        y = self.height / 2 - (np.arange(self.rows) * r + np.minimum(r, self.height - np.arange(self.rows) * r) / 2)
        self.cx, self.cy = np.meshgrid(x, y)
        # The lidar's reach is a runtime fact, not a tuning constant: the
        # semifinal engine shortened it, and a stale value silently turns every
        # no-hit ray into a wall at that stale distance. sync_sensor_range()
        # adopts the sensor's own max_range; the parameter is only the seed.
        self.ray_range = float(self.p.lidar_range)
        self.samples = np.arange(r / 2, self.ray_range, r / 2)
        self.tile_cols = math.ceil(self.cols / self.p.tile_size)
        self.tile_rows = math.ceil(self.rows / self.p.tile_size)
        self.dirty = deque()
        self.dirty_set = set()
        self.cursor = 0

    @property
    def cell_count(self):
        return self.rows * self.cols

    def sync_sensor_range(self, span):
        """Adopt the mounted sensor's real maximum range.

        Rays without a return are reported at exactly `max_range`, so the
        hit test must compare against that same number. Returns True only when
        the span actually changed.
        """
        try:
            span = float(span)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(span) or span <= 0:
            return False
        if abs(span - self.ray_range) < 1e-6:
            return False
        self.ray_range = span
        r = self.p.resolution
        self.samples = np.arange(r / 2, max(span, r), r / 2)
        return True

    def indices(self, x, y):
        col = np.floor((np.asarray(x) + self.width / 2) / self.p.resolution).astype(int)
        row = np.floor((self.height / 2 - np.asarray(y)) / self.p.resolution).astype(int)
        valid = (col >= 0) & (col < self.cols) & (row >= 0) & (row < self.rows)
        # Real map bounds matter in partially filled edge cells.
        valid &= (np.asarray(x) < self.width / 2) & (np.asarray(x) >= -self.width / 2)
        valid &= (np.asarray(y) <= self.height / 2) & (np.asarray(y) > -self.height / 2)
        return (row, col, valid)

    def _mark_dirty(self, flat):
        rr, cc = np.divmod(flat, self.cols)
        tiles = np.unique(rr // self.p.tile_size * self.tile_cols + cc // self.p.tile_size)
        for tile in tiles.tolist():
            if tile not in self.dirty_set:
                self.dirty.append(tile)
                self.dirty_set.add(tile)

    def _apply(self, flat, values, stamps, sources, now, local=False):
        if len(flat) == 0:
            return 0
        state, stamp, source = (self.state.ravel(), self.stamp.ravel(), self.source.ravel())
        old, old_t, old_s = (state[flat], stamp[flat], source[flat])
        accept = (values != UNKNOWN) & ((old == UNKNOWN) | (stamps > old_t) | (stamps == old_t) & ((values > old) | (values == old) & (sources < old_s)))
        flat, values, stamps, sources = (flat[accept], values[accept], stamps[accept], sources[accept])
        if not len(flat):
            return 0
        previous = state[flat]
        new = int(np.count_nonzero(previous == UNKNOWN))
        self.wall_changes += int(np.count_nonzero((values == WALL) & (previous != WALL)))
        state[flat], stamp[flat], source[flat] = (values, stamps, sources)
        self.known_count += new
        if new:
            self.recent.append((now, new))
            if local:
                self.local_new += new
                self.local_recent.append((now, new))
            else:
                self.remote_new += new
        self._mark_dirty(flat)
        return new

    def recent_gain(self, now, window=None, local=False):
        window = self.p.low_gain_window if window is None else window
        queue = self.local_recent if local else self.recent
        while queue and queue[0][0] < now - window:
            queue.popleft()
        return sum((n for _, n in queue))

    def observe(self, position, heading, lidar, angles, semantic, now, source, known_bombs=()):
        if position is None or heading is None or lidar is None:
            return
        distances = np.asarray(lidar, dtype=float)
        valid = np.isfinite(distances) & (distances > 0)
        if not np.any(valid):
            return
        a, d = (np.asarray(angles)[valid], distances[valid])
        span = self.ray_range
        hit = d < span - self.p.no_hit_margin
        ranges = np.minimum(d, span - self.p.no_hit_margin)
        transient = np.zeros(len(d), dtype=bool)
        for obj in semantic or ():
            if obj.entity_type.name not in ('DRONE', 'BOMB', 'DISPOSAL_CENTER', 'OTHER'):
                continue
            if not (math.isfinite(obj.distance) and math.isfinite(obj.angle)):
                continue
            gap = np.abs((a - obj.angle + math.pi) % (2 * math.pi) - math.pi)
            # A large disposal centre's surface distance can change rapidly
            # between the coarser semantic rays. Exclude a wider matching
            # interval, rather than permanently mapping its outline as a wall.
            centre = obj.entity_type.name == 'DISPOSAL_CENTER'
            angle_margin = self.p.disposal_angle_margin if centre else self.p.semantic_angle_margin
            distance_margin = self.p.disposal_distance_margin + self.p.disposal_distance_scale * obj.distance if centre else self.p.semantic_distance_margin + self.p.semantic_distance_scale * obj.distance
            transient |= (gap <= angle_margin) & (np.abs(d - obj.distance) <= distance_margin)
        free_end = np.maximum(0, ranges - np.where(hit, self.p.ray_free_margin, 0))
        world = heading + a
        c, s = (np.cos(world), np.sin(world))
        ends = np.column_stack((position[0] + c * ranges, position[1] + s * ranges))
        for site in known_bombs:
            transient |= np.linalg.norm(ends - np.asarray(site), axis=1) < self.p.known_bomb_mask_radius
        xs = position[0] + c[:, None] * self.samples
        ys = position[1] + s[:, None] * self.samples
        rr, cc, in_bounds = self.indices(xs, ys)
        use = in_bounds & (self.samples[None, :] < free_end[:, None])
        free = np.unique((rr[use] * self.cols + cc[use]).astype(int))
        rr, cc, in_bounds = self.indices(position[0] + c * ranges, position[1] + s * ranges)
        walls = np.unique((rr[hit & ~transient & in_bounds] * self.cols + cc[hit & ~transient & in_bounds]).astype(int))
        # Do not let another ray's free sample erase a same-frame wall endpoint.
        free = np.setdiff1d(free, walls, assume_unique=True)
        flat = np.concatenate((free, walls))
        values = np.concatenate((np.full(len(free), FREE, dtype=np.uint8), np.full(len(walls), WALL, dtype=np.uint8)))
        self._apply(flat, values, np.full(len(flat), now, dtype=np.int32), np.full(len(flat), source, dtype=np.int16), now, local=True)

    def _slice(self, tile):
        tr, tc = divmod(tile, self.tile_cols)
        n = self.p.tile_size
        return (slice(tr * n, min((tr + 1) * n, self.rows)), slice(tc * n, min((tc + 1) * n, self.cols)))

    def packet(self):
        selected = []
        # Half changed tiles, half complete historical polling (also relays).
        for _ in range(self.p.packet_tiles // 2):
            if self.dirty:
                tile = self.dirty.popleft()
                self.dirty_set.discard(tile)
                selected.append(tile)
        attempts = 0
        while len(selected) < self.p.packet_tiles and attempts < self.tile_rows * self.tile_cols:
            tile = self.cursor
            self.cursor = (self.cursor + 1) % (self.tile_rows * self.tile_cols)
            attempts += 1
            if tile not in selected and np.any(self.state[self._slice(tile)]):
                selected.append(tile)
        return tuple(((tile, self.state[self._slice(tile)].tobytes(), self.stamp[self._slice(tile)].astype('<i4').tobytes(), self.source[self._slice(tile)].astype('<i2').tobytes()) for tile in selected))

    def merge(self, tiles, now):
        gained = 0
        for tile, raw, times, origins in tiles:
            if not 0 <= tile < self.tile_rows * self.tile_cols:
                continue
            rows, cols = self._slice(tile)
            shape = (rows.stop - rows.start, cols.stop - cols.start)
            n = shape[0] * shape[1]
            if len(raw) != n or len(times) != n * 4 or len(origins) != n * 2:
                continue
            values = np.frombuffer(raw, dtype=np.uint8)
            stamps = np.frombuffer(times, dtype='<i4')
            sources = np.frombuffer(origins, dtype='<i2')
            if np.any(values > WALL) or np.any(stamps > now) or np.any(stamps < 0):
                continue
            rr, cc = np.mgrid[rows, cols]
            gained += self._apply((rr * self.cols + cc).ravel(), values, stamps, sources, now)
        return gained

    def direction_scores(self, position, angle, teammates):
        """Whole-map half-planes through measured position along travel direction."""
        cross = math.cos(angle) * (self.cy - position[1]) - math.sin(angle) * (self.cx - position[0])
        unknown = self.state == UNKNOWN
        left = float(np.count_nonzero(unknown & (cross > 1e-09)))
        right = float(np.count_nonzero(unknown & (cross < -1e-09)))
        # A centre on the line belongs equally to each half-plane.
        line = np.count_nonzero(unknown & (np.abs(cross) <= 1e-09))
        left += line / 2
        right += line / 2
        penalty = self.p.teammate_penalty_fraction * self.cell_count
        for peer in teammates:
            side = math.cos(angle) * (peer[1] - position[1]) - math.sin(angle) * (peer[0] - position[0])
            if side > 0:
                left -= penalty
            elif side < 0:
                right -= penalty
        return (left, right)

    def submission(self):
        """Simple 1:1 resampling and bounded 2 px padding; unknown is never wall."""
        import cv2
        r = self.p.resolution
        full = np.repeat(np.repeat((self.state == WALL).astype(np.uint8), r, axis=0), r, axis=1)[:self.height, :self.width]
        padding = self.p.submission_padding
        if padding:
            full = cv2.dilate(full, np.ones((2 * padding + 1, 2 * padding + 1), np.uint8))
        return (full > 0).astype(np.uint8)
