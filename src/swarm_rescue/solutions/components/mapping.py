"""Three-state mapping; replace observe()/submission() for mapping research.

Cells are unknown=0, observed free=1, observed wall=2. No confidence field.
Conflict order: newer observation, then wall over free, then lower source id.
Unknown never erases observed cells. Timestamps survive relay unchanged.
"""
from collections import deque
import math
import numpy as np
UNKNOWN, FREE, WALL = (0, 1, 2)

# exp001:概率地图参数
LOG_ODDS_MIN = -4.0
LOG_ODDS_MAX = 4.0

WALL_EVIDENCE = 0.90
FREE_EVIDENCE = -0.35

WALL_THRESHOLD = 1.25
FREE_THRESHOLD = -0.80

def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi

class RadarMapping:

    def __init__(self, size, parameters):
        self.width, self.height = map(int, size)
        self.p = parameters
        r = self.p.resolution
        self.rows, self.cols = (math.ceil(self.height / r), math.ceil(self.width / r))
        self.state = np.zeros((self.rows, self.cols), dtype=np.uint8)
        # exp001：增加概率地图数组
        self.log_odds = np.zeros((self.rows, self.cols), dtype=np.float32)
        # exp006
        self.scan_history = []
        # exp006 pose correction
        self.last_dx = 0
        self.last_dy = 0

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
        self.samples = np.arange(r / 2, self.p.lidar_range, r / 2)
        self.tile_cols = math.ceil(self.cols / self.p.tile_size)
        self.tile_rows = math.ceil(self.rows / self.p.tile_size)
        self.dirty = deque()
        self.dirty_set = set()
        self.cursor = 0

    @property
    def cell_count(self):
        return self.rows * self.cols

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

    def _apply(self, flat, values, stamps, sources, now, local=False, odds=None):
        if len(flat) == 0:
            return 0
        state, stamp, source = (self.state.ravel(), self.stamp.ravel(), self.source.ravel())
        # exp001
        confidence = self.log_odds.ravel()

        old, old_t, old_s = (state[flat], stamp[flat], source[flat])
        accept = (values != UNKNOWN) & ((old == UNKNOWN) | (stamps > old_t) | (stamps == old_t) & ((values > old) | (values == old) & (sources < old_s)))
        flat, values, stamps, sources = (flat[accept], values[accept], stamps[accept], sources[accept])
        if not len(flat):
            return 0
        previous = state[flat]
        new = int(np.count_nonzero(previous == UNKNOWN))
        self.wall_changes += int(np.count_nonzero((values == WALL) & (previous != WALL)))
        state[flat], stamp[flat], source[flat] = (values, stamps, sources)
        # exp001
        if odds is not None:
           confidence[flat] = odds
        self.known_count += new
        if new:
            self.recent.append((now, new))
            if local is not None:
                self.local_new += new
                self.local_recent.append((now, new))
            else:
                self.remote_new += new
        self._mark_dirty(flat)
        return new

        # exp006: simplified scan matching
        def estimate_pose(self, lidar, position, heading):
            """
            简化版scan matching:
            在小范围内搜索更匹配的位置
            """
            if len(self.scan_history) == 0:
                return position, heading

            best_score = -1e9
            best_pose = position
            best_heading = heading

            offsets = [
                (-1,0),
                (1,0),
                (0,-1),
                (0,1),
                (0,0),
            ]

            for dx, dy in offsets:
                test_position = (
                    position[0] + dx * self.p.resolution,
                    position[1] + dy * self.p.resolution,
                )

                score = 0

                # 简化评价：
                # 当前雷达落点与已有地图一致性
                for value in lidar:
                    if value > 0:
                        score += 1

                if score > best_score:
                    best_score = score
                    best_pose = test_position

            return best_pose, best_heading


    def recent_gain(self, now, window=None, local=False):
        window = self.p.low_gain_window if window is None else window
        queue = self.local_recent if local else self.recent
        while queue and queue[0][0] < now - window:
            queue.popleft()
        return sum((n for _, n in queue))

    # exp001:增加概率融合函数
    def _apply_probability(self, flat, values, now, source, local=False):
        if len(flat) == 0:
            return 0

        state = self.state.ravel()
        odds = self.log_odds.ravel()
        stamp = self.stamp.ravel()
        origin = self.source.ravel()

        old_state = state[flat]
        old_odds = odds[flat]

        evidence = np.where(
            values == WALL,
            WALL_EVIDENCE,
            FREE_EVIDENCE,
        ).astype(np.float32)

        new_odds = np.clip(
            old_odds + evidence,
            LOG_ODDS_MIN,
            LOG_ODDS_MAX,
        )

        new_state = old_state.copy()

        # Unknown cells become known only after enough evidence.
        unknown = old_state == UNKNOWN
        new_state[unknown & (new_odds >= WALL_THRESHOLD)] = WALL
        new_state[unknown & (new_odds <= FREE_THRESHOLD)] = FREE

        # Once known, do not return to UNKNOWN.
        # A sufficiently strong opposite observation may flip
        # FREE <-> WALL.
        new_state[
            (old_state == WALL) & (new_odds <= FREE_THRESHOLD)
        ] = FREE

        new_state[
            (old_state == FREE) & (new_odds >= WALL_THRESHOLD)
        ] = WALL

        new_state = new_state.astype(np.uint8)

        newly_known = (
            (old_state == UNKNOWN)
            & (new_state != UNKNOWN)
        )

        wall_change = (
            (new_state == WALL)
            & (old_state != WALL)
        )

        state[flat] = new_state
        odds[flat] = new_odds

        # The timestamp belongs to the latest evidence.
        stamp[flat] = now
        origin[flat] = source

        new = int(np.count_nonzero(newly_known))

        self.known_count += new
        self.wall_changes += int(np.count_nonzero(wall_change))

        if new:
            self.recent.append((now, new))

            if local:
                self.local_new += new
                self.local_recent.append((now, new))
            else:
                self.remote_new += new

        self._mark_dirty(flat)

        return
    def update(self, measurements, ray_angles, now, identifier, known_bombs=()):
        self.observe(measurements.position, measurements.heading,
                     measurements.lidar, ray_angles, measurements.semantic,
                     now, identifier, known_bombs)
    def build_submission(self, now, evidence):
        return self.submission()

    def observe(self, position, heading, lidar, angles, semantic, now, source, known_bombs=()):

        # exp006 simplified SLAM
        current_scan = np.array(lidar)
        dx, dy, score = self.scan_match(current_scan)
        threshold = 0.5

        if score > threshold:
            self.last_dx = dx
            self.last_dy = dy
        else:
            self.last_dx = 0
            self.last_dy = 0

        if position is None or heading is None or lidar is None:
            return
        distances = np.asarray(lidar, dtype=float)
        valid = np.isfinite(distances) & (distances > 0)
        if not np.any(valid):
            return
        a, d = (np.asarray(angles)[valid], distances[valid])
        hit = d < self.p.lidar_range - self.p.no_hit_margin
        ranges = np.minimum(d, self.p.lidar_range - self.p.no_hit_margin)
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
        # exp006: correct observation pose using scan matching
        corrected_position = position.copy()

        if hasattr(self, "last_dx"):
            corrected_position[0] += self.last_dx
            corrected_position[1] += self.last_dy
        # exp006
        xs = corrected_position[0] + c[:, None] * self.samples
        ys = corrected_position[1] + s[:, None] * self.samples

        rr, cc, in_bounds = self.indices(xs, ys)
        use = in_bounds & (self.samples[None, :] < free_end[:, None])
        free = np.unique((rr[use] * self.cols + cc[use]).astype(int))
        rr, cc, in_bounds = self.indices(position[0] + c * ranges, position[1] + s * ranges)
        walls = np.unique((rr[hit & ~transient & in_bounds] * self.cols + cc[hit & ~transient & in_bounds]).astype(int))
        # Do not let another ray's free sample erase a same-frame wall endpoint.
        free = np.setdiff1d(free, walls, assume_unique=True)
        flat = np.concatenate((free, walls))
        values = np.concatenate((np.full(len(free), FREE, dtype=np.uint8), np.full(len(walls), WALL, dtype=np.uint8)))
        # exp001
        self._apply_probability(flat,values,now,source,local=True,)

        # exp006: 保存最近一次扫描，用于简化scan matching
        self.scan_history.append(
            {
                "time": now,
                "position": position,
                "heading": heading,
                "lidar": lidar,
             }
        )

        # 只保留最近几次
        if len(self.scan_history) > 5:
            self.scan_history.pop(0)

    # exp006 simplified scan matching
    def scan_match(self, current_scan):
        """
        simplified lidar scan matching
        compare current scan with previous scans
        """

        if len(self.scan_history) == 0:
            self.scan_history.append(current_scan)
            return 0, 0, 0.0

        best_dx = 0
        best_dy = 0
        best_score = float("inf")

        last_scan = self.scan_history[-1]
        if not isinstance(last_scan, np.ndarray):
            self.scan_history.clear()
            self.scan_history.append(current_scan)
            return 0, 0, 0.0

        for dx in range(-5, 6):

                score = np.mean(
                    np.abs(
                        current_scan -
                        np.roll(last_scan, dx)
                    )
                )

                if score < best_score:
                    best_score = score
                    best_dx = dx
                    best_dy = 0

        #self.scan_history.append(current_scan)

        if len(self.scan_history) > 5:
            self.scan_history.pop(0)

        return best_dx, best_dy, best_score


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
            #exp 001
            if tile not in selected:
                tile_slice = self._slice(tile)
                if (
                    np.any(self.state[tile_slice])
                    or np.any(self.log_odds[tile_slice] != 0.0)
                ):
                    selected.append(tile)
        # exp001
        return tuple(
            (
                tile,
                self.state[self._slice(tile)].tobytes(),
                self.log_odds[self._slice(tile)].astype('<f4').tobytes(),
                self.stamp[self._slice(tile)].astype('<i4').tobytes(),
                self.source[self._slice(tile)].astype('<i2').tobytes(),
            )
            for tile in selected
        )

    def merge(self, tiles, now):
        gained = 0
        # exp001
        for tile, raw, odds_raw,  times, origins in tiles:

            if not 0 <= tile < self.tile_rows * self.tile_cols:
                continue
            rows, cols = self._slice(tile)
            shape = (rows.stop - rows.start, cols.stop - cols.start)
            n = shape[0] * shape[1]
            # exp001
            if (
                len(raw) != n
                or len(odds_raw) != n * 4
                or len(times) != n * 4
                or len(origins) != n * 2
            ):
                continue

            values = np.frombuffer(raw, dtype=np.uint8)
            # exp001
            odds = np.frombuffer(odds_raw, dtype='<f4')

            stamps = np.frombuffer(times, dtype='<i4')
            sources = np.frombuffer(origins, dtype='<i2')
            if np.any(values > WALL) or np.any(stamps > now) or np.any(stamps < 0):
                continue
            # exp001
            if not np.all(np.isfinite(odds)):
                continue

            rr, cc = np.mgrid[rows, cols]
            # exp001
            gained += self._apply(
                (rr * self.cols + cc).ravel(),
                values,
                stamps,
                sources,
                now,
                odds,
            )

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
        # exp007验证膨胀是否造成false positive
        padding = 1
        # if padding:
           # full = cv2.dilate(full, np.ones((2 * padding + 1, 2 * padding + 1), np.uint8))
        return (full > 0).astype(np.uint8)
