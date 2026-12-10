from dataclasses import dataclass
import math
from statistics import median


# Coordinates use the 1366×768 reference frame and retain the minimap origin (3, 1).
_FRAME_COORD_WIDTH = 1366 - 3
_FRAME_COORD_HEIGHT = 768 - 1
_MAX_GAP = .72
_FLOOR_TOLERANCE = 2
_MIN_FLOOR_GAP = 7
_WAYPOINT_SPACING = 48


@dataclass(frozen=True)
class _Visit:
    floor: int
    first: int
    last: int


@dataclass(frozen=True)
class _Jump:
    floor: int
    start: int
    end: int


class RouteRecorder:
    """Convert a manually walked minimap trace to the map workshop's route data."""

    def __init__(self):
        self.samples = []
        self._time = -math.inf
        self._sections = [0]
        self._disconnected = False

    def observe(self, now, point):
        if not math.isfinite(now) or now <= self._time:
            return
        self._time = now
        if point is None:
            return
        x, y = point
        if not (0 <= x < _FRAME_COORD_WIDTH and 0 <= y < _FRAME_COORD_HEIGHT):
            return
        x, y = round(x), round(y)
        if x >= _FRAME_COORD_WIDTH or y >= _FRAME_COORD_HEIGHT:
            return
        if self.samples:
            previous_at, previous_x, previous_y = self.samples[-1]
            elapsed = now - previous_at
            dx, dy = abs(x - previous_x), abs(y - previous_y)
            if dx > max(9, elapsed * 32) or dy > max(7, elapsed * 26):
                self._disconnected = True
            if elapsed > _MAX_GAP:
                self._sections.append(len(self.samples))
                if dx > 2 or dy > 2:
                    self._disconnected = True
        self.samples.append((now, x, y))

    def build(self):
        if self._disconnected:
            raise ValueError("有一段移动没录到，请保持小地图可见后重录。")
        sections = [self.samples[start:end] for start, end in
                    zip(self._sections, (*self._sections[1:], len(self.samples)))]
        heights = _floor_heights(sections)
        if not heights:
            raise ValueError("没录到足够的巡航点，请沿平台多走一段。")
        if len(heights) > 6:
            raise ValueError("录到的楼层超过 6 层，请缩短路线重录。")

        footprints = [[] for _ in heights]
        walked_spans = [[] for _ in heights]
        ropes = [[] for _ in heights[:-1]]
        jumps = []
        for section in sections:
            visits = _floor_visits(section, heights)
            for visit in visits:
                walk = section[visit.first:visit.last + 1]
                footprints[visit.floor].extend(walk)
                xs = [sample[1] for sample in walk]
                walked_spans[visit.floor].append((min(xs), max(xs)))
            for before, after in zip(visits, visits[1:]):
                trace = section[before.last:after.first + 1]
                if before.floor == after.floor:
                    if _same_floor_jump(trace, heights[before.floor]):
                        jumps.append(_Jump(before.floor, trace[0][1], trace[-1][1]))
                    continue
                if abs(after.floor - before.floor) != 1:
                    raise ValueError("录到了跳过一层的路线，请逐层上下录制。")
                if after.floor > before.floor:
                    rope = _rope_x(trace, heights[before.floor], heights[after.floor])
                    if rope is not None and not any(abs(rope - old) <= 3 for old in ropes[before.floor]):
                        ropes[before.floor].append(rope)
            if visits and abs(section[-1][2] - heights[visits[-1].floor]) >= _MIN_FLOOR_GAP:
                raise ValueError("录制结束时还在跨层，请到平台后再停止录制。")

        if any(not links for links in ropes):
            raise ValueError("有楼层没录到上行，请沿绳子或梯子爬上去一遍。")

        layers, rope_tops = [], []
        for index, height in enumerate(heights):
            points = _waypoints(footprints[index])
            if len(points) < 2:
                raise ValueError(f"第 {index + 1} 层走得太短，请沿平台多走一段。")
            climb_points = []
            if index < len(ropes):
                for x in sorted(ropes[index][:2]):
                    climb_points.append([x, height])
                    rope_tops.append([x, heights[index + 1]])
            layers.append({'waypoints': points, 'climb_points': climb_points})
        return {'layers': layers,
                'layer_bounds': [(a + b) // 2 for a, b in zip(heights, heights[1:])],
                'rope_tops': rope_tops, 'jump_points': _jump_points(jumps, heights, walked_spans)}


def _floor_heights(sections):
    walking_heights = []
    for section in sections:
        for last, (time, x, y) in enumerate(section):
            low_x = high_x = x
            low_y = high_y = y
            for first in range(last - 1, -1, -1):
                previous_at, previous_x, previous_y = section[first]
                elapsed = time - previous_at
                if elapsed > 1.45:
                    break
                low_y, high_y = min(low_y, previous_y), max(high_y, previous_y)
                if high_y - low_y > _FLOOR_TOLERANCE:
                    break
                low_x, high_x = min(low_x, previous_x), max(high_x, previous_x)
                if .42 <= elapsed and high_x - low_x >= 5:
                    walking_heights.append(round(median(sample[2] for sample in section[first:last + 1])))
                    break

    groups = []
    for height in sorted(walking_heights):
        if not groups or height - groups[-1][-1] >= _MIN_FLOOR_GAP:
            groups.append([height])
        else:
            groups[-1].append(height)
    heights = [round(median(group)) for group in reversed(groups)]
    if any(max(group) - min(group) > 4 for group in groups):
        raise ValueError("平台高度变化较多，请分别走过每层平坦路段后重录。")
    return heights


def _floor_visits(section, heights):
    visits = []
    active = None
    for index, sample in enumerate(section):
        floor = min(range(len(heights)), key=lambda i: abs(sample[2] - heights[i]))
        if abs(sample[2] - heights[floor]) > _FLOOR_TOLERANCE:
            floor = None
        if active is not None and floor != active.floor:
            if section[active.last][0] - section[active.first][0] >= .30:
                visits.append(active)
            active = None
        if floor is not None:
            active = _Visit(floor, active.first if active is not None else index, index)
    if active is not None and section[active.last][0] - section[active.first][0] >= .30:
        visits.append(active)
    return visits


def _rope_x(trace, lower_y, upper_y):
    middle = [sample for sample in trace if upper_y + 2 < sample[2] < lower_y - 2]
    if len(middle) < 3 or middle[-1][0] - middle[0][0] < .35:
        return None
    xs = [sample[1] for sample in middle]
    if max(xs) - min(xs) > 4:
        return None
    backslide = sum(max(0, b[2] - a[2]) for a, b in zip(trace, trace[1:]))
    if backslide > max(2, (lower_y - upper_y) * .20):
        return None
    return round(median(xs))


def _same_floor_jump(trace, height):
    start_at, start_x, _ = trace[0]
    end_at, end_x, _ = trace[-1]
    dx = end_x - start_x
    ys = [sample[2] for sample in trace]
    if (abs(dx) < 4 or not .27 <= end_at - start_at <= 1.7
            or min(ys) > height - 3 or max(ys) > height + 2):
        return False
    tip = ys.index(min(ys))
    if tip in (0, len(ys) - 1):
        return False
    horizontal_backtrack = (sum(abs(b[1] - a[1]) for a, b in zip(trace, trace[1:])) - abs(dx)) / 2
    return horizontal_backtrack <= 2


def _jump_points(jumps, heights, walked_spans):
    points = []
    for jump in jumps:
        left, right = sorted((jump.start, jump.end))
        if any(walk_left <= left + 1 and walk_right >= right - 1
               for walk_left, walk_right in walked_spans[jump.floor]):
            continue
        y = heights[jump.floor]
        kind = 'right' if jump.end > jump.start else 'left'
        if not any(old['kind'] == kind and old['y'] == y and abs(old['x'] - jump.start) <= 3 for old in points):
            points.append({'kind': kind, 'x': jump.start, 'y': y})
    return points


def _waypoints(footprints):
    if not footprints:
        return []
    left = min(footprints, key=lambda sample: sample[1])
    right = max(footprints, key=lambda sample: sample[1])
    if right[1] - left[1] < 5:
        return []
    points = [[left[1], left[2]]]
    next_x = left[1] + _WAYPOINT_SPACING
    for _, x, y in sorted(footprints, key=lambda sample: sample[1]):
        if x > right[1] - _WAYPOINT_SPACING:
            break
        if x >= next_x:
            points.append([x, y])
            next_x = x + _WAYPOINT_SPACING
    points.append([right[1], right[2]])
    return points
