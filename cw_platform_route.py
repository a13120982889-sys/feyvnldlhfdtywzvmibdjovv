from dataclasses import dataclass
import math

from cw_route_preview import _horizontal_span_contains


@dataclass(frozen=True)
class Platform:
    left: float
    right: float
    y: float

    def contains(self, x, y):
        return self.left + .5 <= x <= self.right - .5 and abs(y - self.y) <= 1.35


def project_platform_path(terrain, plan, registration, region, observed):
    if terrain is None or registration is None or observed is None:
        return None
    try:
        mini = terrain["minimap"]
        pack = terrain["source_pack"]
        if (not pack["matches_installed"] or terrain["map_id"] != plan["map_id"]
                or pack["sha256"] != plan["source_pack_sha256"] or plan["schema_version"] != 1):
            return None
        ax, ay, confidence = observed
        if not .70 <= confidence <= 1 or not .76 <= registration.score <= 1:
            return None
        ratio_x = registration.width / mini["asset_width"]
        ratio_y = registration.height / mini["asset_height"]
        if not (.92 <= ratio_x <= 1.08 and .92 <= ratio_y <= 1.08
                and abs(ratio_x-ratio_y) <= .04):
            return None
        sx, sy = ratio_x / 2**mini["mag"], ratio_y / 2**mini["mag"]
        x0 = registration.x - region["left"] + mini["center_x"] * sx
        y0 = registration.y - region["top"] + mini["center_y"] * sy
        world_x = (ax - x0) / sx
        terrain_segments = terrain["segments"]
        heights = set()
        for s in terrain_segments:
            if s["x1"] <= world_x <= s["x2"] and s["x1"] < s["x2"]:
                height = s["y1"] + (s["y2"]-s["y1"]) * (world_x-s["x1"]) / (s["x2"]-s["x1"])
                if 4 <= y0 + height * sy - ay <= 9:
                    heights.add(round(height, 3))
        if len(heights) != 1:
            return None
        ground = heights.pop()
        if not any(p["y"] == ground and p["left"] + 12 < world_x < p["right"] - 12
                   for p in plan["platforms"].values()):
            return None
        ay0 = ay - ground * sy

        platforms = {}
        for name, values in plan["platforms"].items():
            left, right, y = values["left"], values["right"], values["y"]
            if not _horizontal_span_contains(terrain_segments, y, left, right):
                return None
            row = {"left": round(x0 + left * sx, 2), "right": round(x0 + right * sx, 2),
                   "y": round(ay0 + y * sy, 2)}
            if not (0 <= row["left"] < row["right"] <= region["width"] and 0 <= row["y"] < region["height"]):
                return None
            platforms[name] = row

        if not validate_platform_path(terrain, plan):
            return None
        steps = [[name, round(x0 + x * sx, 2), *action[:1]] for name, x, *action in plan["steps"]]
        return {"platforms": platforms, "steps": steps}
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None


def validate_platform_path(terrain, plan):
    platforms = plan["platforms"]
    steps = plan["steps"]
    ladders = {r["id"]: r for r in terrain["ladder_ropes"]}
    if len(steps) < 4:
        return False
    for prior, target in zip(steps[-1:] + steps[:-1], steps):
        origin, x_start = prior[:2]
        destination, x_end, *details = target
        action = details[0] if details else "walk"
        source, dest = platforms[origin], platforms[destination]
        y_start, y_end = source["y"], dest["y"]
        if not (dest["left"] + 12 <= x_end <= dest["right"] - 12):
            return False
        if action == "walk":
            if origin != destination:
                return False
            if any(portal["type"] and abs(portal["y"] - y_start) <= 24
                   and min(x_start, x_end) - 48 <= portal["x"] <= max(x_start, x_end) + 48
                   for portal in terrain["portals"]):
                return False
        elif action == "climb":
            ladder = ladders[details[1]]
            if (x_start != x_end or x_end != ladder["x"] or not 0 <= ladder["y1"] - y_end <= 8
                    or not 0 <= y_start - ladder["y2"] <= 24):
                return False
        elif action == "drop":
            if x_start != x_end or not y_start < y_end:
                return False
            if not _column_is_clear(terrain["segments"], x_end, y_start, y_end):
                return False
        elif action in ("jump_right", "jump_left"):
            offset = x_end - x_start
            right = action == "jump_right"
            if (right != (offset > 0) or not 20 <= abs(offset) <= 136
                    or not 0 < y_start - y_end <= 70):
                return False
        else:
            return False
    return True


def _column_is_clear(segments, x, top, bottom, pad=24):
    for s in segments:
        left, right = max(x - pad, s["x1"]), min(x + pad, s["x2"])
        if left > right or s["x2"] <= s["x1"]:
            continue
        slope = (s["y2"] - s["y1"]) / (s["x2"] - s["x1"])
        ends = [s["y1"] + slope * (point - s["x1"]) for point in (left, right)]
        if min(ends) < bottom and max(ends) > top:
            return False
    return True


def safe_foothold_directions(terrain, world_x, dot_world_y):
    """Return safe directions for one short walk, longest clear runway first."""
    try:
        if (terrain is None or terrain.get("source_pack", {}).get("matches_installed") is not True
                or not all(math.isfinite(value) for value in (world_x, dot_world_y))):
            return ()
        segments = terrain["segments"]
        world_per_pixel = 2 ** terrain["minimap"]["mag"]
        # The yellow dot is drawn above the feet. Allow one pixel of registration
        # uncertainty below the route calibration's 4-pixel minimum.
        heights = set()
        for s in segments:
            x1, x2 = s["x1"], s["x2"]
            if x1 >= x2 or not x1 <= world_x <= x2:
                continue
            y1, y2 = s["y1"], s["y2"]
            ground_y = y1 + (y2 - y1) * (world_x - x1) / (x2 - x1)
            if 3 * world_per_pixel <= ground_y - dot_world_y <= 9 * world_per_pixel:
                heights.add(ground_y)
        if len(heights) != 1:
            return ()
        ground_y = heights.pop()
        intervals = sorted((s["x1"], s["x2"]) for s in segments
                           if s["x1"] < s["x2"] and s["y1"] == s["y2"] == ground_y)
        spans = []
        for left, right in intervals:
            if spans and left <= spans[-1][1]:
                start, end = spans[-1]
                spans[-1] = start, max(end, right)
            else:
                spans.append((left, right))
        # Preserve half a map pixel of position uncertainty at either edge.
        pad = world_per_pixel * .5
        span = next(((left, right) for left, right in spans
                     if left + pad <= world_x <= right - pad), None)
        if span is None:
            return ()
        left, right = span
        for portal in terrain.get("portals", ()):
            if not portal["type"] or abs(portal["y"] - ground_y) > 24:
                continue
            dx = portal["x"] - world_x
            if abs(dx) <= 48:
                return ()
            if dx < 0:
                left = max(left, portal["x"] + 48)
            else:
                right = min(right, portal["x"] - 48)
        runways = (("left", world_x - left - pad), ("right", right - world_x - pad))
        return tuple(direction for direction, space in sorted(runways, key=lambda item: -item[1])
                     if space >= 64)
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
        return ()


class PlatformRoute:
    def __init__(self, projected_plan):
        self.platforms = {name: Platform(**p) for name, p in projected_plan["platforms"].items()}
        self.steps = [(name, x, action[0] if action else "walk")
                      for name, x, *action in projected_plan["steps"]]
        self.reset()

    def reset(self):
        self.step_index = None
        self.last_sample = -math.inf
        self.pending = None
        self.landing_since = None
        self.prepared_at = None
        self.action_at = None
        self.jump_at = None
        self.attempts = 0
        self._reset_walk_progress()

    def _reset_walk_progress(self):
        self.moving_since = None
        self.moving_x = None
        self.walk_retry_at = -math.inf
        self.walk_retry_count = 0
        self.walk_retry_distance = math.inf

    @property
    def transitioning(self):
        return self.action_at is not None

    @property
    def target(self):
        if self.step_index is None:
            return None
        name, x, _ = self.steps[self.step_index]
        return x, self.platforms[name].y

    @staticmethod
    def release(keys):
        for arrow in ("left", "right", "up", "down"):
            keys.release(arrow)

    @staticmethod
    def _horizontal(keys, dx, threshold=1.10):
        if abs(dx) <= threshold:
            keys.release("left")
            keys.release("right")
            return
        direction = "right" if dx > 0 else "left"
        keys.release("left" if direction == "right" else "right")
        keys.hold(direction)

    def _platform_at(self, x, y):
        valid = [name for name, p in self.platforms.items() if p.contains(x, y)]
        return valid[0] if len(valid) == 1 else None

    def _arrive(self, keys):
        self.release(keys)
        self.step_index = (self.step_index + 1) % len(self.steps)
        self.action_at = self.jump_at = self.prepared_at = self.landing_since = None
        self._reset_walk_progress()
        self.attempts = 0
        return "platform_arrived"

    def _locate_start(self, here, x, sample_at, keys):
        if here is None:
            self.pending = None
            return "platform_off_route"
        if self.pending is None or self.pending[0] != here:
            self.pending = here, sample_at
        elif sample_at - self.pending[1] >= .10:
            visits = [(abs(x - target_x), i) for i, (platform, target_x, action) in enumerate(self.steps)
                      if platform == here and action == "walk"]
            if visits:
                self.step_index = min(visits)[1]
                self.pending = None
        return "platform_locating"

    def tick(self, pos, sample_at, now, keys, jump_key):
        if (pos is None or not all(math.isfinite(v) for v in (*pos[:2], sample_at, now))
                or not 0 <= now - sample_at <= .3):
            self.release(keys)
            self.landing_since = self.pending = self.prepared_at = None
            self.moving_since = self.moving_x = None
            return "platform_wait_position"
        if sample_at <= self.last_sample:
            return "platform_wait_frame"
        self.last_sample = sample_at
        x, y = pos[:2]
        here = self._platform_at(x, y)
        if self.step_index is None:
            self.release(keys)
            return self._locate_start(here, x, sample_at, keys)

        goal, end_x, action = self.steps[self.step_index]
        start, start_x, _ = self.steps[self.step_index - 1]
        if action == "walk":
            if start != goal or here != goal:
                return self._reacquire(keys)
            distance = abs(end_x - x)
            if distance <= 1.1:
                return self._arrive(keys)
            if distance <= self.walk_retry_distance - 1:
                self.walk_retry_distance = distance
                self.walk_retry_count = 0
            if now < self.walk_retry_at:
                self.release(keys)
                return "platform_walk_backoff"
            if self.moving_x is None or abs(self.moving_x - x) >= 1:
                self.moving_x, self.moving_since = x, now
            if now - self.moving_since > 2.2:
                self.release(keys)
                self.moving_since = self.moving_x = None
                self.walk_retry_at = now + .35 * 2**self.walk_retry_count
                self.walk_retry_count = min(3, self.walk_retry_count + 1)
                return "platform_walk_blocked"
            self._horizontal(keys, end_x - x)
            return "platform_walk"

        if action not in ("climb", "drop", "jump_right", "jump_left"):
            return self._reacquire(keys)
        if self.action_at is None:
            if here != start:
                return self._reacquire(keys)
            tolerance = .72 if action.startswith("jump_") else 1.10
            if abs(start_x - x) > tolerance:
                self.prepared_at = None
                self._horizontal(keys, start_x - x, tolerance)
                return "platform_align"
            self.release(keys)
            if self.prepared_at is None:
                self.prepared_at = now
            if now - self.prepared_at < .10:
                return "platform_align"
            self.action_at = now
            self.landing_since = None

        if here == goal and abs(end_x - x) <= (2.80 if action.startswith("jump_") else 2.0):
            if action == "climb":
                keys.hold("up")
            else:
                self.release(keys)
            if self.landing_since is None:
                self.landing_since = sample_at
            if sample_at - self.landing_since >= .12:
                return self._arrive(keys)
            return "platform_confirm_landing"
        self.landing_since = None
        elapsed = now - self.action_at
        if elapsed > (6.5 if action == "climb" else 1.8):
            self.release(keys)
            self.action_at = self.jump_at = self.prepared_at = None
            self.attempts += 1
            if self.attempts >= 2 or here != start:
                return self._reacquire(keys)
            return "platform_retry"

        if action == "climb":
            if abs(x - start_x) > 2.2:
                return self._reacquire(keys)
            keys.hold("up")
            if here == start and (self.jump_at is None or now - self.jump_at >= .9):
                keys.tap(jump_key, human=False)
                self.jump_at = now
            return "platform_climb"
        if action == "drop":
            if self.jump_at is None and abs(x - start_x) > 1.4:
                return self._reacquire(keys)
            if self.jump_at is None or now - self.jump_at < .16:
                keys.hold("down")
            else:
                keys.release("down")
            if self.jump_at is None and elapsed >= .18:
                keys.tap(jump_key, human=False)
                self.jump_at = now
            return "platform_drop"
        direction = "right" if action == "jump_right" else "left"
        if (end_x - x) * (1 if direction == "right" else -1) > .6:
            keys.hold(direction)
            if self.jump_at is None:
                keys.tap(jump_key, human=False)
                self.jump_at = now
        else:
            keys.release(direction)
        return "platform_jump"

    def _reacquire(self, keys):
        self.release(keys)
        self.step_index = self.pending = self.landing_since = self.prepared_at = None
        self.action_at = self.jump_at = None
        self._reset_walk_progress()
        self.attempts = 0
        return "platform_reacquire"
