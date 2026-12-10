import json
import math
from pathlib import Path

from PIL import Image, ImageDraw


CALIBRATED_DRAFT_MAPS = frozenset({"010004132", "010006110", "010006121"})


def load_reference_terrain(map_data):
    path = map_data.get("cw_terrain_path")
    if not path:
        return None
    try:
        terrain = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if (isinstance(terrain, dict) and terrain.get("schema_version") == 1 and terrain.get("map_id") == map_data.get("cw_map_id")
            and terrain.get("source_pack", {}).get("matches_installed") is True and terrain.get("segments")):
        return terrain
    return None


def render_reference_terrain(terrain, *, platform_route=None):
    bounds = terrain["terrain_extents"]
    left, top, right, bottom = (bounds[key] for key in ("left", "top", "right", "bottom"))
    width, height = max(1., right - left), max(1., bottom - top)
    scale = min(680 / width, 428 / height)
    margin = 12
    background = "#121923"
    image = Image.new("RGB", (round(width * scale) + 2 * margin, round(height * scale) + 2 * margin), background)
    draw = ImageDraw.Draw(image)

    def point(x, y):
        return round((x - left) * scale) + margin, round((y - top) * scale) + margin

    for seg in terrain["segments"]:
        x1, y1, x2, y2 = (seg[key] for key in ("x1", "y1", "x2", "y2"))
        draw.line((point(x1, y1), point(x2, y2)), fill="#88c4ee" if x2 > x1 else "#435668", width=2)
    for rope in terrain.get("ladder_ropes", ()):
        draw.line((point(rope["x"], rope["y1"]), point(rope["x"], rope["y2"])), fill="#ffc274", width=2)
    for portal in terrain.get("portals", ()):
        if portal["type"] == 0:
            continue
        x, y = point(portal["x"], portal["y"])
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), outline="#f4f5f7", width=2)
    if platform_route:
        platforms = platform_route["platforms"]
        steps = platform_route["steps"]
        colors = {"walk": "#63e6ca", "climb": "#e9b66a", "drop": "#9b9cfa",
                  "jump_right": "#f8c2e2", "jump_left": "#f8c2e2"}
        markers = []
        for previous, target in zip(steps[-1:] + steps[:-1], steps):
            start, x1 = previous[:2]
            end, x2, *detail = target
            action = detail[0] if detail else "walk"
            x1, y1 = point(x1, platforms[start]["y"])
            x2, y2 = point(x2, platforms[end]["y"])
            color = colors[action]
            draw.line((x1, y1, x2, y2), fill=color, width=2)
            markers.append((x2, y2, color, 2 if action == "walk" else 3))
        for x, y, color, radius in markers:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color, outline=background)
    return image


def draft_same_platform_endpoint(terrain, registration, region, anchor):
    """Extend one manually placed route point along confirmed flat terrain."""
    if terrain.get("map_id") not in CALIBRATED_DRAFT_MAPS or registration is None or registration.score < .73:
        return None
    mini = terrain["minimap"]
    pixels_per_world = 1 / (2 ** mini["mag"])
    if (abs(mini["asset_width"] - mini["world_width"] * pixels_per_world) > 1
            or abs(mini["asset_height"] - mini["world_height"] * pixels_per_world) > 1):
        return None
    x0 = registration.x - region["left"]
    y0 = registration.y - region["top"]
    sx = registration.width / mini["asset_width"] * pixels_per_world
    sy = registration.height / mini["asset_height"] * pixels_per_world
    ax, ay = anchor
    if not (x0 <= ax < x0 + registration.width and y0 <= ay < y0 + registration.height):
        return None
    anchor_world = (ax - x0) / sx - mini["center_x"]
    nearby_ground = set()
    for seg in terrain["segments"]:
        x1, x2 = seg["x1"], seg["x2"]
        if not x1 <= anchor_world <= x2 or x1 == x2:
            continue
        height = seg["y1"] + (seg["y2"] - seg["y1"]) * (anchor_world - x1) / (x2 - x1)
        gap = y0 + (height + mini["center_y"]) * sy - ay
        if -3 <= gap <= 12:
            nearby_ground.add(round(height, 3))
    if len(nearby_ground) != 1:
        return None
    ground = nearby_ground.pop()
    if not 4 <= y0 + (ground + mini["center_y"]) * sy - ay <= 9:
        return None

    spans = []
    for low, high in sorted((seg["x1"], seg["x2"]) for seg in terrain["segments"]
                            if seg["x2"] > seg["x1"] and seg["y1"] == seg["y2"] == ground):
        if spans and low <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(high, spans[-1][1]))
        else:
            spans.append((low, high))
    span = next((pair for pair in spans if pair[0] <= anchor_world <= pair[1]), None)
    if span is None:
        return None

    center_x = mini["center_x"]
    left = max(0, x0 + (span[0] + center_x) * sx + 8)
    right = min(region["width"] - 1, x0 + (span[1] + center_x) * sx - 8)
    for portal in terrain.get("portals", ()):
        if portal["type"] == 0 or abs(portal["y"] - ground) * sy > 10:
            continue
        px = x0 + (portal["x"] + center_x) * sx
        if abs(px - ax) <= 8:
            return None
        if px < ax:
            left = max(left, px + 8)
        else:
            right = min(right, px - 8)
    if not left <= ax <= right:
        return None

    # Keep the draft local and leave at least twice the normal stop tolerance
    # before a ledge or portal. A short or discontinuous span is insufficient.
    left_x = max(math.ceil(left), ax - 20)
    right_x = min(math.floor(right), ax + 20)
    endpoint_x = left_x if ax - left_x >= right_x - ax else right_x
    return [endpoint_x, ay] if abs(endpoint_x - ax) >= 14 else None


def _horizontal_span_contains(segments, y, left, right):
    reach = left
    for start, end in sorted((s["x1"], s["x2"]) for s in segments
                             if s["x1"] < s["x2"] and s["y1"] == s["y2"] == y):
        if end < reach:
            continue
        if start > reach:
            return False
        reach = end
        if reach >= right:
            return True
    return False


def _drop_column_is_clear(segments, x, upper_y, lower_y):
    left, right = x - 48, x + 48
    for s in segments:
        x1, x2 = s["x1"], s["x2"]
        if x2 < left or right < x1 or x1 >= x2:
            continue
        y1, y2 = s["y1"], s["y2"]
        height_left = y1 + (y2 - y1) * (max(left, x1) - x1) / (x2 - x1)
        height_right = y1 + (y2 - y1) * (min(right, x2) - x1) / (x2 - x1)
        if max(height_left, height_right) > upper_y and min(height_left, height_right) < lower_y:
            return False
    return True


def draft_world_route(terrain, world_route, registration, region, observed):
    """Project a connected WZ route into current minimap-dot coordinates."""
    if registration is None or terrain is None or world_route is None:
        return None
    try:
        pack = terrain["source_pack"]
        if (terrain["schema_version"] != 1 or world_route["schema_version"] != 1
                or world_route["map_id"] != terrain["map_id"] or not pack["matches_installed"]
                or world_route["source_pack_sha256"] != pack["sha256"]):
            return None
        ax, ay, confidence = observed
        if (not all(math.isfinite(value) for value in (ax, ay, confidence, registration.score))
                or not .70 <= confidence <= 1.0 or not .73 <= registration.score <= 1.0):
            return None

        mini = terrain["minimap"]
        scale = 2 ** mini["mag"]
        asset_w, asset_h = mini["asset_width"], mini["asset_height"]
        if (min(asset_w, asset_h) <= 0
                or abs(asset_w - mini["world_width"] / scale) > 1
                or abs(asset_h - mini["world_height"] / scale) > 1):
            return None
        scale_x = registration.width / asset_w
        scale_y = registration.height / asset_h
        if not (.80 <= scale_x <= 1.20 and .80 <= scale_y <= 1.20 and abs(scale_x-scale_y) <= .04):
            return None
        sx, sy = scale_x / scale, scale_y / scale
        center_x, center_y = mini["center_x"], mini["center_y"]
        x0 = registration.x - region["left"]
        y0 = registration.y - region["top"]
        x_limit, y_limit = x0 + registration.width, y0 + registration.height
        if not (0 <= x0 <= ax < x_limit <= region["width"]
                and 0 <= y0 <= ay < y_limit <= region["height"]):
            return None

        plans = world_route["layers"]
        heights = [plan["ground_y"] for plan in plans]
        if len(heights) < 2 or any(high >= low for low, high in zip(heights, heights[1:])):
            return None
        segments = terrain["segments"]
        world_x = (ax - x0) / sx - center_x
        evidence = set()
        for s in segments:
            x1, x2 = s["x1"], s["x2"]
            if not x1 <= world_x <= x2 or x1 >= x2:
                continue
            y = s["y1"] + (s["y2"] - s["y1"]) * (world_x - x1) / (x2 - x1)
            gap = y0 + (y + center_y) * sy - ay
            if 4 <= gap <= 9:
                evidence.add(round(y, 3))
        if len(evidence) != 1:
            return None
        ground_y = evidence.pop()
        if ground_y not in heights:
            return None
        dot_gap = y0 + (ground_y + center_y) * sy - ay

        def project(x, y):
            return [round(x0 + (x + center_x) * sx), round(y0 + (y + center_y) * sy - dot_gap)]

        layers = []
        ordered = world_route.get("ordered_waypoints") is True
        spans = []
        for plan, y in zip(plans, heights):
            waypoints = plan["waypoints"]
            if len(waypoints) < 2 or any(py != y for _, py in waypoints):
                return None
            xs = [x for x, _ in waypoints]
            left, right = min(xs), max(xs)
            forward = sorted(set(xs))
            if (xs != forward and (not ordered or xs != forward[::-1])
                    or not _horizontal_span_contains(segments, y, left, right)):
                return None
            if y == ground_y and not _horizontal_span_contains(segments, y, min(world_x, left), max(world_x, right)):
                return None
            if any(portal["type"] and left - 96 <= portal["x"] <= right + 96
                   and abs(portal["y"] - y) <= 48 for portal in terrain["portals"]):
                return None
            spans.append((left, right))
            layers.append({"waypoints": [project(x, y) for x in xs], "climb_points": []})

        by_id = {ladder["id"]: ladder for ladder in terrain["ladder_ropes"]}
        rope_tops = []
        boundaries = []
        points = [point for layer in layers for point in layer["waypoints"]]
        for i, (low_y, high_y) in enumerate(zip(heights, heights[1:])):
            adjacent = (low_y, high_y)

            def connects(x, margin):
                return all(_horizontal_span_contains(segments, y, min(left, x - margin), max(right, x + margin))
                           for y, (left, right) in zip(adjacent, spans[i:i+2]))

            if not plans[i]["ladders"] or not plans[i+1]["drop_xs"]:
                return None
            for link in plans[i]["ladders"]:
                x, base_y = link["foot"]
                top_x, top_y = link["top"]
                ladder = by_id[link["id"]]
                if (x != top_x or x != ladder["x"] or (base_y, top_y) != adjacent
                        or not 0 <= ladder["y1"] - top_y <= 8 or not 0 <= base_y - ladder["y2"] <= 22
                        or not connects(x, 1)):
                    return None
                base, top = project(x, base_y), project(x, top_y)
                layers[i]["climb_points"].append(base)
                rope_tops.append(top)
                points.extend((base, top))

            drop_xs = plans[i+1]["drop_xs"]
            if any(not _drop_column_is_clear(segments, x, high_y, low_y) or not connects(x, 48)
                   for x in drop_xs):
                return None
            drops = [project(x, high_y) for x in drop_xs]
            layers[i+1]["drop_xs"] = [point[0] for point in drops]
            points.extend(drops)
            boundary = project(0, (high_y + low_y) / 2)[1]
            low_dot_y, high_dot_y = project(0, low_y)[1], project(0, high_y)[1]
            if low_dot_y - high_dot_y < 7 or not high_dot_y < boundary < low_dot_y:
                return None
            boundaries.append(boundary)

        if any(not (x0 <= x < x_limit and y0 <= y < y_limit) for x, y in points):
            return None
        route = {"layers": layers, "layer_bounds": boundaries, "rope_tops": rope_tops, "recorded_route": True}
        if ordered:
            route["ordered_waypoints"] = True
        return route
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        return None
