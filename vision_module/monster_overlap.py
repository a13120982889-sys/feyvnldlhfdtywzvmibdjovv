from dataclasses import dataclass

try:
    from .monster_tracker import _iou
except ImportError:
    from monster_tracker import _iou


@dataclass(frozen=True)
class _Anchor:
    box: tuple
    tick: int
    dx: float
    dy: float


def _near_player(box, player):
    x, y, w, h = box
    px, py, pw, ph = player
    return x < px + pw + 18 and x + w > px - 18 and y < py + ph + 14 and y + h > py - 14


class MonsterOverlapRecovery:
    MAX_MISSED_FRAMES = 2

    def __init__(self):
        self.reset()

    def reset(self):
        self._tick = 0
        self._previous = ()
        self._anchors = []

    def _predictions(self, player, tick):
        if player is None:
            return []
        predicted = []
        for anchor in self._anchors:
            age = tick - anchor.tick
            if age > self.MAX_MISSED_FRAMES:
                continue
            x, y, w, h = anchor.box
            box = (x + age * anchor.dx, y + age * anchor.dy, w, h)
            if _near_player(box, player):
                predicted.append(box)
        return predicted

    def wants_weak(self, player):
        return bool(self._predictions(player, self._tick + 1))

    def update(self, strong, weak, player):
        self._tick += 1
        recovered = []
        seen = list(strong)
        for anchor in self._predictions(player, self._tick):
            if any(_iou(anchor, m[1:5]) >= 0.30 for m in seen):
                continue
            plausible = []
            for mob in weak:
                x, y, w, h = mob[1:5]
                similarity = _iou(anchor, (x, y, w, h))
                if similarity >= 0.45 and abs(y + h - anchor[1] - anchor[3]) <= 14:
                    plausible.append((similarity + mob[0], mob))
            best = max(plausible, key=lambda item: item[0], default=None)
            if best is not None and not any(_iou(best[1][1:5], m[1:5]) >= 0.50 for m in seen):
                recovered.append(best[1])
                seen.append(best[1])

        current = tuple(tuple(m[1:5]) for m in strong)
        new_anchors = []
        for box in current:
            previous = max(self._previous, key=lambda item: _iou(item, box), default=None)
            if previous is None or _iou(previous, box) < 0.16:
                continue
            dx, dy = box[0] - previous[0], box[1] - previous[1]
            if abs(dx) <= 24 and abs(dy) <= 12:
                new_anchors.append(_Anchor(box, self._tick, dx, dy))
        self._anchors = new_anchors + [a for a in self._anchors if self._tick - a.tick < self.MAX_MISSED_FRAMES
                                       and not any(_iou(a.box, box) >= 0.30 for box in current)]
        self._previous = current
        return recovered
