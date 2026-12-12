# -*- coding: utf-8 -*-
"""Measured monsters and bounded predictions. Only current measurements can authorize attacks."""
from __future__ import annotations

import time

if __package__:
    from .tomb_health_bar import has_monster_health_bar
else:
    from tomb_health_bar import has_monster_health_bar


class CloseTargetTracker:
    """One acknowledged close-range attack. Predictions never become observations."""
    MAX_AGE = .18
    MAX_MISSES = 4

    def __init__(self):
        self.attack = None
        self.result = None
        self.stamp = None

    def observe(self, attack, frame, stamp, owner, bounds, measured, dying):
        if attack is None:
            self.attack = self.result = self.stamp = None
            return None
        if attack is not self.attack:
            self.attack = attack
            self.box, self.score = attack.box, attack.score
            self.last_seen = self.stamp = attack.captured
            self.misses = 0
            self.result = None
        if stamp <= self.stamp:
            return self.result if stamp == self.stamp else None
        self.stamp = stamp
        if stamp < attack.submitted:
            return None
        if self.result and self.result["status"] not in ("held", "visible"):
            # Do not rearm a lost target because a bar or a different monster reappears.
            self.result = dict(self.result, stamp=stamp)
            return self.result

        def publish(status, pred=None):
            self.result = dict(status=status, submitted=attack.submitted, stamp=stamp,
                               deadline=self.last_seen + self.MAX_AGE, pred=pred)
            return self.result

        x, y, w, h = self.box
        cx, cy = x + w / 2, y + h / 2

        def matches(row):
            _, mx, my, mw, mh = row[:5]
            return (abs(cx - mx - mw / 2) <= max(w, mw) / 2
                    and abs(cy - my - mh / 2) <= max(h, mh) / 2)

        left, top, right, bottom = bounds

        def inside(rect):
            mx, my, mw, mh = rect
            return (mw > 0 and mh > 0 and left <= mx + mw / 2 <= right
                    and top <= my + mh / 2 <= bottom
                    and my + mh >= owner[1] - 14 and my <= owner[1] + owner[3] + 14)

        if any(matches(d) for d in dying):
            return publish("dying")
        live = [m for m in measured if len(m) >= 5 and (len(m) < 6 or m[5] != "pred")
                and inside(m[1:5])]
        same = [m for m in live if matches(m)]
        if same:
            best = max(same, key=lambda m: _iou(self.box, m[1:5]))
            self.box, self.score = tuple(best[1:5]), best[0]
            self.last_seen = stamp
            self.misses = 0
            return publish("visible")
        # An observed target leaving the box is not an occlusion.
        if (live or not inside(self.box)
                or any(matches(m) for m in measured if len(m) >= 5 and (len(m) < 6 or m[5] != "pred"))):
            return publish("changed")
        self.misses += 1
        if self.misses > self.MAX_MISSES or stamp >= self.last_seen + self.MAX_AGE:
            return publish("expired")
        if not has_monster_health_bar(frame, self.box):
            return publish("bar_lost")
        # No velocity extrapolation at melee distance, even when the player turns.
        return publish("held", (self.score, *self.box, "pred"))


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / max(1.0, aw * ah + bw * bh - inter)


class _Track:
    __slots__ = ("bbox", "score", "vx", "vy", "age", "hits", "misses", "name", "frames",
                 "t0", "last_seen", "last_box", "streak", "verified", "v_tries", "v_hits", "drift", "urgent")

    def __init__(self, bbox, score, name="", now=None):
        self.bbox = [float(v) for v in bbox]
        self.score = float(score)
        self.vx = 0.0
        self.vy = 0.0
        self.age = 1
        self.hits = 1
        self.misses = 0
        self.frames = 1
        self.name = name
        self.t0 = now if now is not None else time.monotonic()
        self.last_seen = self.t0
        self.streak = 1
        self.last_box = tuple(self.bbox)
        self.verified = None          # None=待复检 / True=确认是真 / False=判假
        self.v_tries = 0
        self.v_hits = 0
        self.drift = 0.0              # 连续补框期间累计漂移
        self.urgent = False           # 刚被攻击过 -> 下一帧必须复检一次

    def center(self):
        x, y, w, h = self.bbox
        return x + w * 0.5, y + h * 0.5

    def predict(self, decay=0.88, max_drift=70.0):
        """水平+垂直匀速预测，但**速度逐帧衰减**、**累计漂移封顶**。

        以前是速度不变一直外推，怪一消失框就一路飘走（越补越离谱）。
        """
        x, y, w, h = self.bbox
        dx, dy = self.vx, self.vy
        # 漂移封顶：已经补出去很远了就别再推，免得框飘到十万八千里
        if self.drift + abs(dx) + abs(dy) > max_drift:
            k = max(0.0, (max_drift - self.drift)) / max(1e-6, abs(dx) + abs(dy))
            dx *= k
            dy *= k
        self.bbox = [x + dx, y + dy, w, h]
        self.drift += abs(dx) + abs(dy)
        self.vx *= decay
        self.vy *= decay
        return self.bbox


class MonsterTracker:
    def __init__(self, config=None, log=None):
        cfg = dict(config or {})
        self.enabled = bool(cfg.get("track_enable", True))
        self.iou_thr = float(cfg.get("track_iou", 0.20))
        self.max_dist = float(cfg.get("track_max_dist", 90))
        self.max_vx = float(cfg.get("track_max_vx", 30.0))      # 每帧最大水平位移(px)
        self.max_vy = float(cfg.get("track_max_vy", 24.0))      # 每帧最大垂直位移(px)
        self.smooth = float(cfg.get("track_smooth", 0.45))      # 速度平滑

        # ---- 立即锁定 + 短锁定期 ----
        self.new_lock_sec = float(cfg.get("track_new_lock_sec", 0.5))   # 没确认前最多锁这么久
        self.verify_every = max(1, int(cfg.get("track_verify_every", 4)))  # 每几帧复检一次
        self.verify_max_tries = max(1, int(cfg.get("track_verify_tries", 4)))  # 试几次没中就判假
        self.verify_min_hits = max(1, int(cfg.get("track_verify_hits", 1)))    # 中几次算确认

        # ---- 长期跟踪（已确认后抗遮挡）----
        self.max_miss = int(cfg.get("track_max_miss", 8))
        self.pred_min_score = float(cfg.get("track_pred_min_score", 0.35))
        self.pred_decay = float(cfg.get("track_pred_decay", 0.88))
        self.pred_max_drift = float(cfg.get("track_pred_max_drift", 70.0))

        self.log = log or (lambda s: None)
        self.tracks = []
        self._seq = 0
        self.stats = {"new": 0, "confirmed": 0, "fake": 0, "dropped": 0, "killed": 0}

    def reset(self):
        self.tracks = []

    # ---------- 供面板做"定向复检" ----------
    def mark_attack(self, target_x=None):
        """将刚攻击的目标优先与最新检测结果比较。"""
        try:
            best, bi = 1e9, -1
            for i, t in enumerate(self.tracks):
                cx, cy = t.center()
                d = abs(cx - target_x) if target_x is not None else t.misses
                if d < best:
                    best, bi = d, i
            if bi >= 0:
                self.tracks[bi].urgent = True
        except Exception:
            pass

    def pending_verify(self, limit=1, urgent_first=True):
        """返回需要复检的 [(序号, 框, 是否急检), ...]。

        急检（刚被攻击过的目标）优先，而且不受"每 N 帧"的限制。
        """
        now = time.monotonic()
        urgent, normal = [], []
        for i, t in enumerate(self.tracks):
            box = tuple(int(v) for v in t.bbox)
            if t.urgent:
                urgent.append((i, box, True))
            elif t.verified is None and (now - t.t0) <= self.new_lock_sec + 0.6:
                normal.append((i, box, False))
        out = urgent + normal if urgent_first else normal + urgent
        return out[:limit]

    def verify(self, idx, hit):
        """复检结果回填。hit=True 命中（真的），False 没命中。"""
        try:
            t = self.tracks[idx]
        except Exception:
            return
        was_urgent = bool(getattr(t, "urgent", False))
        t.urgent = False
        if was_urgent and not hit:
            return
        t.v_tries += 1
        if hit:
            t.v_hits += 1
            if t.v_hits >= self.verify_min_hits:
                t.verified = True
                self.stats["confirmed"] += 1
        elif t.v_tries >= self.verify_max_tries:
            t.verified = False
            self.stats["fake"] += 1

    def update(self, dets, now=None):
        """dets: [(score,x,y,w,h[,name]), ...] → 返回稳定后的框列表。"""
        now = now if now is not None else time.monotonic()
        if not self.enabled:
            out = []
            for d in dets:
                nm = d[5] if len(d) > 5 else ""
                out.append((float(d[0]), int(d[1]), int(d[2]), int(d[3]), int(d[4]), nm))
            return out

        # 1) 所有轨迹先推进一帧、记一次未命中
        for t in self.tracks:
            t.predict(self.pred_decay, self.pred_max_drift)
            t.misses += 1
            t.frames += 1

        # 2) 贪心匹配（按分数从高到低）
        order = sorted((i for i, row in enumerate(dets) if len(row) < 6 or row[5] != "pred"),
                       key=lambda i: -float(dets[i][0]))
        used = set()
        for i in order:
            d = dets[i]
            db = (float(d[1]), float(d[2]), float(d[3]), float(d[4]))
            dcx, dcy = db[0] + db[2] * 0.5, db[1] + db[3] * 0.5
            best_i, best_cost = -1, 1e9
            for ti, t in enumerate(self.tracks):
                if ti in used or t.verified is False:
                    continue
                iou = _iou(db, t.bbox)
                tcx, tcy = t.center()
                dist = ((dcx - tcx) ** 2 + (dcy - tcy) ** 2) ** 0.5
                if abs(dcy - tcy) > max(70.0, db[3] * 1.4):     # 竖向差太多不算同一只
                    continue
                if iou >= self.iou_thr:
                    cost = 0.0 + (1.0 - iou)
                elif dist <= self.max_dist:
                    cost = 1.0 + dist / max(1.0, self.max_dist)
                else:
                    continue
                if cost < best_cost:
                    best_cost, best_i = cost, ti
            if best_i >= 0:
                t = self.tracks[best_i]
                used.add(best_i)
                nx, ny = db[0], db[1]
                dx = max(-self.max_vx, min(self.max_vx, nx - t.bbox[0]))
                dy = max(-self.max_vy, min(self.max_vy, ny - t.bbox[1]))
                t.vx = (1.0 - self.smooth) * t.vx + self.smooth * dx
                t.vy = (1.0 - self.smooth) * t.vy + self.smooth * dy
                t.bbox = [nx, ny, db[2], db[3]]
                t.score = 0.5 * t.score + 0.5 * float(d[0])
                if now > t.last_seen:
                    t.streak = t.streak + 1 if t.misses == 1 and now - t.last_seen <= .25 else 1
                t.last_seen, t.last_box = now, tuple(t.bbox)
                t.hits += 1
                t.misses = 0
                t.drift = 0.0                     # 又看到了 -> 漂移清零
                t.age += 1
                # 复检期间又亲眼看到 -> 直接算确认（不用等复检）
                if t.verified is None:
                    t.v_hits += 1
                    if t.v_hits >= self.verify_min_hits:
                        t.verified = True
                        self.stats["confirmed"] += 1
                if len(d) > 5 and d[5]:
                    t.name = d[5]
            else:
                nm = d[5] if len(d) > 5 else ""
                used.add(len(self.tracks))
                self.tracks.append(_Track(db, float(d[0]), nm, now))
                self.stats["new"] += 1

        # 3) 淘汰
        keep = []
        for t in self.tracks:
            if t.verified is False:
                self.stats["dropped"] += 1
                continue
            if t.verified:
                leash = self.max_miss                       # 已确认：抗遮挡补框
            else:
                leash = max(1, int(self.new_lock_sec * 20)) # 未确认：只锁短时间
            if t.misses > leash:
                self.stats["dropped"] += 1
                continue
            keep.append(t)
        self.tracks = keep

        # 4) 输出
        out = []
        for t in self.tracks:
            if t.misses == 0:
                out.append((float(max(0.0, min(1.0, t.score))), int(t.bbox[0]),
                            int(t.bbox[1]), int(t.bbox[2]), int(t.bbox[3]), t.name))
                continue
            # Keep tentative tracks for matching only. No one-frame background ghosts.
            if (not t.verified or t.streak < 2 or t.score < self.pred_min_score
                    or t.misses > CloseTargetTracker.MAX_MISSES
                    or not 0 <= now - t.last_seen < CloseTargetTracker.MAX_AGE):
                continue
            sc = t.score * (1.0 - 0.05 * t.misses)
            out.append((float(max(0.0, min(1.0, sc))), *map(int, t.last_box), "pred"))
        return out

    def debug_stats(self):
        return dict(self.stats, alive=len(self.tracks),
                    confirmed=sum(1 for t in self.tracks if t.verified),
                    pending=sum(1 for t in self.tracks if t.verified is None))
