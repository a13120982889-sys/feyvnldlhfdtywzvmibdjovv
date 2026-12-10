# -*- coding: utf-8 -*-
"""
tracker_v2.py  --  RigidInit+MultiTrack target tracker (fusion of the working pieces).

Design (matches the handoff "final algorithm"):
  * INIT (Step A): during the 5s countdown the target is a WHITE figure at the CENTRE.
    We lock it by "model-detected candidate that is closest to the panel centre AND has the
    highest in-box whiteness" (this rejects the blue/white countdown digits and title bars).
    Once confirmed we LEARN a rigid outline template from its box.
  * PER-FRAME (Step B): the single-class detector gives "figure location" candidates (any shape).
    We keep a multi-object Kalman track set (so each candidate carries a velocity).  The target
    is the track that (a) keeps an UNCHANGED (rigid) outline -> best multi-rotation template match,
    and (b) associates inside the prediction gate.  Decoys deform in place -> low template score.
    Kalman constant-velocity + coast bridges transparent / occluded stretches; re-acquire inside
    the prediction window when the target reappears.
  * Because at low contrast template matching can be dominated by the swirl, the detector stays
    PRIMARY and rigid-consistency + motion are AUXILIARY (template score only boosts re-acquire).

Everything is additive on top of the working `tracker.py` TargetTracker so we never regress the
triangle-round result (currently ~17px).  Set `use_template=False` to fall back to pure motion.
"""
from __future__ import annotations
import math
import numpy as np
import cv2


# ---------------------------------------------------------------- Kalman
class Kalman2D:
    DT = 1.0
    def __init__(self, x, y, vx=0.0, vy=0.0):
        self.F = np.array([[1,0,1,0],[0,1,0,1],[0,0,1,0],[0,0,0,1]], np.float32)
        self.H = np.array([[1,0,0,0],[0,1,0,0]], np.float32)
        self.P = np.eye(4, dtype=np.float32)*20.0
        self.Q = np.eye(4, dtype=np.float32)*0.05
        self.Q[2:, 2:] *= 0.5
        self.R = np.eye(2, dtype=np.float32)*5.0
        self.x = np.array([x, y, vx, vy], np.float32)
    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x[:2]
    def update(self, mx, my):
        z = np.array([mx, my], np.float32)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        return self.x[:2]


# ---------------------------------------------------------------- helpers
def _highpass(g):
    hp = cv2.GaussianBlur(g, (0, 0), 3) - cv2.GaussianBlur(g, (0, 0), 13)
    return cv2.normalize(hp, None, 0, 255, cv2.NORM_MINMAX)


def _rot(img, ang):
    hh, ww = img.shape
    d = int(np.hypot(hh, ww)) + 2
    M = cv2.getRotationMatrix2D((ww / 2, hh / 2), ang, 1)
    M[0, 2] += (d - ww) / 2
    M[1, 2] += (d - hh) / 2
    return cv2.warpAffine(img, M, (d, d), borderValue=128)


class Track:
    def __init__(self, tid, cx, cy, box_w, box_h, conf, frame):
        self.id = tid
        self.kf = Kalman2D(cx, cy)
        self.box_w = box_w
        self.box_h = box_h
        self.conf = conf
        self.created = frame
        self.age = 0
        self.missed = 0
        self.hits = 1
        self.hist = [(float(cx), float(cy))]
        self.disp = 0.0
        self.is_target = False
        self.rigid = False
        self.seed = False          # flagged as the init-locked target
        self.tpl_score = 0.0       # last rigid-template score (when template used)
        self.last_box = (box_w, box_h)

    def predict(self):
        self.kf.predict()
        self.missed += 1

    def update(self, cx, cy, box_w, box_h, conf):
        self.kf.update(cx, cy)
        self.box_w, self.box_h = box_w, box_h
        self.last_box = (box_w, box_h)
        self.conf = conf
        self.hits += 1
        self.age += 1
        self.missed = 0
        self.hist.append((float(cx), float(cy)))
        if len(self.hist) > 40:
            self.hist.pop(0)
        if len(self.hist) >= 2:
            x0, y0 = self.hist[0]
            self.disp = math.hypot(cx - x0, cy - y0)

    @property
    def center(self):
        return (float(self.kf.x[0]), float(self.kf.x[1]))


# ---------------------------------------------------------------- tracker
class RigidTargetTracker:
    def __init__(self, roi, gate=60.0, confirm=3, max_lost=22,
                 init_win=3, seed_white=30.0, seed_center_frac=0.22,
                 use_template=True, rotations=(-30, -20, -10, 0, 10, 20, 30),
                 tpl_norm=(56, 56), match_thr=0.42,
                 min_target_disp=34.0, rigid_pt_rad=40.0):
        self.roi = tuple(map(int, roi))
        self.gate = gate
        self.confirm = confirm
        self.max_lost = max_lost
        self.init_win = init_win
        self.seed_white = seed_white          # min mean in-box whiteness to be a seed candidate
        self.seed_center_frac = seed_center_frac  # max centre offset (fraction of H) to be central
        self.use_template = use_template
        self.rotations = list(rotations)
        self.tpl_norm = tpl_norm
        self.match_thr = match_thr
        self.min_target_disp = min_target_disp
        self.rigid_pt_rad = rigid_pt_rad
        self.reset()

    def reset(self):
        self.tracks = {}
        self.next_id = 1
        self.frame = 0
        self.rigid_map = []
        self.target = None
        self.state = "SEARCH"
        self.seed_id = None
        self._seed_pts = []
        self.template = None
        self._seed_gray = None
        self._coast_pt = None
        # rotation state of the target (learned at countdown): the target rotates at a CONSTANT
        # speed+direction, so we can narrow the template search to the predicted rotation angle.
        self.tgt_angle = None
        self.tgt_angvel = 0.0

    # ---- ROI / coords ------------------------------------------------
    def crop(self, frame):
        x1, y1, x2, y2 = self.roi
        return frame[y1:y2, x1:x2]

    def roi_to_abs(self, p):
        x1, y1, _, _ = self.roi
        return (p[0] + x1, p[1] + y1)

    # ---- whiteness of a box (HSV whiteness = V - S, mean inside box) ---
    def _box_whiteness(self, bgr, cx, cy, w, h):
        Hh, Ww = bgr.shape[:2]
        x0 = int(max(0, cx - w / 2)); y0 = int(max(0, cy - h / 2))
        x1 = int(min(Ww, cx + w / 2)); y1 = int(min(Hh, cy + h / 2))
        if x1 <= x0 or y1 <= y0:
            return 0.0
        sub = bgr[y0:y1, x0:x1]
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        v = hsv[..., 2].astype(np.float32); s = hsv[..., 1].astype(np.float32)
        return float((v - s).mean())

    # ---- init: choose the seed candidate (closest to centre + whitest) ----
    def _score_seed(self, bgr, det):
        cx, cy, w, h, conf = det
        Hh, Ww = bgr.shape[:2]
        wht = self._box_whiteness(bgr, cx, cy, w, h)
        dc = math.hypot(cx - Ww * 0.50, cy - Hh * 0.47)
        closeness = math.exp(-dc / (0.32 * Hh))
        score = (wht / 160.0) * closeness
        return score, wht, dc

    def _pick_seed(self, bgr, dets):
        best = None
        for det in dets:
            score, wht, dc = self._score_seed(bgr, det)
            if wht < self.seed_white:
                continue
            if dc > self.seed_center_frac * bgr.shape[0]:
                continue
            if best is None or score > best[0]:
                best = (score, det, wht, dc)
        return best

    # ---- template learn / match --------------------------------------
    def _learn_template(self, bgr, cx, cy, w, h):
        """Learn the target's TRANSPARENT-phase outline while it is still a clear WHITE figure
        (the user's insight: do the heavy prep during the 5s countdown).  We isolate the white
        target, take its external contour, and draw it as a thin HOLLOW outline -> this is what
        the target looks like after it becomes transparent, so matching it is more accurate than
        a solid/highpass template."""
        pad = 4
        x0 = int(max(0, cx - w / 2 - pad)); y0 = int(max(0, cy - h / 2 - pad))
        x1 = int(min(bgr.shape[1], cx + w / 2 + pad)); y1 = int(min(bgr.shape[0], cy + h / 2 + pad))
        sub = bgr[y0:y1, x0:x1]
        if sub.size == 0:
            return
        hsv = cv2.cvtColor(sub, cv2.COLOR_BGR2HSV)
        wh = hsv[..., 2].astype(np.float32) - hsv[..., 1].astype(np.float32)
        # adaptive threshold: top-bright white blob (the target), reject swirl/overlays
        thr = max(90.0, float(np.percentile(wh, 75)))
        mask = (wh >= thr).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(mask, 8)
        if n <= 1 or np.max(st[1:, 4]) < 40:
            # fallback: high-pass edges
            gray = _highpass(cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY))
            tpl = gray.astype(np.float32)
        else:
            l = int(np.argmax(st[1:, 4]) + 1)
            cm = (lab == l).astype(np.uint8)
            cnts, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            out = np.zeros_like(cm, np.uint8)
            if cnts:
                cv2.drawContours(out, cnts, -1, 255, 2)   # hollow outline (transparent look)
            else:
                out = cm * 255
            tpl = out.astype(np.float32)
        tpl = cv2.resize(tpl, self.tpl_norm, interpolation=cv2.INTER_AREA)
        tpl = cv2.normalize(tpl, None, 0, 255, cv2.NORM_MINMAX)
        self.template = tpl

    def _match_at(self, gray, cx, cy, w, h):
        if self.template is None:
            return None, 0.0
        rw, rh = self.tpl_norm
        win_r = int(max(rw, rh) * 0.9)
        x0 = int(max(0, cx - win_r)); y0 = int(max(0, cy - win_r))
        x1 = int(min(gray.shape[1], cx + win_r)); y1 = int(min(gray.shape[0], cy + win_r))
        win = gray[y0:y1, x0:x1]
        if win.size == 0 or win.shape[0] < rh or win.shape[1] < rw:
            return None, 0.0
        # binarize edges: the target outline is RIGID but may be very FAINT (low amplitude).
        # Converting to a binary edge map removes contrast sensitivity so the faint contour
        # still yields a strong correlation vs the (rotating) hollow template.
        winb = (win > 40).astype(np.uint8)
        # rotation-aware: the target rotates at a CONSTANT speed+direction, so (once learned) only
        # search a narrow band around the predicted rotation -> more specific than a full sweep.
        tgt_rot = None
        if self.tgt_angle is not None:
            tgt_rot = (self.tgt_angle + self.tgt_angvel) % 360.0
            band = 15.0
            rots = [a for a in self.rotations if abs(((a - tgt_rot + 180) % 360.0) - 180) <= band]
            if not rots:
                rots = self.rotations
        else:
            rots = self.rotations
        best = -1.0; ba = None
        for ang in rots:
            tb = _rot(self.template, ang)
            if tb.shape[0] > win.shape[0] + 6 or tb.shape[1] > win.shape[1] + 6:
                tb = cv2.resize(tb, (min(rw, win.shape[1] - 2), min(rh, win.shape[0] - 2)))
            if tb.shape[0] >= win.shape[0] or tb.shape[1] >= win.shape[1]:
                tb = tb[:win.shape[0] - 1, :win.shape[1] - 1]
            if tb.shape[0] < 10 or tb.shape[1] < 10:
                continue
            tbb = (tb > 0).astype(np.uint8)
            res = cv2.matchTemplate(winb.astype(np.float32), tbb.astype(np.float32), cv2.TM_CCORR_NORMED)
            _, mx, _, _ = cv2.minMaxLoc(res)
            if mx > best:
                best = mx
                ba = (x0, y0, ang)
        return ba, best

    def _track_by_correlation(self, bgr, px, py):
        """Motion-constrained rigid-contour correlation tracker.  The target outline is RIGID (it
        only translates + rotates, never deforms), so searching a TIGHT window around the predicted
        position for the (binarized-edge) hollow template follows the faint moving target frame-by-
        frame and does NOT jump to the static, deforming decoys.  Returns (pos, score) or (None,-1)."""
        if self.template is None:
            return None, -1.0
        gray = _highpass(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        rw, rh = self.tpl_norm
        win_r = int(max(rw, rh) * 0.9)
        H, W = gray.shape
        x0 = int(max(0, px - win_r)); y0 = int(max(0, py - win_r))
        x1 = int(min(W, px + win_r)); y1 = int(min(H, py + win_r))
        win = gray[y0:y1, x0:x1]
        if win.size == 0 or win.shape[0] < rh or win.shape[1] < rw:
            return None, -1.0
        winb = (win > 40).astype(np.uint8)
        # rotation-aware: the target rotates at a CONSTANT speed+direction, so (once learned) only
        # search a narrow band around the predicted rotation -> more specific than a full sweep.
        tgt_rot = None
        if self.tgt_angle is not None:
            tgt_rot = (self.tgt_angle + self.tgt_angvel) % 360.0
            band = 15.0
            rots = [a for a in self.rotations if abs(((a - tgt_rot + 180) % 360.0) - 180) <= band]
            if not rots:
                rots = self.rotations
        else:
            rots = self.rotations
        best = -1.0; ba = None
        for ang in rots:
            tb = _rot(self.template, ang)
            if tb.shape[0] > win.shape[0] + 6 or tb.shape[1] > win.shape[1] + 6:
                tb = cv2.resize(tb, (min(rw, win.shape[1] - 2), min(rh, win.shape[0] - 2)))
            if tb.shape[0] >= win.shape[0] or tb.shape[1] >= win.shape[1]:
                tb = tb[:win.shape[0] - 1, :win.shape[1] - 1]
            if tb.shape[0] < 10 or tb.shape[1] < 10:
                continue
            tbb = (tb > 0).astype(np.uint8)
            res = cv2.matchTemplate(winb.astype(np.float32), tbb.astype(np.float32), cv2.TM_CCORR_NORMED)
            _, mx, _, ml = cv2.minMaxLoc(res)
            if mx > best:
                best = mx
                ba = (x0 + ml[0] + tbb.shape[1] / 2, y0 + ml[1] + tbb.shape[0] / 2, ang)
        return ba, best

    # ---- association (seed gets first pick, skipping rigid decoy points) ----
    def _associate(self, dets):
        used = set()
        pairs = []
        # 1) the locked seed target takes the best NON-RIGID detection inside the gate,
        #    scored by closeness-to-prediction * confidence (so a decoy at the prediction
        #    doesn't steal the target).
        if self.seed_id is not None and self.seed_id in self.tracks:
            t = self.tracks[self.seed_id]
            px, py = self._seed_pred(t)
            best, bs, bj = None, -1e9, None
            for j, (cx, cy, w, h, conf) in enumerate(dets):
                if self._on_rigid((cx, cy)):
                    continue
                d = math.hypot(cx - px, cy - py)
                if d > self.gate:
                    continue
                s = math.exp(-d / (0.6 * self.gate)) * conf
                if s > bs:
                    bs, best, bj = s, (cx, cy, w, h, conf), j
            if best is not None:
                pairs.append((self.seed_id, bj, d))
                used.add(bj)
        # 2) all other tracks (exclude the seed) match the remaining detections.
        for t in list(self.tracks.values()):
            if t.id == self.seed_id:
                continue
            px, py = t.center
            best, bd = None, 1e9
            for j, (cx, cy, w, h, conf) in enumerate(dets):
                if j in used:
                    continue
                d = math.hypot(cx - px, cy - py)
                if d < bd:
                    bd, best = d, j
            if best is not None and bd <= self.gate:
                pairs.append((t.id, best, bd))
                used.add(best)
        return pairs, used

    def _on_rigid(self, p):
        for (rx, ry) in self.rigid_map:
            if math.hypot(p[0] - rx, p[1] - ry) < self.rigid_pt_rad:
                return True
        return False

    # ---- curve-aware prediction (the target moves with a smooth, curved turn) ----
    @staticmethod
    def _quad_next(hist, ahead=1.0):
        """Fit x(t), y(t) quadratically to the last measurements and extrapolate `ahead` steps.
        Captures the target's curved (non-straight) motion so association/coast follows the arc."""
        if len(hist) < 5:
            return None
        pts = hist[-10:]
        n = len(pts)
        t = np.arange(n, dtype=np.float32)
        cx = np.polyfit(t, np.array([p[0] for p in pts], np.float32), 2)
        cy = np.polyfit(t, np.array([p[1] for p in pts], np.float32), 2)
        tn = float(n - 1 + ahead)
        return (float(np.polyval(cx, tn)), float(np.polyval(cy, tn)))

    def _seed_pred(self, seed):
        q = self._quad_next(seed.hist, ahead=1.0)
        return q if q is not None else seed.center

    # ---- main ---------------------------------------------------------
    def update(self, frame, dets):
        self.frame += 1
        bgr = self.crop(frame)
        Hh, Ww = bgr.shape[:2]

        # predict all tracks
        for t in self.tracks.values():
            t.predict()

        # associate
        pairs, used = self._associate(dets)
        matched_ids = set()
        for tid, j, d in pairs:
            cx, cy, w, h, conf = dets[j]
            self.tracks[tid].update(cx, cy, w, h, conf)
            matched_ids.add(tid)
        for j in range(len(dets)):
            if j not in used:
                cx, cy, w, h, conf = dets[j]
                self.tracks[self.next_id] = Track(self.next_id, cx, cy, w, h, conf, self.frame)
                self.next_id += 1

        # ---- drop dead / out-of-bounds ghost tracks (never drop the seed) ----
        Hh, Ww = bgr.shape[:2]
        margin = 0.30
        dead = []
        for tid, t in self.tracks.items():
            if tid == self.seed_id:
                continue
            cx, cy = t.center
            if t.missed > self.max_lost:
                dead.append(tid)
            elif cx < -margin * Ww or cx > Ww * (1 + margin) or cy < -margin * Hh or cy > Hh * (1 + margin):
                dead.append(tid)
        for tid in dead:
            del self.tracks[tid]

        # ---- seed init (Step A): lock the white centre figure during countdown ----
        if self.seed_id is None:
            if dets:
                best = self._pick_seed(bgr, dets)
                if best is not None:
                    _, det, wht, dc = best
                    cx, cy, w, h, conf = det
                    self._seed_pts.append((cx, cy, w, h))
                    if len(self._seed_pts) > self.init_win:
                        self._seed_pts.pop(0)
                else:
                    if self._seed_pts:
                        self._seed_pts.pop(0)
            if len(self._seed_pts) >= self.init_win:
                cx, cy, w, h = self._seed_pts[-1]
                # learn the rigid outline template from the confirmed central white box
                if self.use_template:
                    self._learn_template(bgr, cx, cy, w, h)
                # fold into a track (or reuse nearest existing track as the seed)
                tid = None
                best = None
                for t in self.tracks.values():
                    d = math.hypot(t.center[0] - cx, t.center[1] - cy)
                    if best is None or d < best[0]:
                        best = (d, t.id)
                if best is not None and best[0] < self.gate:
                    tid = best[1]
                    self.tracks[tid].seed = True
                else:
                    tid = self.next_id
                    self.tracks[tid] = Track(tid, cx, cy, w, h, 0.9, self.frame)
                    self.tracks[tid].seed = True
                    self.next_id += 1
                self.seed_id = tid
                self.state = "TRACK"

        # ---- rigid map from static non-target detections ----------------
        self._update_rigid_map()

        # ---- select / follow the target ---------------------------------
        self._select_target(bgr, dets)

        t = self.target
        if t is None:
            return None
        if self.seed_id == t.id and self._coast_pt is not None:
            # keep the coast projection inside the (possibly oversized) panel so it never flies off
            Hh, Ww = bgr.shape[:2]
            cx = max(0, min(Ww, self._coast_pt[0])); cy = max(0, min(Hh, self._coast_pt[1]))
            return (cx, cy)
        return t.center

    # ---- rigid map (a confirmed static track = a decoy point; NEVER the seed target) ----
    def _update_rigid_map(self):
        rigid = []
        for t in self.tracks.values():
            if t.id == self.seed_id:
                continue
            if t.hits < self.confirm + 4:
                continue
            if t.disp <= 16.0 and t.missed == 0:
                t.rigid = True
                rigid.append(t.center)
            else:
                t.rigid = False
        if rigid:
            pts = self.rigid_map + rigid
            clusters = []
            for (x, y) in pts:
                merged = False
                for c in clusters:
                    if math.hypot(x - c[0] / c[2], y - c[1] / c[2]) < self.rigid_pt_rad:
                        c[0] += x; c[1] += y; c[2] += 1
                        merged = True
                        break
                if not merged:
                    clusters.append([x, y, 1])
            self.rigid_map = [(c[0] / c[2], c[1] / c[2]) for c in clusters]

    # ---- target selection ----------------------------------------------
    def _select_target(self, bgr, dets):
        # If we have a locked seed, follow it (single-target follow), coasting on miss.
        if self.seed_id is not None and self.seed_id in self.tracks:
            tr = self.tracks[self.seed_id]
            tr.is_target = True
            self.target = tr
            self.state = "TRACK" if tr.missed == 0 else ("PREDICT" if tr.missed <= self.max_lost else "LOST")
            # coast output uses the stable Kalman (constant-velocity) centre; curve-ahead is used
            # only for the short association gating, so a long lost stretch doesn't fly off.
            self._coast_pt = None
            # motion-constrained rigid-contour correlation follower: search a TIGHT window around
            # the (curve-ahead) predicted position.  Because the target outline is RIGID and
            # translates+rotates, this follows the faint target frame-to-frame even when YOLO
            # misses it, and won't jump to the static deforming decoys.
            # correlation follower is a FALLBACK only: the detector (YOLO) is PRIMARY and its
            # target box follows the target (verified by the user).  Use correlation to re-acquire
            # ONLY when the detector has missed (seed coasting), so it never steals the position
            # the detector already locked correctly.
            if tr.missed > 0 and self.use_template and self.template is not None:
                px, py = self._seed_pred(tr)
                ba, sc = self._track_by_correlation(bgr, px, py)
                if ba is not None and sc >= self.match_thr:
                    tr.kf.update(ba[0], ba[1])
                    tr.missed = 0
                    self.state = "TRACK"
                    self._coast_pt = None
                    # learn / update the constant rotation (angle + angular velocity)
                    ang = ba[2]
                    if self.tgt_angle is None:
                        self.tgt_angle = ang; self.tgt_angvel = 0.0
                    else:
                        d = ang - self.tgt_angle
                        while d > 180: d -= 360
                        while d < -180: d += 360
                        self.tgt_angvel = 0.7 * self.tgt_angvel + 0.3 * d
                        self.tgt_angle = ang
            # re-acquire via the countdown-learned TRANSPARENT (hollow) outline template:
            # when detection is missing (transparent / occluded), template-match inside the
            # prediction gate; a high score re-locks the target so we bridge the gap.
            if tr.missed > 0 and self.use_template and self.template is not None:
                grey = _highpass(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
                qx, qy = self._coast_pt or tr.center
                ba, sc = self._match_at(grey, qx, qy, tr.last_box[0], tr.last_box[1])
                if ba is not None and sc >= self.match_thr:
                    tr.kf.update(ba[0], ba[1])
                    tr.missed = 0
                    self.state = "TRACK"
                    self._coast_pt = None
            if tr.missed > self.max_lost + 10:
                # re-arm: try to re-acquire seed from a fresh white centre figure
                self.seed_id = None
                self._seed_pts = []
                self.target = None
                self.state = "SEARCH"
            return

        # No seed yet: fall back to pure motion (original TargetTracker behaviour).
        confirmed = [t for t in self.tracks.values() if t.hits >= self.confirm]
        if not confirmed:
            self.target = None
            self.state = "SEARCH"
            return
        movers = [t for t in confirmed if not self._on_rigid(t.center)]
        if movers:
            movers.sort(key=lambda t: t.disp, reverse=True)
            best = movers[0]
            if best.disp >= self.min_target_disp:
                self.target = best
                best.is_target = True
                self.state = "TRACK" if best.missed == 0 else "PREDICT"
                return
        best = max(confirmed, key=lambda t: t.disp)
        self.target = best if best.disp >= self.min_target_disp else None
        self.state = "TRACK" if (self.target and self.target.missed == 0) else "PREDICT"
