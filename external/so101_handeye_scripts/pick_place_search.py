#!/usr/bin/env python
"""
Fully automatic pick & place: the arm LOOKS AROUND by itself until it has located both the
red cube and the blue tray, locks their positions, then plans and executes exactly like
pick_place.py (same perception, hand-eye, IK, one-moving-jaw grasp, stop / hold / resume
behaviour). No leader arm needed.

Search, fast version
  0. View library + scan plan: cached on disk (view_cache/). Rebuilt only when the hand-eye,
     intrinsics, table height, joint offsets or URDF change.
  1. FAST SWEEP: one continuous motion through the scan views at --search-speed, never
     stopping. A camera thread detects on every frame it can, using the joint angles measured
     at that moment, and records rough sightings. The sweep ends EARLY as soon as both
     objects have been seen cleanly at least once.
  2. GO TO THE VIEW: move once to the library view that frames both objects (centred, with
     margin), wait until the arm is actually still, and lock there (12 frames averaged).
     If an object was only ever seen clipped, it is re-centred on first.
  3. SEPARATE VIEWS (default on): if no single view can frame both, each object is locked
     from its own view straight away. Positions are in the robot base frame, so they combine;
     there is no limit on how far apart the cube and tray are. Each object must still be
     inside the scanned / reachable region (about 13-33 cm from the base, +-70 deg).
     --no-separate-views restores the old behaviour (keep scanning, then fail).
  4. Fallback: if the sweep ends without both, the stop-and-go scan runs (rarely needed).
  Every phase is timed in the progress window and logs/run_*.log.

Stop any time: any key in the camera or progress window, Enter in the terminal, or Ctrl+C.
The arm holds where it is; then h = return to rest, x = exit still holding.

Example:
  python pick_place_search.py --camera /dev/video4 --port /dev/ttyACM0 --id so101_follower_vasco \\
      --table-z-mm <measured> --cube-size-mm 25 --tray-top-mm 16 \\
      --gripper-open <open> --gripper-closed <closed> --open-gap-mm <gap>
  --dry-run: search + plan only.  --teach: (re)teach colors first.  --confirm-plan: wait for
  Enter before executing.  --search-speed: sweep speed (deg/s).  --no-sweep: old stop-and-go.
  --no-separate-views: require one frame that contains both objects.
"""
import hashlib
import threading
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2 as cv
import numpy as np

import pick_place as PP
from so101_kinematics import ARM_JOINTS, DEFAULT_URDF, JOINT_OFFSETS_DEG

IMG_W, IMG_H = 640, 480
SEARCH_WIN = "pick & place: search"
LIB_SAMPLES = 40000
CAM_H = (0.15, 0.40)            # camera height above table (m)
MIN_LOOK_DOWN = 0.5             # optical axis z component <= -this (30 deg below horizontal)
TCP_CLEAR = 0.08                # TCP at least this far above the table in search views (m)
PATH_CLEAR = 0.06               # ...and along every path between views
JOINT_MARGIN_DEG = 6.0
SCAN_R = (0.13, 0.33)           # table region to cover (radius from base, m)
SCAN_AZ_DEG = 70.0              # +- azimuth
VIEW_MARGIN_PX = 30
MAX_LOCK_TRIES = 4
FRAME_MARGINS_PX = (45, 25, 12)  # framing margins tried in order (relaxed if no view fits)
FLUSH_FRAMES = 6                # frames thrown away after a move (camera buffers frames taken while moving)
LOCK_SPREAD_MM = {"cube": 4.0, "plate": 8.0}   # max jitter when locking one object (tray is a big target)


# ============================================================ geometry helpers
def joint_limits_lerobot():
    """URDF joint limits converted to LeRobot degrees (lerobot = urdf + offset)."""
    root = ET.parse(DEFAULT_URDF).getroot()
    lim = {}
    for j in root.findall("joint"):
        if j.get("name") in ARM_JOINTS and j.find("limit") is not None:
            l = j.find("limit")
            lim[j.get("name")] = (np.degrees(float(l.get("lower"))), np.degrees(float(l.get("upper"))))
    lo = np.array([lim[n][0] for n in ARM_JOINTS]) + JOINT_OFFSETS_DEG + JOINT_MARGIN_DEG
    hi = np.array([lim[n][1] for n in ARM_JOINTS]) + JOINT_OFFSETS_DEG - JOINT_MARGIN_DEG
    return lo, hi


CACHE_DIR = Path("view_cache")
CACHE_VERSION = 2


def cache_key(X, K, D, table_z):
    """Everything the library and scan plan depend on. Change any of it -> rebuild."""
    h = hashlib.sha1()
    for arr in (X, K, D, JOINT_OFFSETS_DEG):
        h.update(np.ascontiguousarray(np.asarray(arr, np.float64)).tobytes())
    h.update(Path(DEFAULT_URDF).read_bytes())
    h.update(repr((CACHE_VERSION, round(float(table_z), 5), LIB_SAMPLES, CAM_H, MIN_LOOK_DOWN, TCP_CLEAR,
                   SCAN_R, SCAN_AZ_DEG, VIEW_MARGIN_PX, JOINT_MARGIN_DEG)).encode())
    return h.hexdigest()[:16]


class ViewLibrary:
    @classmethod
    def load_or_build(cls, kin0, X, K, D, table_z, max_views=10):
        """Library + scan-plan view set, from view_cache/ when nothing changed."""
        key = cache_key(X, K, D, table_z)
        f = CACHE_DIR / f"lib_{key}_{max_views}.npz"
        if f.is_file():
            d = np.load(f)
            lib = cls.__new__(cls)
            lib.kin0, lib.X, lib.K, lib.D, lib.table_z = kin0, X, K, D, table_z
            lib.q, lib.cam, lib.hit = d["q"], d["cam"], d["hit"]
            lib.lo, lib.hi = d["lo"], d["hi"]
            lib.scan_set, lib.scan_cover = list(d["scan_set"]), float(d["scan_cover"])
            print(f"View library: {len(lib.q)} views + scan plan loaded from cache ({f})")
            return lib
        lib = cls(kin0, X, K, D, table_z)
        lib.scan_set, lib.scan_cover = lib._cover_set(max_views)
        CACHE_DIR.mkdir(exist_ok=True)
        np.savez(f, q=lib.q, cam=lib.cam, hit=lib.hit, lo=lib.lo, hi=lib.hi,
                 scan_set=np.array(lib.scan_set), scan_cover=lib.scan_cover)
        print(f"View library cached to {f} (next run loads it instantly)")
        return lib

    def __init__(self, kin0, X, K, D, table_z, rng=None):
        self.kin0, self.X, self.K, self.D, self.table_z = kin0, X, K, D, table_z
        rng = rng or np.random.default_rng(0)
        lo, hi = joint_limits_lerobot()
        # keep wrist roll moderate so the image isn't upside down and paths stay calm
        lo[4], hi[4] = max(lo[4], JOINT_OFFSETS_DEG[4] - 60), min(hi[4], JOINT_OFFSETS_DEG[4] + 60)
        self.lo, self.hi = lo, hi
        qs, cams, hits = [], [], []

        def consider(q):
            T = kin0.fk(q)
            C = T @ X
            h = C[2, 3] - table_z
            d = C[:3, 2]
            if not (CAM_H[0] <= h <= CAM_H[1]) or d[2] > -MIN_LOOK_DOWN:
                return False
            if T[2, 3] - table_z < TCP_CLEAR or not 0.06 <= np.linalg.norm(T[:2, 3]) <= 0.36:
                return False
            s = (table_z - C[2, 3]) / d[2]
            hit = C[:3, 3] + s * d
            if not 0.08 <= np.linalg.norm(hit[:2]) <= 0.42:
                return False
            qs.append(q); cams.append(C); hits.append(hit[:2])
            return True

        n = 0
        for q in rng.uniform(lo, hi, size=(LIB_SAMPLES, 5)):
            consider(q); n += 1
        # grow the library around what was found, biased toward HIGHER views (wider footprint)
        base_q = np.array(qs)
        heights = np.array([c[2, 3] for c in cams])
        seeds = base_q[np.argsort(heights)[::-1][:max(20, len(base_q) // 3)]]
        for _ in range(3):
            new = np.clip(seeds[rng.integers(len(seeds), size=LIB_SAMPLES // 4)] +
                          rng.normal(0, 8.0, size=(LIB_SAMPLES // 4, 5)), lo, hi)
            for q in new:
                consider(q); n += 1
            heights = np.array([c[2, 3] for c in cams])
            seeds = np.array(qs)[np.argsort(heights)[::-1][:max(20, len(qs) // 3)]]
        self.q, self.cam, self.hit = np.array(qs), np.array(cams), np.array(hits)
        h = self.cam[:, 2, 3] - table_z
        print(f"View library: {len(self.q)} usable camera views from {n} sampled poses "
              f"(camera height {h.min()*100:.0f}-{h.max()*100:.0f} cm)")
        if len(self.q) < 50:
            raise RuntimeError("Too few usable views; check --table-z-mm and the hand-eye file")

    def project(self, i, pts_base):
        """Pixel coords of base-frame points in library view i (None for points behind camera)."""
        Tcb = np.linalg.inv(self.cam[i])
        P = (Tcb[:3, :3] @ np.asarray(pts_base, float).T).T + Tcb[:3, 3]
        if np.any(P[:, 2] <= 0.02):
            return None
        uv, _ = cv.projectPoints(P, np.zeros(3), np.zeros(3), self.K, self.D)
        return uv.reshape(-1, 2)

    def sees_all(self, pts_base, margin=VIEW_MARGIN_PX):
        uv, front = self.project_all(np.asarray(pts_base, float))
        return (front & (uv[..., 0] >= margin) & (uv[..., 0] <= IMG_W - margin) &
                (uv[..., 1] >= margin) & (uv[..., 1] <= IMG_H - margin))

    def _cover_set(self, max_views):
        """Greedy set cover: fewest views that together see the reachable table region."""
        rs = np.arange(SCAN_R[0], SCAN_R[1] + 1e-9, 0.02)
        azs = np.radians(np.arange(-SCAN_AZ_DEG, SCAN_AZ_DEG + 1e-9, 7.0))
        grid = np.array([[r * np.cos(a), r * np.sin(a), self.table_z + 0.01] for r in rs for a in azs])
        cover = self.sees_all(grid)                              # (n_views, n_grid)
        covered = np.zeros(len(grid), bool)
        chosen = []
        while len(chosen) < max_views and covered.mean() < 0.97:
            gain = (cover & ~covered).sum(1)
            gain[chosen] = -1
            best = int(np.argmax(gain))
            if gain[best] <= 0:
                break
            chosen.append(best)
            covered |= cover[best]
        return chosen, float(covered.mean())

    def scan_plan(self, max_views=10, q_start=None):
        """The cached cover set, ordered by pan (sweep direction chosen from the start pose)."""
        if not hasattr(self, "scan_set"):
            self.scan_set, self.scan_cover = self._cover_set(max_views)
        chosen = self.scan_set
        pan = self.q[chosen, 0]
        order = [int(i) for i in np.array(chosen)[np.argsort(pan)]]
        if q_start is not None and abs(self.q[order[-1], 0] - q_start[0]) < abs(self.q[order[0], 0] - q_start[0]):
            order = order[::-1]
        print(f"Scan plan: {len(order)} views covering {self.scan_cover*100:.0f}% of the table region "
              f"(r {SCAN_R[0]*100:.0f}-{SCAN_R[1]*100:.0f} cm, +-{SCAN_AZ_DEG:.0f} deg)")
        return order

    def project_all(self, pts_base):
        """Project points into EVERY library view at once (OpenCV 5-coefficient model).
        Returns uv (n_views, n_pts, 2) and a mask of points in front of the camera."""
        R = self.cam[:, :3, :3]                                 # cam -> base
        t = self.cam[:, :3, 3]
        P = np.einsum("vji,vpj->vpi", R, pts_base[None, :, :] - t[:, None, :])   # base -> cam
        front = P[..., 2] > 0.02
        z = np.where(front, P[..., 2], 1.0)
        x, y = P[..., 0] / z, P[..., 1] / z
        k1, k2, p1, p2, k3 = (list(np.ravel(self.D)) + [0] * 5)[:5]
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        u = self.K[0, 0] * xd + self.K[0, 2]
        v = self.K[1, 1] * yd + self.K[1, 2]
        # strong barrel distortion folds far-off-axis points back into the image: reject them
        front &= r2 < 1.2
        return np.stack([u, v], -1), front

    def best_view_for(self, objects, q_now, exclude=(), margin=45):
        """Library view that frames every object (centre + rim points) with margin,
        preferring centred framing and little joint motion."""
        pts = []
        for o in objects:
            c, r = o["center"], o["radius"]
            pts.append(c)
            for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                pts.append(c + [r * np.cos(ang), r * np.sin(ang), 0])
        pts = np.array(pts)
        uv, front = self.project_all(pts)
        inside = (front & (uv[..., 0] >= margin) & (uv[..., 0] <= IMG_W - margin) &
                  (uv[..., 1] >= margin) & (uv[..., 1] <= IMG_H - margin)).all(1)
        for i in exclude:
            inside[i] = False
        if not inside.any():
            return None
        centre_off = np.linalg.norm(uv.mean(1) - [IMG_W / 2, IMG_H / 2], axis=1)
        cost = np.max(np.abs(self.q - q_now), axis=1) / 30.0 + centre_off / 80.0
        cost[~inside] = np.inf
        return int(np.argmin(cost))

    def best_view_relaxed(self, objects, q_now, exclude=()):
        """best_view_for with the margin relaxed step by step (45 -> 25 -> 12 px)."""
        for margin in FRAME_MARGINS_PX:
            i = self.best_view_for(objects, q_now, exclude, margin=margin)
            if i is not None:
                return i
        return None


# ============================================================ search
def safe_path(kin0, table_z, q_from6, q_to6, lib):
    """Joint path from q_from to q_to that keeps the TCP above the table; inserts a raised
    via-pose (the library's highest view, at the from/to pan) if the direct path dips."""
    def ok(qa, qb):
        za, zb = kin0.fk(qa[:5])[2, 3], kin0.fk(qb[:5])[2, 3]
        floor = min(table_z + PATH_CLEAR, za, zb) - 0.005
        return all(kin0.fk(qa[:5] + (qb[:5] - qa[:5]) * t)[2, 3] >= floor for t in np.linspace(0, 1, 15))
    if ok(q_from6, q_to6):
        return [q_to6]
    hi_i = int(np.argmax([kin0.fk(q)[2, 3] for q in lib.q[:2000]]))
    via = lib.q[hi_i].copy()
    v1 = np.r_[np.r_[q_from6[0], via[1:]], q_from6[5]]
    v2 = np.r_[np.r_[q_to6[0], via[1:]], q_to6[5]]
    path = [v1, v2, q_to6]
    prev = q_from6
    for p in path:
        if not ok(prev, p):
            raise RuntimeError("no safe joint path between views (would dip toward the table)")
        prev = p
    return path


def in_workspace(c):
    """Ignore look-alike colours far outside the arm's reach (e.g. red things across the room)."""
    return 0.08 <= np.linalg.norm(c[:2]) <= SCAN_R[1] + 0.07


def rough(perc, det_result, T_base_cam, name):
    """Rough base-frame centre + radius of a detected (possibly clipped) region."""
    contour = det_result[name].get("contour")
    if contour is None:
        return None
    P = perc.rays_to_plane(contour.reshape(-1, 2), T_base_cam, perc.h[name])
    pts = P[~np.isnan(P).any(1)]
    if len(pts) < 3:
        return None
    centre = pts.mean(0)
    if not in_workspace(centre):
        return None
    radius = np.max(np.linalg.norm(pts[:, :2] - centre[:2], axis=1))
    return {"center": centre, "radius": radius * 1.1 + 0.005,
            "clean": det_result[name]["status"] == "OK", "time": time.time()}


class SweepWatcher(threading.Thread):
    """Camera thread for the fast sweep: grabs frames as fast as the camera delivers, detects,
    and records sightings using the joint angles the main loop measured at that moment
    (it never touches the serial bus itself)."""

    def __init__(self, cap, perc, kin0, arm):
        super().__init__(daemon=True)
        self.cap, self.perc, self.kin0, self.arm = cap, perc, kin0, arm
        self.known, self.lock = {}, threading.Lock()
        self.running, self.frames, self.view = True, 0, None
        self.t_first = {}

    def run(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok or self.arm.last_meas is None:
                continue
            q = self.arm.last_meas.copy()
            T_bc = self.kin0.fk(q[:5]) @ self.perc.X
            if T_bc[2, 2] > -0.5 * MIN_LOOK_DOWN:    # camera not looking down at the table (e.g. the
                continue                              # start pose): rays graze the plane, positions are junk
            res = self.perc.detect(frame, q[:5])
            with self.lock:
                for n in ("cube", "plate"):
                    r = rough(self.perc, res, T_bc, n)
                    if r is not None and (n not in self.known or r["clean"] or not self.known[n]["clean"]):
                        self.known[n] = r
                        self.t_first.setdefault(n, time.time())
                self.frames += 1
                self.view = PP.draw(frame, res, "fast sweep", False)

    def both(self):
        """Stop the sweep once BOTH objects have been seen cleanly (not clipped) at least once."""
        with self.lock:
            return all(n in self.known and self.known[n]["clean"] for n in ("cube", "plate"))


def search_observe_factory(lib, args):
    def search_observe(ctx):
        a, arm, cap, perc, stop, kin0, ui = ctx.a, ctx.arm, ctx.cap, ctx.perc, ctx.stop, ctx.kin0, ctx.ui

        def fail(msg):
            ctx.fail_reason = msg
            return None

        def seen_txt():
            return (f"cube {'seen' if 'cube' in known else '?'}, tray {'seen' if 'plate' in known else '?'}")
        grip = arm.q6()[5]
        known = {}                                   # name -> rough sighting
        tried_targeted = set()
        lock_tries = 0

        def go(i, label):
            t0 = time.time()
            q_to = np.r_[lib.q[i], grip]
            path = safe_path(kin0, perc.table_z, arm.q6(), q_to, lib)
            ctx.moved()
            arm.move(path, a.search_speed, stop, settle_s=0.0,
                     on_progress=lambda f: ui.step(f"moving to {label}", f))
            t_move = time.time() - t0
            t_settle = arm.wait_still(stop)           # stop as soon as the arm is really still
            for _ in range(FLUSH_FRAMES):             # flush frames captured while still moving
                show(PP.read_frame(cap), None, label)
            ui.note(f"{label}: move {t_move:.1f} s, settle {t_settle:.2f} s")

        def show(frame, res, label):
            view = frame if res is None else PP.draw(frame, res, label, True)
            if res is None:
                view = frame.copy()
                cv.putText(view, label, (10, IMG_H - 14), cv.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv.LINE_AA)
            cv.putText(view, "cube: " + ("seen" if "cube" in known else "?") + "   tray: " +
                       ("seen" if "plate" in known else "?"), (10, 94), cv.FONT_HERSHEY_SIMPLEX, 0.55,
                       (0, 230, 230), 2, cv.LINE_AA)
            cv.imshow(SEARCH_WIN, view)

        def look(label):
            """Detect at the current pose for a few frames; update `known`; True if both clean."""
            both = 0
            for _ in range(5):
                if both >= 2:                         # both cleanly seen twice: good enough
                    break
                frame = PP.read_frame(cap)
                q = arm.q6()
                res = perc.detect(frame, q[:5])
                T_bc = kin0.fk(q[:5]) @ perc.X
                for n in ("cube", "plate"):
                    r = rough(perc, res, T_bc, n)
                    if r is not None and (n not in known or r["clean"] or not known[n]["clean"]):
                        known[n] = r
                both += res["cube"]["base"] is not None and res["plate"]["base"] is not None
                show(frame, res, label)
                if stop.requested():
                    arm.hold()
                    raise PP.Stopped(stop.reason, 0)
            return both >= 2

        def try_lock(label):
            nonlocal lock_tries
            lock_tries += 1
            ui.update("Find objects", f"both in view at {label}: averaging {PP.DETECT_FRAMES} frames")
            locked, msg = PP.lock_targets(ctx, lambda: None)
            ui.note(f"lock at {label}: {msg}")
            return locked

        def lock_one(name):
            """Average DETECT_FRAMES detections of one object. Returns (object or None, reason)."""
            pts, yaws, statuses = [], [], {}
            for _ in range(PP.DETECT_FRAMES):
                frame = PP.read_frame(cap)
                q = arm.q6()
                r = perc.detect(frame, q[:5])
                st = "OK" if r[name]["base"] is not None else str(r[name]["status"])
                statuses[st] = statuses.get(st, 0) + 1
                if r[name]["base"] is not None:
                    pts.append(r[name]["base"])
                    if name == "cube" and r["cube"].get("yaw") is not None:
                        yaws.append(r["cube"]["yaw"])
                show(frame, r, f"locking {'cube' if name == 'cube' else 'tray'}")
                cv.waitKey(1)
            if len(pts) < PP.DETECT_FRAMES * 0.7:
                return None, f"detected in only {len(pts)}/{PP.DETECT_FRAMES} frames {statuses}"
            spread = np.max(np.linalg.norm(np.array(pts) - np.median(pts, 0), axis=1)) * 1000
            if spread > LOCK_SPREAD_MM[name]:
                return None, f"position jitter {spread:.1f} mm > {LOCK_SPREAD_MM[name]:.0f} mm"
            o = {"base": np.median(pts, 0)}
            if yaws:
                o["yaw"] = float(np.angle(np.mean(np.exp(4j * np.array(yaws)))) / 4) % (np.pi / 2)
            return o, f"locked (jitter {spread:.1f} mm)"

        def separate_views():
            """Lock each object from its own best view. Positions are in the base frame, so
            they combine no matter how far apart the objects are. Order: whichever object is
            closer to the current pose first, so the arm makes one short move and one long one."""
            out = {}
            order = sorted(("cube", "plate"),
                           key=lambda n: np.inf if lib.best_view_relaxed([known[n]], arm.q6()[:5]) is None
                           else np.max(np.abs(lib.q[lib.best_view_relaxed([known[n]], arm.q6()[:5])] -
                                              arm.q6()[:5])))
            for n in order:
                name = "cube" if n == "cube" else "tray"
                tried = set()
                o = None
                for attempt in range(2):                 # second try from a different view
                    i = lib.best_view_relaxed([known[n]], arm.q6()[:5], exclude=tried)
                    if i is None:
                        break
                    tried.add(i)
                    go(i, f"locking {name} alone" + (" (2nd view)" if attempt else ""))
                    o, why = lock_one(n)
                    if o is not None:
                        break
                    ui.note(f"{name}: lock failed at this view ({why})")
                if o is None:
                    return fail(f"could not lock the {name} reliably from its own view")
                print(f"  locked {name} at {np.round(o['base'] * 1000, 1)} mm")
                ui.note(f"{name} locked from its own view at "
                        f"({o['base'][0] * 1000:.0f}, {o['base'][1] * 1000:.0f}) mm")
                out[n] = o
            return out["cube"], out["plate"], arm.q6()

        # ---- optional color teaching at the first view
        scan = lib.scan_plan(args.scan_views, arm.q6())
        missing = [n for n in ("cube", "plate") if perc.profiles[n]["lab"] is None]
        if args.teach or missing:
            if missing:
                print(f"No color taught yet for: {', '.join('cube' if m == 'cube' else 'tray' for m in missing)}.")
            if stop.prompt("Enter = move to the first view to teach colors, q = quit: ", ["", "q"]) != "":
                return fail("quit before teaching colors")
            go(scan[0], "teach")
            print("TEACH: c = cube color, p = tray color (drag over the TOP face), SPACE = start search")
            while True:
                frame = PP.read_frame(cap)
                q = arm.q6()
                res = perc.detect(frame, q[:5])
                cv.imshow(SEARCH_WIN, PP.draw(frame, res, "c cube | p tray | SPACE start search", True))
                k = cv.waitKey(30) & 0xFF
                if k in (ord("c"), ord("p")):
                    perc.teach(frame, "cube" if k == ord("c") else "plate")
                elif k == ord(" "):
                    break
                elif k in (ord("q"), 27):
                    return fail("quit during color teaching")
        elif not args.yes:
            if stop.prompt("\nThe arm will now move ON ITS OWN to look for the cube and tray.\n"
                           "Enter = start search, q = quit: ", ["", "q"]) != "":
                return fail("search not started")
        stop.clear()

        # ---- FAST SWEEP: one continuous move through all scan views, camera thread watching
        queue_ = list(scan)
        if not args.no_sweep:
            t0 = time.time()
            path, prev = [], arm.q6()
            for i in scan:
                seg = safe_path(kin0, perc.table_z, prev, np.r_[lib.q[i], grip], lib)
                path += seg
                prev = seg[-1]
            watcher = SweepWatcher(cap, perc, kin0, arm)
            watcher.start()
            ui.update("Find objects", f"fast sweep through {len(scan)} views at {a.search_speed:.0f} deg/s")
            ctx.moved()

            def sweep_progress(f):
                ui.step(f"fast sweep  |  cube {'seen' if 'cube' in watcher.known else '?'}, "
                        f"tray {'seen' if 'plate' in watcher.known else '?'}", f)
                if watcher.view is not None:
                    cv.imshow(SEARCH_WIN, watcher.view)
            try:
                finished = arm.move(path, a.search_speed, stop, on_progress=sweep_progress,
                                    until=watcher.both, settle_s=0.0)
            finally:
                watcher.running = False
                watcher.join(timeout=1.0)
            known.update(watcher.known)
            ui.note(f"fast sweep: {time.time() - t0:.1f} s, {watcher.frames} frames, {seen_txt()}"
                    + ("" if finished else " -> stopped early"))
            arm.wait_still(stop)
            if not watcher.both():
                ui.note("sweep did not see both: falling back to stop-and-go views")
            # queue_ stays as the stop-and-go fallback; targeted views are tried first

        # ---- search loop (targeted views; stop-and-go scan only as a fallback)
        # Rules, checked before every move:
        #  1. an object only seen CLIPPED at the image edge -> go to a view centred on it,
        #     so its position/size estimate is reliable before deciding anything
        #  2. both seen cleanly -> view that frames both (margin relaxed 45 -> 25 -> 12 px)
        #  3. no such view -> with separate views (default): lock each from its own view NOW.
        #     Without: remember "too far apart" and keep scanning; fail after the whole scan.
        step = 0
        too_far = None
        refined = set()                                  # objects we already re-centred on
        while True:
            target, label = None, None
            if "cube" in known and "plate" in known and lock_tries < MAX_LOCK_TRIES:
                unclear = [n for n in ("cube", "plate") if not known[n]["clean"] and n not in refined]
                if unclear:
                    n = unclear[0]
                    refined.add(n)
                    target = lib.best_view_for([known[n]], arm.q6()[:5], tried_targeted, margin=25)
                    label = f"centring on the {'cube' if n == 'cube' else 'tray'}"
                    if target is not None:
                        ui.note(f"{'cube' if n == 'cube' else 'tray'} only seen at the image edge: {label}")
                elif too_far is None:
                    target = lib.best_view_relaxed([known["cube"], known["plate"]], arm.q6()[:5],
                                                   tried_targeted)
                    label = "framing both"
                    if target is None:
                        too_far = np.linalg.norm(known["cube"]["center"][:2] - known["plate"]["center"][:2]) * 100
                        if args.allow_separate_views:
                            ui.note(f"no single view frames both ({too_far:.0f} cm apart): "
                                    "locking each from its own view")
                            return separate_views()
                        ui.note(f"no single view frames both yet ({too_far:.0f} cm apart): continuing the scan")
                    else:
                        ui.note("both objects located: moving to a view that frames both")
            if target is not None:
                tried_targeted.add(target)
                ui.update("Find objects", f"{label}  |  {seen_txt()}")
                go(target, label)
                if look(label):
                    locked = try_lock(label)
                    if locked is not None:
                        return locked
                if label == "framing both":
                    too_far = None                       # positions refined: allow another framing try
                continue
            if not queue_:
                if "cube" in known and "plate" in known:
                    d = np.linalg.norm(known["cube"]["center"][:2] - known["plate"]["center"][:2]) * 100
                    if args.allow_separate_views:
                        ui.note(f"no single view framed both ({d:.0f} cm apart): locking from separate views")
                        return separate_views()
                    return fail(f"both found but never in one frame ({d:.0f} cm apart); move them closer "
                                "or drop --no-separate-views")
                return fail(f"scan finished without finding both ({seen_txt()}); "
                            "check colors (--teach), lighting, reach")
            i = queue_.pop(0)
            step += 1
            label = f"scan view {step}/{len(scan)}"
            ui.update("Find objects", f"{label}  |  {seen_txt()}")
            go(i, label)
            ui.step(f"looking at {label}", step / len(scan))
            if look(label):
                locked = try_lock(label)
                if locked is not None:
                    return locked
            too_far = None                               # new sightings: re-evaluate framing

    return search_observe


def main():
    p = PP.build_parser(leader_required=False, description=__doc__)
    p.add_argument("--scan-views", type=int, default=10, help="max views in the coverage scan")
    p.add_argument("--teach", action="store_true", help="teach cube/tray colors at the first view")
    p.add_argument("--confirm-plan", action="store_true", help="wait for Enter before executing the plan")
    p.add_argument("--yes", action="store_true", help="don't ask before the search starts moving the arm")
    p.add_argument("--allow-separate-views", dest="allow_separate_views", action="store_true", default=True,
                   help="(default) if no single view frames both, lock cube and tray from different views")
    p.add_argument("--no-separate-views", dest="allow_separate_views", action="store_false",
                   help="require one camera frame that contains both objects")
    p.add_argument("--search-speed", type=float, default=60.0,
                   help="joint speed (deg/s) for the sweep and view-to-view moves (high above the table)")
    p.add_argument("--no-sweep", action="store_true", help="old stop-and-go scan instead of the fast sweep")
    p.add_argument("--rebuild-cache", action="store_true", help="ignore view_cache/ and rebuild the library")
    a = PP.finish_args(p.parse_args())
    a.go = not a.confirm_plan

    # build the view library before touching the robot
    K, D = np.load(PP.config.CAMERA_MATRIX_PATH), np.load(PP.config.DIST_COEFFS_PATH)
    X = np.load(a.hand_eye)
    kin0 = PP.SO101Kinematics(tip_offset_m=0.0)
    t0 = time.time()
    if a.rebuild_cache:
        for f in CACHE_DIR.glob("lib_*.npz"):
            f.unlink()
    lib = ViewLibrary.load_or_build(kin0, X, K, D, a.table_z_mm / 1000.0, a.scan_views)
    print(f"  (ready in {time.time() - t0:.1f} s)")
    PP.run(a, search_observe_factory(lib, a))


if __name__ == "__main__":
    main()


# #!/usr/bin/env python
# """
# Fully automatic pick & place: the arm LOOKS AROUND by itself until it has located both the
# red cube and the blue tray, frames them together, locks their positions, then plans and
# executes exactly like pick_place.py (same perception, hand-eye, IK, one-moving-jaw grasp,
# stop / hold / resume behaviour). No leader arm needed.

# Search, fast version
#   0. View library + scan plan: cached on disk (view_cache/). Rebuilt only when the hand-eye,
#      intrinsics, table height, joint offsets or URDF change.
#   1. FAST SWEEP: one continuous motion through the scan views at --search-speed, never
#      stopping. A camera thread detects on every frame it can, using the joint angles measured
#      at that moment, and records rough sightings. The sweep ends EARLY as soon as both
#      objects have been seen (at least once each, cleanly or at the image edge).
#   2. GO TO THE VIEW: move once to the library view that frames both objects (centred, with
#      margin), wait until the arm is actually still, and lock there (12 frames averaged).
#      If an object was only ever seen clipped, it is re-centred on first.
#   3. Fallback: if the sweep ends without both, the old stop-and-go scan runs on the views
#      not yet covered (rarely needed). Objects too far apart for one frame:
#      --allow-separate-views locks each from its own view.
#   Every phase is timed in the progress window and logs/run_*.log.

# Stop any time: any key in the camera or progress window, Enter in the terminal, or Ctrl+C.
# The arm holds where it is; then h = return to rest, x = exit still holding.

# Example:
#   python pick_place_search.py --camera /dev/video4 --port /dev/ttyACM0 --id so101_follower_vasco \\
#       --table-z-mm <measured> --cube-size-mm 25 --tray-top-mm 16 \\
#       --gripper-open <open> --gripper-closed <closed> --open-gap-mm <gap>
#   --dry-run: search + plan only.  --teach: (re)teach colors first.  --confirm-plan: wait for
#   Enter before executing.  --search-speed: sweep speed (deg/s).  --no-sweep: old stop-and-go.
# """
# import hashlib
# import threading
# import time
# import xml.etree.ElementTree as ET
# from pathlib import Path

# import cv2 as cv
# import numpy as np

# import pick_place as PP
# from so101_kinematics import ARM_JOINTS, DEFAULT_URDF, JOINT_OFFSETS_DEG

# IMG_W, IMG_H = 640, 480
# SEARCH_WIN = "pick & place: search"
# LIB_SAMPLES = 40000
# CAM_H = (0.15, 0.40)            # camera height above table (m)
# MIN_LOOK_DOWN = 0.5             # optical axis z component <= -this (30 deg below horizontal)
# TCP_CLEAR = 0.08                # TCP at least this far above the table in search views (m)
# PATH_CLEAR = 0.06               # ...and along every path between views
# JOINT_MARGIN_DEG = 6.0
# SCAN_R = (0.13, 0.33)           # table region to cover (radius from base, m)
# SCAN_AZ_DEG = 70.0              # +- azimuth
# VIEW_MARGIN_PX = 30
# MAX_LOCK_TRIES = 4


# # ============================================================ geometry helpers
# def joint_limits_lerobot():
#     """URDF joint limits converted to LeRobot degrees (lerobot = urdf + offset)."""
#     root = ET.parse(DEFAULT_URDF).getroot()
#     lim = {}
#     for j in root.findall("joint"):
#         if j.get("name") in ARM_JOINTS and j.find("limit") is not None:
#             l = j.find("limit")
#             lim[j.get("name")] = (np.degrees(float(l.get("lower"))), np.degrees(float(l.get("upper"))))
#     lo = np.array([lim[n][0] for n in ARM_JOINTS]) + JOINT_OFFSETS_DEG + JOINT_MARGIN_DEG
#     hi = np.array([lim[n][1] for n in ARM_JOINTS]) + JOINT_OFFSETS_DEG - JOINT_MARGIN_DEG
#     return lo, hi


# CACHE_DIR = Path("view_cache")
# CACHE_VERSION = 2


# def cache_key(X, K, D, table_z):
#     """Everything the library and scan plan depend on. Change any of it -> rebuild."""
#     h = hashlib.sha1()
#     for arr in (X, K, D, JOINT_OFFSETS_DEG):
#         h.update(np.ascontiguousarray(np.asarray(arr, np.float64)).tobytes())
#     h.update(Path(DEFAULT_URDF).read_bytes())
#     h.update(repr((CACHE_VERSION, round(float(table_z), 5), LIB_SAMPLES, CAM_H, MIN_LOOK_DOWN, TCP_CLEAR,
#                    SCAN_R, SCAN_AZ_DEG, VIEW_MARGIN_PX, JOINT_MARGIN_DEG)).encode())
#     return h.hexdigest()[:16]


# class ViewLibrary:
#     @classmethod
#     def load_or_build(cls, kin0, X, K, D, table_z, max_views=10):
#         """Library + scan-plan view set, from view_cache/ when nothing changed."""
#         key = cache_key(X, K, D, table_z)
#         f = CACHE_DIR / f"lib_{key}_{max_views}.npz"
#         if f.is_file():
#             d = np.load(f)
#             lib = cls.__new__(cls)
#             lib.kin0, lib.X, lib.K, lib.D, lib.table_z = kin0, X, K, D, table_z
#             lib.q, lib.cam, lib.hit = d["q"], d["cam"], d["hit"]
#             lib.lo, lib.hi = d["lo"], d["hi"]
#             lib.scan_set, lib.scan_cover = list(d["scan_set"]), float(d["scan_cover"])
#             print(f"View library: {len(lib.q)} views + scan plan loaded from cache ({f})")
#             return lib
#         lib = cls(kin0, X, K, D, table_z)
#         lib.scan_set, lib.scan_cover = lib._cover_set(max_views)
#         CACHE_DIR.mkdir(exist_ok=True)
#         np.savez(f, q=lib.q, cam=lib.cam, hit=lib.hit, lo=lib.lo, hi=lib.hi,
#                  scan_set=np.array(lib.scan_set), scan_cover=lib.scan_cover)
#         print(f"View library cached to {f} (next run loads it instantly)")
#         return lib

#     def __init__(self, kin0, X, K, D, table_z, rng=None):
#         self.kin0, self.X, self.K, self.D, self.table_z = kin0, X, K, D, table_z
#         rng = rng or np.random.default_rng(0)
#         lo, hi = joint_limits_lerobot()
#         # keep wrist roll moderate so the image isn't upside down and paths stay calm
#         lo[4], hi[4] = max(lo[4], JOINT_OFFSETS_DEG[4] - 60), min(hi[4], JOINT_OFFSETS_DEG[4] + 60)
#         self.lo, self.hi = lo, hi
#         qs, cams, hits = [], [], []

#         def consider(q):
#             T = kin0.fk(q)
#             C = T @ X
#             h = C[2, 3] - table_z
#             d = C[:3, 2]
#             if not (CAM_H[0] <= h <= CAM_H[1]) or d[2] > -MIN_LOOK_DOWN:
#                 return False
#             if T[2, 3] - table_z < TCP_CLEAR or not 0.06 <= np.linalg.norm(T[:2, 3]) <= 0.36:
#                 return False
#             s = (table_z - C[2, 3]) / d[2]
#             hit = C[:3, 3] + s * d
#             if not 0.08 <= np.linalg.norm(hit[:2]) <= 0.42:
#                 return False
#             qs.append(q); cams.append(C); hits.append(hit[:2])
#             return True

#         n = 0
#         for q in rng.uniform(lo, hi, size=(LIB_SAMPLES, 5)):
#             consider(q); n += 1
#         # grow the library around what was found, biased toward HIGHER views (wider footprint)
#         base_q = np.array(qs)
#         heights = np.array([c[2, 3] for c in cams])
#         seeds = base_q[np.argsort(heights)[::-1][:max(20, len(base_q) // 3)]]
#         for _ in range(3):
#             new = np.clip(seeds[rng.integers(len(seeds), size=LIB_SAMPLES // 4)] +
#                           rng.normal(0, 8.0, size=(LIB_SAMPLES // 4, 5)), lo, hi)
#             for q in new:
#                 consider(q); n += 1
#             heights = np.array([c[2, 3] for c in cams])
#             seeds = np.array(qs)[np.argsort(heights)[::-1][:max(20, len(qs) // 3)]]
#         self.q, self.cam, self.hit = np.array(qs), np.array(cams), np.array(hits)
#         h = self.cam[:, 2, 3] - table_z
#         print(f"View library: {len(self.q)} usable camera views from {n} sampled poses "
#               f"(camera height {h.min()*100:.0f}-{h.max()*100:.0f} cm)")
#         if len(self.q) < 50:
#             raise RuntimeError("Too few usable views; check --table-z-mm and the hand-eye file")

#     def project(self, i, pts_base):
#         """Pixel coords of base-frame points in library view i (None for points behind camera)."""
#         Tcb = np.linalg.inv(self.cam[i])
#         P = (Tcb[:3, :3] @ np.asarray(pts_base, float).T).T + Tcb[:3, 3]
#         if np.any(P[:, 2] <= 0.02):
#             return None
#         uv, _ = cv.projectPoints(P, np.zeros(3), np.zeros(3), self.K, self.D)
#         return uv.reshape(-1, 2)

#     def sees_all(self, pts_base, margin=VIEW_MARGIN_PX):
#         uv, front = self.project_all(np.asarray(pts_base, float))
#         return (front & (uv[..., 0] >= margin) & (uv[..., 0] <= IMG_W - margin) &
#                 (uv[..., 1] >= margin) & (uv[..., 1] <= IMG_H - margin))

#     def _cover_set(self, max_views):
#         """Greedy set cover: fewest views that together see the reachable table region."""
#         rs = np.arange(SCAN_R[0], SCAN_R[1] + 1e-9, 0.02)
#         azs = np.radians(np.arange(-SCAN_AZ_DEG, SCAN_AZ_DEG + 1e-9, 7.0))
#         grid = np.array([[r * np.cos(a), r * np.sin(a), self.table_z + 0.01] for r in rs for a in azs])
#         cover = self.sees_all(grid)                              # (n_views, n_grid)
#         covered = np.zeros(len(grid), bool)
#         chosen = []
#         while len(chosen) < max_views and covered.mean() < 0.97:
#             gain = (cover & ~covered).sum(1)
#             gain[chosen] = -1
#             best = int(np.argmax(gain))
#             if gain[best] <= 0:
#                 break
#             chosen.append(best)
#             covered |= cover[best]
#         return chosen, float(covered.mean())

#     def scan_plan(self, max_views=10, q_start=None):
#         """The cached cover set, ordered by pan (sweep direction chosen from the start pose)."""
#         if not hasattr(self, "scan_set"):
#             self.scan_set, self.scan_cover = self._cover_set(max_views)
#         chosen = self.scan_set
#         pan = self.q[chosen, 0]
#         order = [int(i) for i in np.array(chosen)[np.argsort(pan)]]
#         if q_start is not None and abs(self.q[order[-1], 0] - q_start[0]) < abs(self.q[order[0], 0] - q_start[0]):
#             order = order[::-1]
#         print(f"Scan plan: {len(order)} views covering {self.scan_cover*100:.0f}% of the table region "
#               f"(r {SCAN_R[0]*100:.0f}-{SCAN_R[1]*100:.0f} cm, +-{SCAN_AZ_DEG:.0f} deg)")
#         return order

#     def project_all(self, pts_base):
#         """Project points into EVERY library view at once (OpenCV 5-coefficient model).
#         Returns uv (n_views, n_pts, 2) and a mask of points in front of the camera."""
#         R = self.cam[:, :3, :3]                                 # cam -> base
#         t = self.cam[:, :3, 3]
#         P = np.einsum("vji,vpj->vpi", R, pts_base[None, :, :] - t[:, None, :])   # base -> cam
#         front = P[..., 2] > 0.02
#         z = np.where(front, P[..., 2], 1.0)
#         x, y = P[..., 0] / z, P[..., 1] / z
#         k1, k2, p1, p2, k3 = (list(np.ravel(self.D)) + [0] * 5)[:5]
#         r2 = x * x + y * y
#         rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
#         xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
#         yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
#         u = self.K[0, 0] * xd + self.K[0, 2]
#         v = self.K[1, 1] * yd + self.K[1, 2]
#         # strong barrel distortion folds far-off-axis points back into the image: reject them
#         front &= r2 < 1.2
#         return np.stack([u, v], -1), front

#     def best_view_for(self, objects, q_now, exclude=(), margin=45):
#         """Library view that frames every object (centre + rim points) with margin,
#         preferring centred framing and little joint motion."""
#         pts = []
#         for o in objects:
#             c, r = o["center"], o["radius"]
#             pts.append(c)
#             for ang in np.linspace(0, 2 * np.pi, 8, endpoint=False):
#                 pts.append(c + [r * np.cos(ang), r * np.sin(ang), 0])
#         pts = np.array(pts)
#         uv, front = self.project_all(pts)
#         inside = (front & (uv[..., 0] >= margin) & (uv[..., 0] <= IMG_W - margin) &
#                   (uv[..., 1] >= margin) & (uv[..., 1] <= IMG_H - margin)).all(1)
#         for i in exclude:
#             inside[i] = False
#         if not inside.any():
#             return None
#         centre_off = np.linalg.norm(uv.mean(1) - [IMG_W / 2, IMG_H / 2], axis=1)
#         cost = np.max(np.abs(self.q - q_now), axis=1) / 30.0 + centre_off / 80.0
#         cost[~inside] = np.inf
#         return int(np.argmin(cost))


# # ============================================================ search
# def safe_path(kin0, table_z, q_from6, q_to6, lib):
#     """Joint path from q_from to q_to that keeps the TCP above the table; inserts a raised
#     via-pose (the library's highest view, at the from/to pan) if the direct path dips."""
#     def ok(qa, qb):
#         za, zb = kin0.fk(qa[:5])[2, 3], kin0.fk(qb[:5])[2, 3]
#         floor = min(table_z + PATH_CLEAR, za, zb) - 0.005
#         return all(kin0.fk(qa[:5] + (qb[:5] - qa[:5]) * t)[2, 3] >= floor for t in np.linspace(0, 1, 15))
#     if ok(q_from6, q_to6):
#         return [q_to6]
#     hi_i = int(np.argmax([kin0.fk(q)[2, 3] for q in lib.q[:2000]]))
#     via = lib.q[hi_i].copy()
#     v1 = np.r_[np.r_[q_from6[0], via[1:]], q_from6[5]]
#     v2 = np.r_[np.r_[q_to6[0], via[1:]], q_to6[5]]
#     path = [v1, v2, q_to6]
#     prev = q_from6
#     for p in path:
#         if not ok(prev, p):
#             raise RuntimeError("no safe joint path between views (would dip toward the table)")
#         prev = p
#     return path


# def in_workspace(c):
#     """Ignore look-alike colours far outside the arm's reach (e.g. red things across the room)."""
#     return 0.08 <= np.linalg.norm(c[:2]) <= SCAN_R[1] + 0.07


# def rough(perc, det_result, T_base_cam, name):
#     """Rough base-frame centre + radius of a detected (possibly clipped) region."""
#     contour = det_result[name].get("contour")
#     if contour is None:
#         return None
#     P = perc.rays_to_plane(contour.reshape(-1, 2), T_base_cam, perc.h[name])
#     pts = P[~np.isnan(P).any(1)]
#     if len(pts) < 3:
#         return None
#     centre = pts.mean(0)
#     if not in_workspace(centre):
#         return None
#     radius = np.max(np.linalg.norm(pts[:, :2] - centre[:2], axis=1))
#     return {"center": centre, "radius": radius * 1.1 + 0.005,
#             "clean": det_result[name]["status"] == "OK", "time": time.time()}


# class SweepWatcher(threading.Thread):
#     """Camera thread for the fast sweep: grabs frames as fast as the camera delivers, detects,
#     and records sightings using the joint angles the main loop measured at that moment
#     (it never touches the serial bus itself)."""

#     def __init__(self, cap, perc, kin0, arm):
#         super().__init__(daemon=True)
#         self.cap, self.perc, self.kin0, self.arm = cap, perc, kin0, arm
#         self.known, self.lock = {}, threading.Lock()
#         self.running, self.frames, self.view = True, 0, None
#         self.t_first = {}

#     def run(self):
#         while self.running:
#             ok, frame = self.cap.read()
#             if not ok or self.arm.last_meas is None:
#                 continue
#             q = self.arm.last_meas.copy()
#             T_bc = self.kin0.fk(q[:5]) @ self.perc.X
#             if T_bc[2, 2] > -0.5 * MIN_LOOK_DOWN:    # camera not looking down at the table (e.g. the
#                 continue                              # start pose): rays graze the plane, positions are junk
#             res = self.perc.detect(frame, q[:5])
#             with self.lock:
#                 for n in ("cube", "plate"):
#                     r = rough(self.perc, res, T_bc, n)
#                     if r is not None and (n not in self.known or r["clean"] or not self.known[n]["clean"]):
#                         self.known[n] = r
#                         self.t_first.setdefault(n, time.time())
#                 self.frames += 1
#                 self.view = PP.draw(frame, res, "fast sweep", False)

#     def both(self):
#         """Stop the sweep once BOTH objects have been seen cleanly (not clipped) at least once."""
#         with self.lock:
#             return all(n in self.known and self.known[n]["clean"] for n in ("cube", "plate"))


# def search_observe_factory(lib, args):
#     def search_observe(ctx):
#         a, arm, cap, perc, stop, kin0, ui = ctx.a, ctx.arm, ctx.cap, ctx.perc, ctx.stop, ctx.kin0, ctx.ui

#         def fail(msg):
#             ctx.fail_reason = msg
#             return None

#         def seen_txt():
#             return (f"cube {'seen' if 'cube' in known else '?'}, tray {'seen' if 'plate' in known else '?'}")
#         grip = arm.q6()[5]
#         known = {}                                   # name -> rough sighting
#         tried_targeted = set()
#         lock_tries = 0

#         def go(i, label):
#             t0 = time.time()
#             q_to = np.r_[lib.q[i], grip]
#             path = safe_path(kin0, perc.table_z, arm.q6(), q_to, lib)
#             ctx.moved()
#             arm.move(path, a.search_speed, stop, settle_s=0.0,
#                      on_progress=lambda f: ui.step(f"moving to {label}", f))
#             t_move = time.time() - t0
#             t_settle = arm.wait_still(stop)           # stop as soon as the arm is really still
#             for _ in range(2):                        # flush frames captured while still moving
#                 show(PP.read_frame(cap), None, label)
#             ui.note(f"{label}: move {t_move:.1f} s, settle {t_settle:.2f} s")

#         def show(frame, res, label):
#             view = frame if res is None else PP.draw(frame, res, label, True)
#             if res is None:
#                 view = frame.copy()
#                 cv.putText(view, label, (10, IMG_H - 14), cv.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv.LINE_AA)
#             cv.putText(view, "cube: " + ("seen" if "cube" in known else "?") + "   tray: " +
#                        ("seen" if "plate" in known else "?"), (10, 94), cv.FONT_HERSHEY_SIMPLEX, 0.55,
#                        (0, 230, 230), 2, cv.LINE_AA)
#             cv.imshow(SEARCH_WIN, view)

#         def look(label):
#             """Detect at the current pose for a few frames; update `known`; True if both clean."""
#             both = 0
#             for _ in range(5):
#                 if both >= 2:                         # both cleanly seen twice: good enough
#                     break
#                 frame = PP.read_frame(cap)
#                 q = arm.q6()
#                 res = perc.detect(frame, q[:5])
#                 T_bc = kin0.fk(q[:5]) @ perc.X
#                 for n in ("cube", "plate"):
#                     r = rough(perc, res, T_bc, n)
#                     if r is not None and (n not in known or r["clean"] or not known[n]["clean"]):
#                         known[n] = r
#                 both += res["cube"]["base"] is not None and res["plate"]["base"] is not None
#                 show(frame, res, label)
#                 if stop.requested():
#                     arm.hold()
#                     raise PP.Stopped(stop.reason, 0)
#             return both >= 2

#         def try_lock(label):
#             nonlocal lock_tries
#             lock_tries += 1
#             ui.update("Find objects", f"both in view at {label}: averaging {PP.DETECT_FRAMES} frames")
#             locked, msg = PP.lock_targets(ctx, lambda: None)
#             ui.note(f"lock at {label}: {msg}")
#             return locked

#         def lock_one(name):
#             pts, yaws = [], []
#             for _ in range(PP.DETECT_FRAMES):
#                 frame = PP.read_frame(cap)
#                 q = arm.q6()
#                 r = perc.detect(frame, q[:5])
#                 if r[name]["base"] is not None:
#                     pts.append(r[name]["base"])
#                     if name == "cube" and r["cube"].get("yaw") is not None:
#                         yaws.append(r["cube"]["yaw"])
#                 cv.waitKey(1)
#             if len(pts) < PP.DETECT_FRAMES * 0.7:
#                 return None
#             if np.max(np.linalg.norm(np.array(pts) - np.median(pts, 0), axis=1)) * 1000 > PP.MAX_SPREAD_MM:
#                 return None
#             o = {"base": np.median(pts, 0)}
#             if yaws:
#                 o["yaw"] = float(np.angle(np.mean(np.exp(4j * np.array(yaws)))) / 4) % (np.pi / 2)
#             return o

#         def separate_views():
#             """Fallback: lock each object from its own best view (positions are in the base
#             frame, so they combine). Only used with --allow-separate-views."""
#             out = {}
#             for n in ("cube", "plate"):
#                 i = lib.best_view_for([known[n]], arm.q6()[:5])
#                 if i is None:
#                     return fail(f"no view frames the {'cube' if n == 'cube' else 'tray'} cleanly")
#                 go(i, f"locking {'cube' if n == 'cube' else 'tray'} alone")
#                 o = lock_one(n)
#                 if o is None:
#                     return fail(f"could not lock the {'cube' if n == 'cube' else 'tray'} reliably")
#                 print(f"  locked {'cube' if n == 'cube' else 'tray'} at {np.round(o['base'] * 1000, 1)} mm")
#                 out[n] = o
#             return out["cube"], out["plate"], arm.q6()

#         # ---- optional color teaching at the first view
#         scan = lib.scan_plan(args.scan_views, arm.q6())
#         missing = [n for n in ("cube", "plate") if perc.profiles[n]["lab"] is None]
#         if args.teach or missing:
#             if missing:
#                 print(f"No color taught yet for: {', '.join('cube' if m == 'cube' else 'tray' for m in missing)}.")
#             if stop.prompt("Enter = move to the first view to teach colors, q = quit: ", ["", "q"]) != "":
#                 return fail("quit before teaching colors")
#             go(scan[0], "teach")
#             print("TEACH: c = cube color, p = tray color (drag over the TOP face), SPACE = start search")
#             while True:
#                 frame = PP.read_frame(cap)
#                 q = arm.q6()
#                 res = perc.detect(frame, q[:5])
#                 cv.imshow(SEARCH_WIN, PP.draw(frame, res, "c cube | p tray | SPACE start search", True))
#                 k = cv.waitKey(30) & 0xFF
#                 if k in (ord("c"), ord("p")):
#                     perc.teach(frame, "cube" if k == ord("c") else "plate")
#                 elif k == ord(" "):
#                     break
#                 elif k in (ord("q"), 27):
#                     return fail("quit during color teaching")
#         elif not args.yes:
#             if stop.prompt("\nThe arm will now move ON ITS OWN to look for the cube and tray.\n"
#                            "Enter = start search, q = quit: ", ["", "q"]) != "":
#                 return fail("search not started")
#         stop.clear()

#         # ---- FAST SWEEP: one continuous move through all scan views, camera thread watching
#         queue_ = list(scan)
#         if not args.no_sweep:
#             t0 = time.time()
#             path, prev = [], arm.q6()
#             for i in scan:
#                 seg = safe_path(kin0, perc.table_z, prev, np.r_[lib.q[i], grip], lib)
#                 path += seg
#                 prev = seg[-1]
#             watcher = SweepWatcher(cap, perc, kin0, arm)
#             watcher.start()
#             ui.update("Find objects", f"fast sweep through {len(scan)} views at {a.search_speed:.0f} deg/s")
#             ctx.moved()

#             def sweep_progress(f):
#                 ui.step(f"fast sweep  |  cube {'seen' if 'cube' in watcher.known else '?'}, "
#                         f"tray {'seen' if 'plate' in watcher.known else '?'}", f)
#                 if watcher.view is not None:
#                     cv.imshow(SEARCH_WIN, watcher.view)
#             try:
#                 finished = arm.move(path, a.search_speed, stop, on_progress=sweep_progress,
#                                     until=watcher.both, settle_s=0.0)
#             finally:
#                 watcher.running = False
#                 watcher.join(timeout=1.0)
#             known.update(watcher.known)
#             ui.note(f"fast sweep: {time.time() - t0:.1f} s, {watcher.frames} frames, {seen_txt()}"
#                     + ("" if finished else " -> stopped early"))
#             arm.wait_still(stop)
#             if not watcher.both():
#                 ui.note("sweep did not see both: falling back to stop-and-go views")
#             # queue_ stays as the stop-and-go fallback; targeted views are tried first

#         # ---- search loop (targeted views; stop-and-go scan only as a fallback)
#         # Never give up early. Rules, checked before every move:
#         #  1. an object only seen CLIPPED at the image edge -> go to a view centred on it,
#         #     so its position/size estimate is reliable before deciding anything
#         #  2. both seen cleanly -> view that frames both (margin relaxed 45 -> 25 -> 12 px)
#         #  3. no such view -> remember "too far apart" and keep scanning (another view may
#         #     still catch both); only after the whole scan: fail / separate views
#         step = 0
#         too_far = None
#         refined = set()                                  # objects we already re-centred on
#         while True:
#             target, label = None, None
#             if "cube" in known and "plate" in known and lock_tries < MAX_LOCK_TRIES:
#                 unclear = [n for n in ("cube", "plate") if not known[n]["clean"] and n not in refined]
#                 if unclear:
#                     n = unclear[0]
#                     refined.add(n)
#                     target = lib.best_view_for([known[n]], arm.q6()[:5], tried_targeted, margin=25)
#                     label = f"centring on the {'cube' if n == 'cube' else 'tray'}"
#                     if target is not None:
#                         ui.note(f"{'cube' if n == 'cube' else 'tray'} only seen at the image edge: {label}")
#                 elif too_far is None:
#                     for margin in (45, 25, 12):
#                         target = lib.best_view_for([known["cube"], known["plate"]], arm.q6()[:5],
#                                                    tried_targeted, margin=margin)
#                         if target is not None:
#                             break
#                     label = "framing both"
#                     if target is None:
#                         too_far = np.linalg.norm(known["cube"]["center"][:2] - known["plate"]["center"][:2]) * 100
#                         ui.note(f"no single view frames both yet ({too_far:.0f} cm apart): continuing the scan")
#                     else:
#                         ui.note("both objects located: moving to a view that frames both")
#             if target is not None:
#                 tried_targeted.add(target)
#                 ui.update("Find objects", f"{label}  |  {seen_txt()}")
#                 go(target, label)
#                 if look(label):
#                     locked = try_lock(label)
#                     if locked is not None:
#                         return locked
#                 if label == "framing both":
#                     too_far = None                       # positions refined: allow another framing try
#                 continue
#             if not queue_:
#                 if "cube" in known and "plate" in known:
#                     d = np.linalg.norm(known["cube"]["center"][:2] - known["plate"]["center"][:2]) * 100
#                     if args.allow_separate_views:
#                         ui.note(f"no single view frames both ({d:.0f} cm apart): locking from separate views")
#                         return separate_views()
#                     return fail(f"both found but never in one frame ({d:.0f} cm apart); move them closer "
#                                 "or use --allow-separate-views")
#                 return fail(f"scan finished without a frame containing both ({seen_txt()}); "
#                             "check colors (--teach), lighting, reach")
#             i = queue_.pop(0)
#             step += 1
#             label = f"scan view {step}/{len(scan)}"
#             ui.update("Find objects", f"{label}  |  {seen_txt()}")
#             go(i, label)
#             ui.step(f"looking at {label}", step / len(scan))
#             if look(label):
#                 locked = try_lock(label)
#                 if locked is not None:
#                     return locked
#             too_far = None                               # new sightings: re-evaluate framing

#     return search_observe


# def main():
#     p = PP.build_parser(leader_required=False, description=__doc__)
#     p.add_argument("--scan-views", type=int, default=10, help="max views in the coverage scan")
#     p.add_argument("--teach", action="store_true", help="teach cube/tray colors at the first view")
#     p.add_argument("--confirm-plan", action="store_true", help="wait for Enter before executing the plan")
#     p.add_argument("--yes", action="store_true", help="don't ask before the search starts moving the arm")
#     p.add_argument("--allow-separate-views", action="store_true",
#                    help="if no single view frames both, lock cube and tray from different views")
#     p.add_argument("--search-speed", type=float, default=60.0,
#                    help="joint speed (deg/s) for the sweep and view-to-view moves (high above the table)")
#     p.add_argument("--no-sweep", action="store_true", help="old stop-and-go scan instead of the fast sweep")
#     p.add_argument("--rebuild-cache", action="store_true", help="ignore view_cache/ and rebuild the library")
#     a = PP.finish_args(p.parse_args())
#     a.go = not a.confirm_plan

#     # build the view library before touching the robot
#     K, D = np.load(PP.config.CAMERA_MATRIX_PATH), np.load(PP.config.DIST_COEFFS_PATH)
#     X = np.load(a.hand_eye)
#     kin0 = PP.SO101Kinematics(tip_offset_m=0.0)
#     t0 = time.time()
#     if a.rebuild_cache:
#         for f in CACHE_DIR.glob("lib_*.npz"):
#             f.unlink()
#     lib = ViewLibrary.load_or_build(kin0, X, K, D, a.table_z_mm / 1000.0, a.scan_views)
#     print(f"  (ready in {time.time() - t0:.1f} s)")
#     PP.run(a, search_observe_factory(lib, a))


# if __name__ == "__main__":
#     main()
