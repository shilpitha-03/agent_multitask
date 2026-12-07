"""Perception: Claude-vision detection + geometric localisation on the table plane.

detect: image (rotated, what Claude sees) + query -> Detection (pixels in that image)
locate: Detection + joint angles -> 3D point in the robot base frame (metres) + yaw

Claude only gives pixels. Depth comes from geometry: the pixel is mapped back to the raw
calibrated frame, back-projected with K/D, transformed with FK(q) @ T_gripper_camera, and
intersected with the plane z = table_z + top_height (Claude is asked for the TOP-face centre).
"""
from __future__ import annotations

import base64
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Protocol

import cv2
import numpy as np

from .geometry import CameraModel, rot_to_raw


# ================================================================== detection result
@dataclass
class Detection:
    query: str
    found: bool
    center_px: list | None = None      # [u, v] in the image given to the detector
    bbox_px: list | None = None        # [x0, y0, x1, y1]
    angle_deg: float | None = None     # long/top edge in the image, ccw on screen, [-90, 90)
    confidence: float = 0.0
    notes: str = ""
    image_wh: tuple = (0, 0)
    backend: str = ""
    model: str = ""
    latency_s: float = 0.0
    attempts: int = 0
    usage: dict = field(default_factory=dict)
    raw: list = field(default_factory=list)   # raw text of every attempt
    request_ids: list = field(default_factory=list)
    error: str | None = None

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        d["image_wh"] = tuple(d.get("image_wh", (0, 0)))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class Detector(Protocol):
    """Backend interface: swap Claude for another detector by implementing this."""
    name: str

    def detect(self, image_bgr: np.ndarray, query: str, description: str = "", others: str = "") -> Detection: ...


# ================================================================== prompt + parsing
SYSTEM_PROMPT = (
    "You are a precise visual localisation module for a robot arm. You receive one image from a "
    "camera mounted on the robot's wrist, looking down at a tabletop at an angle, and the name of one "
    "target object. You report where the target is in the image, in absolute pixel coordinates of "
    "that image. Answer with JSON only."
)

DETECT_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {"type": "string"},
        "matches_description": {"type": "boolean"},
        "found": {"type": "boolean"},
        "center_px": {"type": "array", "items": {"type": "number"}},
        "bbox_px": {"type": "array", "items": {"type": "number"}},
        "angle_deg": {"type": "number"},
        "confidence": {"type": "number"},
        "notes": {"type": "string"},
    },
    "required": ["reasoning", "matches_description", "found", "center_px", "bbox_px", "angle_deg", "confidence",
                 "notes"],
    "additionalProperties": False,
}


def build_prompt(w: int, h: int, query: str, description: str = "", others: str = "") -> str:
    desc = f" ({description})" if description else ""
    oth = (f"Other known objects that are NOT the target: {others}.\n" if others else "")
    return (
        f"Image size: {w} x {h} pixels (width x height). Coordinates: origin at the top-left corner, "
        f"x to the right (0 to {w}), y downward (0 to {h}). Use absolute pixel coordinates of this image.\n\n"
        f"Target: \"{query}\"{desc}.\n"
        + oth +
        "The table may also hold unknown distractor objects (erasers, other blocks, toys) and cups; the "
        "robot's own gripper may be at the image edge. Locate only the target.\n\n"
        "Return:\n"
        "- reasoning: first, list the candidate objects you see and check each one against the target's "
        "description: colour, shape and size. Two or three short sentences.\n"
        "- matches_description: true only if one object matches the description in colour AND shape. An "
        "object of the wrong colour is NOT the target, however similar its shape. Never report a 'best "
        "match': if nothing matches, the target is simply not in this image (it may be outside the view).\n"
        "- found: true only if matches_description is true and the target is clearly visible.\n"
        "- center_px: [x, y] of the centre of the target's TOP face (the face parallel to the table, "
        "facing up), not the centre of the whole silhouette. Be as precise as you can (one decimal allowed).\n"
        "- bbox_px: [x0, y0, x1, y1], a tight box around all visible parts of the target.\n"
        "- angle_deg: orientation in the image of the top face's longest edge (for a cube, any top edge), "
        "degrees in [-90, 90): 0 = parallel to the image x axis, positive = rotated counter-clockwise as "
        "seen on screen.\n"
        "- confidence: 0 to 1.\n"
        "- notes: at most one short sentence (e.g. partly occluded, at the image edge).\n"
        "If the target is not visible: found=false, center_px=[0,0], bbox_px=[0,0,0,0], angle_deg=0, "
        "confidence=0."
    )


def _extract_json(text: str):
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    elif not text.startswith("{"):
        i, j = text.find("{"), text.rfind("}")
        if i >= 0 and j > i:
            text = text[i:j + 1]
    return json.loads(text)


def wrap_angle(a: float, period: float = 180.0) -> float:
    """Wrap into [-period/2, period/2)."""
    return (a + period / 2) % period - period / 2


def parse_detection(text: str, w: float, h: float, tol_px: float = 2.0):
    """Validate Claude's JSON against an image of size w x h. Returns (dict, None) or (None, error)."""
    try:
        d = _extract_json(text)
    except (json.JSONDecodeError, ValueError) as e:
        return None, f"not valid JSON ({e})"
    if not isinstance(d, dict) or not isinstance(d.get("found"), bool):
        return None, "missing boolean 'found'"
    out = {"found": d["found"], "notes": str(d.get("notes", ""))[:300]}
    if d["found"] and d.get("matches_description") is False:      # a "best match" is not the target
        out["found"] = False
        out["notes"] = ("rejected: does not match the description. " + str(d.get("reasoning", "")))[:300]
    try:
        conf = float(d.get("confidence", 0.0))
    except (TypeError, ValueError):
        return None, "confidence is not a number"
    out["confidence"] = min(max(conf, 0.0), 1.0)
    if not out["found"]:
        out.update(center_px=None, bbox_px=None, angle_deg=None)
        return out, None
    c, b = d.get("center_px"), d.get("bbox_px")
    if not (isinstance(c, list) and len(c) == 2 and isinstance(b, list) and len(b) == 4):
        return None, "center_px must be [x, y] and bbox_px [x0, y0, x1, y1]"
    try:
        c = [float(v) for v in c]
        b = [float(v) for v in b]
        ang = float(d.get("angle_deg", 0.0))
    except (TypeError, ValueError):
        return None, "coordinates must be numbers"
    if not all(math.isfinite(v) for v in c + b + [ang]):
        return None, "coordinates must be finite"
    for name, xs, ys in (("center_px", [c[0]], [c[1]]), ("bbox_px", b[0::2], b[1::2])):
        if min(xs) < -tol_px or max(xs) > w + tol_px or min(ys) < -tol_px or max(ys) > h + tol_px:
            return None, f"{name} {c if name == 'center_px' else b} is outside the {w:g}x{h:g} image"
    c = [min(max(c[0], 0.0), w - 1e-6), min(max(c[1], 0.0), h - 1e-6)]
    b = [min(max(b[0], 0.0), w), min(max(b[1], 0.0), h), min(max(b[2], 0.0), w), min(max(b[3], 0.0), h)]
    if not (b[2] > b[0] and b[3] > b[1]):
        return None, f"bbox_px {b} must have x1 > x0 and y1 > y0"
    m = max(3.0, 0.1 * max(b[2] - b[0], b[3] - b[1]))
    if not (b[0] - m <= c[0] <= b[2] + m and b[1] - m <= c[1] <= b[3] + m):
        return None, f"center_px {c} is not inside bbox_px {b}"
    out.update(center_px=c, bbox_px=b, angle_deg=wrap_angle(ang, 180.0))
    return out, None


# ================================================================== image size handling
def model_image_limits(model: str):
    """(max long edge, max visual tokens) for the model's tier (Claude 4.7+ = high resolution)."""
    m = re.search(r"claude-[a-z]+-(\d+)(?:-(\d+))?", model or "")
    ver = (int(m.group(1)), int(m.group(2) or 0)) if m else (0, 0)
    return (2576, 4784) if ver >= (4, 7) else (1568, 1568)


def resized_size(width: int, height: int, max_edge: int, max_tokens: int):
    """Size Claude resizes an image to before looking at it (from the API docs)."""
    def fits(w, h):
        return (math.ceil(w / 28) * 28 <= max_edge and math.ceil(h / 28) * 28 <= max_edge
                and math.ceil(w / 28) * math.ceil(h / 28) <= max_tokens)
    if fits(width, height):
        return width, height
    if height > width:
        h, w = resized_size(height, width, max_edge, max_tokens)
        return w, h
    aspect = width / height
    lo, hi = 1, width
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if fits(mid, max(round(mid / aspect), 1)):
            lo = mid
        else:
            hi = mid
    return lo, max(round(lo / aspect), 1)


# ================================================================== Claude backend
class ClaudeDetector:
    name = "claude"

    def __init__(self, vision_cfg: dict, client=None):
        self.cfg = dict(vision_cfg)
        self._client = client

    @property
    def model(self):
        return self.cfg.get("model", "claude-sonnet-5-5")

    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()     # ANTHROPIC_API_KEY or an `ant auth login` profile
        return self._client

    def _encode(self, img):
        fmt = self.cfg.get("image_format", "png").lower()
        ext, media = (".jpg", "image/jpeg") if fmt in ("jpg", "jpeg") else (".png", "image/png")
        params = [cv2.IMWRITE_JPEG_QUALITY, 95] if ext == ".jpg" else []
        ok, buf = cv2.imencode(ext, img, params)
        if not ok:
            raise RuntimeError("image encoding failed")
        return media, base64.standard_b64encode(buf.tobytes()).decode("ascii")

    def _call(self, media, data, prompt, system=SYSTEM_PROMPT, schema=DETECT_SCHEMA):
        image_block = {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}
        if self.cfg.get("oversized_image", "error") == "error":
            image_block["transformations"] = {"oversized_image": "error"}
        output_config = {"effort": self.cfg.get("effort", "medium")}
        if self.cfg.get("structured_output", True):
            output_config["format"] = {"type": "json_schema", "schema": schema}
        kwargs = dict(model=self.model, max_tokens=int(self.cfg.get("max_tokens", 8000)), system=system,
                      messages=[{"role": "user", "content": [image_block, {"type": "text", "text": prompt}]}],
                      output_config=output_config)
        c = self.client()
        if self.cfg.get("refusal_fallback", True):
            return c.beta.messages.create(**kwargs, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        return c.messages.create(**kwargs)

    def detect(self, image_bgr, query, description="", others=""):
        h, w = image_bgr.shape[:2]
        if self.cfg.get("oversized_image", "error") == "error":
            pw, ph = w, h
        else:
            pw, ph = resized_size(w, h, *model_image_limits(self.model))
        media, data = self._encode(image_bgr)
        det = Detection(query=query, found=False, image_wh=(w, h), backend=self.name, model=self.model)
        usage = {"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
                 "cache_creation_input_tokens": 0}
        feedback, t0 = None, time.time()
        for attempt in range(1 + int(self.cfg.get("retries", 1))):
            prompt = build_prompt(pw, ph, query, description, others)
            if feedback:
                prompt += f"\n\nYour previous answer was rejected: {feedback}. Answer again, JSON only."
            det.attempts = attempt + 1
            try:
                resp = self._call(media, data, prompt)
            except Exception as e:  # noqa: BLE001 - reported to the caller, never raised into the agent
                det.error = _describe_api_error(e)
                break
            det.request_ids.append(getattr(resp, "_request_id", None))
            det.model = getattr(resp, "model", None) or det.model
            u = getattr(resp, "usage", None)
            for k in usage:
                usage[k] += int(getattr(u, k, 0) or 0)
            if resp.stop_reason == "refusal":
                sd = getattr(resp, "stop_details", None)
                det.error = f"refused ({getattr(sd, 'category', None)}): {getattr(sd, 'explanation', '')}"
                break
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            det.raw.append(text)
            if resp.stop_reason == "max_tokens":
                feedback = "the answer was cut off (max_tokens)"
                continue
            parsed, err = parse_detection(text, pw, ph)
            if err:
                feedback = err
                det.error = f"invalid answer: {err}"
                continue
            det.error = None
            sx, sy = w / pw, h / ph                       # 1.0 unless the API downsized the image
            det.found = parsed["found"]
            det.confidence = parsed["confidence"]
            det.notes = parsed["notes"]
            if det.found:
                det.center_px = [parsed["center_px"][0] * sx, parsed["center_px"][1] * sy]
                b = parsed["bbox_px"]
                det.bbox_px = [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy]
                det.angle_deg = parsed["angle_deg"]
            break
        det.usage = usage
        det.latency_s = time.time() - t0
        return det


    def ask(self, image_bgr, system: str, prompt: str, schema: dict, validate=None):
        """One image + prompt -> JSON dict matching `schema` (verify / scene questions).
        validate(d) -> error string or None; an invalid answer is retried like detect().
        Returns (dict or None, meta {"model", "latency_s", "usage", "attempts", "raw", "error"})."""
        media, data = self._encode(image_bgr)
        meta = {"model": self.model, "usage": {"input_tokens": 0, "output_tokens": 0}, "attempts": 0, "raw": [],
                "error": None, "request_ids": []}
        feedback, t0, out = None, time.time(), None
        for attempt in range(1 + int(self.cfg.get("retries", 1))):
            meta["attempts"] = attempt + 1
            text_prompt = prompt + (f"\n\nYour previous answer was rejected: {feedback}. Answer again, JSON only."
                                    if feedback else "")
            try:
                resp = self._call(media, data, text_prompt, system=system, schema=schema)
            except Exception as e:  # noqa: BLE001
                meta["error"] = _describe_api_error(e)
                break
            meta["request_ids"].append(getattr(resp, "_request_id", None))
            u = getattr(resp, "usage", None)
            for k in meta["usage"]:
                meta["usage"][k] += int(getattr(u, k, 0) or 0)
            if resp.stop_reason == "refusal":
                meta["error"] = "refused"
                break
            text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
            meta["raw"].append(text)
            try:
                d = _extract_json(text)
            except (json.JSONDecodeError, ValueError) as e:
                feedback, meta["error"] = f"not valid JSON ({e})", "invalid answer"
                continue
            err = validate(d) if validate else None
            if err:
                feedback, meta["error"] = err, f"invalid answer: {err}"
                continue
            out, meta["error"] = d, None
            break
        meta["latency_s"] = time.time() - t0
        return out, meta


# ================================================================== verify + scene questions
VERIFY_SYSTEM = (
    "You check the result of a robot action from one image taken by a camera on the robot's wrist. "
    "Answer only what the image shows. Answer with JSON only."
)

VERIFY_SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string", "enum": ["yes", "no", "cannot_see"]},
        "confidence": {"type": "number"},
        "notes": {"type": "string"},
    },
    "required": ["answer", "confidence", "notes"],
    "additionalProperties": False,
}


def build_verify_prompt(obj: str, obj_desc: str, container: str, cont_desc: str) -> str:
    return (
        f"Container: \"{container}\" ({cont_desc}).\nObject: \"{obj}\" ({obj_desc}).\n\n"
        f"Question: is the {obj} INSIDE the {container} (resting in it, at least partly below its rim or "
        "visible through its opening)?\n"
        "- answer: \"yes\" if you can see it inside; \"no\" if you can see the container and the object is "
        "not in it (e.g. on the table next to it, on the rim, or still in the gripper); \"cannot_see\" if "
        "the container's inside is not visible enough to tell.\n"
        "- confidence: 0 to 1.\n- notes: at most one short sentence on what you see."
    )


SCENE_SYSTEM = (
    "You are the scene-understanding module of a tabletop robot arm. You receive one image from the "
    "camera on the robot's wrist and a list of known objects and containers. Report each one. "
    "Answer with JSON only."
)


def scene_schema(names, wheres):
    return {
        "type": "object",
        "properties": {
            "items": {"type": "array", "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": list(names)},
                    "visible": {"type": "boolean"},
                    "where": {"type": "string", "enum": list(wheres)},
                    "center_px": {"type": "array", "items": {"type": "number"}},
                    "confidence": {"type": "number"},
                },
                "required": ["name", "visible", "where", "center_px", "confidence"],
                "additionalProperties": False}},
            "notes": {"type": "string"},
        },
        "required": ["items", "notes"],
        "additionalProperties": False,
    }


def build_scene_prompt(w: int, h: int, objects: dict, containers: dict) -> str:
    lines = [f"Image size: {w} x {h} pixels; origin top-left, x right, y down; absolute pixel coordinates.", "",
             "Objects (things the robot moves):"]
    lines += [f"- \"{n}\": {d}" for n, d in objects.items()]
    lines += ["", "Containers (fixed on the table):"]
    lines += [f"- \"{n}\": {d}" for n, d in containers.items()]
    lines += ["", "Return one item per object AND per container, in the order listed:",
              "- visible: true only if you can see it.",
              "- where: for an object: \"table\" (lying on the table), the name of the container it is in, "
              "\"gripper\" (held by the robot's jaws), or \"unknown\". For a container: \"table\".",
              "- center_px: [x, y] of the centre of its TOP face (a container: the centre of its opening); "
              "[0, 0] if not visible.",
              "- confidence: 0 to 1.",
              "notes: at most one short sentence (e.g. anything unexpected on the table)."]
    return "\n".join(lines)


def _describe_api_error(e: Exception) -> str:
    try:
        import anthropic
    except ImportError:
        return f"{type(e).__name__}: {e}"
    if isinstance(e, anthropic.AuthenticationError):
        return "authentication failed: run `ant auth login` or set ANTHROPIC_API_KEY"
    if isinstance(e, anthropic.PermissionDeniedError):
        return f"permission denied: {e.message}"
    if isinstance(e, anthropic.NotFoundError):
        return f"model or endpoint not found: {e.message}"
    if isinstance(e, anthropic.RateLimitError):
        return "rate limited (after SDK retries); try again later"
    if isinstance(e, anthropic.BadRequestError):
        return f"bad request: {e.message}"
    if isinstance(e, anthropic.APIStatusError):
        return f"API error {e.status_code}: {e.message}"
    if isinstance(e, anthropic.APIConnectionError):
        return "network error: cannot reach the Claude API"
    return f"{type(e).__name__}: {e}"


def make_detector(vision_cfg: dict, client=None) -> Detector:
    backend = vision_cfg.get("backend", "claude")
    if backend == "claude":
        return ClaudeDetector(vision_cfg, client=client)
    raise ValueError(f"unknown vision backend {backend!r}")


# ================================================================== localisation
def _wrap_sym(deg: float, sym: float) -> float:
    return wrap_angle(deg, sym)


def _ang_diff(a: float, b: float, sym: float) -> float:
    return abs(wrap_angle(a - b, sym))


def refine_with_mask(image_rot, det: Detection, cam: CameraModel, T_base_cam, rotation: int, z_plane: float,
                     sym: float = 90.0, ab_tol: float = 18.0, l_tol: float = 70.0):
    """Colour mask of the object inside Claude's box (seeded at Claude's centre), projected onto the
    top-face plane, then minAreaRect in mm (same idea as pick_place.Perception.cube_yaw).
    Diagnostic only: side faces of a cube share its colour and bias the rectangle outward."""
    H, W = image_rot.shape[:2]
    x0, y0, x1, y1 = det.bbox_px
    pw, ph = 0.15 * (x1 - x0) + 4, 0.15 * (y1 - y0) + 4
    X0, Y0 = int(max(0, x0 - pw)), int(max(0, y0 - ph))
    X1, Y1 = int(min(W, x1 + pw + 1)), int(min(H, y1 + ph + 1))
    roi = image_rot[Y0:Y1, X0:X1]
    if roi.size == 0:
        return {"ok": False, "why": "empty box"}
    cx, cy = int(round(det.center_px[0])) - X0, int(round(det.center_px[1])) - Y0
    lab = cv2.cvtColor(cv2.GaussianBlur(roi, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    r = 3
    patch = lab[max(0, cy - r):cy + r + 1, max(0, cx - r):cx + r + 1].reshape(-1, 3)
    if len(patch) == 0:
        return {"ok": False, "why": "centre outside box"}
    ref = np.median(patch, axis=0)
    d = np.abs(lab - ref)
    mask = ((d[..., 0] <= l_tol) & (d[..., 1] <= ab_tol) & (d[..., 2] <= ab_tol)).astype(np.uint8)
    k = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lbl = cv2.connectedComponents(mask)
    if not (0 <= cy < lbl.shape[0] and 0 <= cx < lbl.shape[1]) or lbl[cy, cx] == 0:
        return {"ok": False, "why": "colour mask does not contain Claude's centre"}
    comp = (lbl == lbl[cy, cx]).astype(np.uint8)
    area = int(comp.sum())
    box_area = max((x1 - x0) * (y1 - y0), 1.0)
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(float) + [X0, Y0]
    P = cam.intersect_plane(rot_to_raw(cnt, rotation, cam.raw_wh), T_base_cam, z_plane)
    P = P[~np.isnan(P).any(axis=1)]
    if len(P) < 5:
        return {"ok": False, "why": "mask outline does not project onto the plane"}
    xy_mm = P[:, :2] * 1000.0
    (rcx, rcy), (rw, rh), _ = cv2.minAreaRect(xy_mm.astype(np.float32))
    box = cv2.boxPoints(cv2.minAreaRect(xy_mm.astype(np.float32)))
    e = box[1] - box[0]
    yaw = _wrap_sym(math.degrees(math.atan2(e[1], e[0])), sym)
    x, y = xy_mm[:, 0], xy_mm[:, 1]
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    A = cr.sum() / 2
    cen = ([((x + np.roll(x, -1)) * cr).sum() / (6 * A), ((y + np.roll(y, -1)) * cr).sum() / (6 * A)]
           if abs(A) > 1e-6 else [rcx, rcy])
    frac = area / box_area
    return {"ok": 0.15 <= frac <= 1.3, "why": "" if 0.15 <= frac <= 1.3 else f"mask covers {frac:.0%} of the box",
            "yaw_deg": yaw, "size_mm": [float(max(rw, rh)), float(min(rw, rh))],
            "centroid_mm": [float(cen[0]), float(cen[1])], "mask_fill": frac,
            "contour_rot": cnt.astype(int).tolist()}


def locate(det: Detection, q_deg, cam: CameraModel, kin, rotation: int, top_height_m: float,
           table_z_m: float, image_rot=None, symmetry_deg: float = 90.0, agree_deg: float = 15.0) -> dict:
    """Detection (rotated-image pixels) + LeRobot joint angles -> base-frame position.

    Returns {"found", "xyz" [m], "yaw" [rad], "score", ...diagnostics}. xyz is the TOP-face centre:
    the ray through Claude's pixel intersected with z = table_z + top_height."""
    if not det.found or det.center_px is None:
        return {"found": False, "xyz": None, "yaw": None, "score": 0.0,
                "why": det.error or det.notes or "not found"}
    T_bc = cam.T_base_cam(kin.fk(np.asarray(q_deg, float)))
    z = table_z_m + top_height_m
    c_rot = np.asarray(det.center_px, float)
    c_raw = rot_to_raw(c_rot, rotation, cam.raw_wh)
    P = cam.intersect_plane([c_raw], T_bc, z)[0]
    if np.isnan(P).any():
        return {"found": True, "xyz": None, "yaw": None, "score": 0.0,
                "why": "ray through the pixel does not hit the table plane"}

    # sensitivity: table-plane mm per image pixel at this point
    nb = cam.intersect_plane(rot_to_raw(np.array([c_rot + [1, 0], c_rot + [0, 1]]), rotation, cam.raw_wh), T_bc, z)
    mm_per_px = [float(np.linalg.norm(nb[0] - P) * 1000), float(np.linalg.norm(nb[1] - P) * 1000)]

    # yaw from Claude's in-image angle: project a short segment along the edge onto the plane
    yaw_claude = None
    if det.angle_deg is not None:
        a = math.radians(det.angle_deg)
        p2 = c_rot + 20.0 * np.array([math.cos(a), -math.sin(a)])   # ccw on screen = up = -v
        P2 = cam.intersect_plane([rot_to_raw(p2, rotation, cam.raw_wh)], T_bc, z)[0]
        if not np.isnan(P2).any():
            yaw_claude = _wrap_sym(math.degrees(math.atan2(P2[1] - P[1], P2[0] - P[0])), symmetry_deg)

    refine = None
    if image_rot is not None and det.bbox_px is not None:
        refine = refine_with_mask(image_rot, det, cam, T_bc, rotation, z, symmetry_deg)
    yaw, src, agree = yaw_claude, "claude", None
    if refine and refine.get("ok"):
        if yaw_claude is None:
            yaw, src = refine["yaw_deg"], "mask"
        else:
            agree = _ang_diff(yaw_claude, refine["yaw_deg"], symmetry_deg) <= agree_deg
            if agree:
                yaw, src = refine["yaw_deg"], "mask (agrees with claude)"
    score = det.confidence * (0.7 if agree is False else 1.0)

    ray = P - T_bc[:3, 3]
    view_deg = math.degrees(math.acos(min(1.0, abs(ray[2]) / np.linalg.norm(ray))))
    return {
        "found": True, "xyz": P.tolist(), "yaw": None if yaw is None else math.radians(yaw), "score": score,
        "xyz_mm": (P * 1000).round(1).tolist(), "yaw_deg": yaw, "yaw_source": src,
        "yaw_claude_deg": yaw_claude, "yaw_agree": agree, "plane_z_mm": z * 1000,
        "center_rot_px": c_rot.tolist(), "center_raw_px": c_raw.tolist(), "mm_per_px": mm_per_px,
        "camera_height_mm": float((T_bc[2, 3] - z) * 1000), "view_angle_deg": view_deg,
        "refine": refine, "T_base_cam": T_bc.tolist(), "q_deg": [float(v) for v in q_deg],
    }


def pixel_to_base(uv_rot, q_deg, cam: CameraModel, kin, rotation: int, z_plane_m: float):
    """Any pixel in the rotated image -> base-frame point on z = z_plane_m (for manual labels)."""
    T_bc = cam.T_base_cam(kin.fk(np.asarray(q_deg, float)))
    return cam.intersect_plane([rot_to_raw(np.asarray(uv_rot, float), rotation, cam.raw_wh)], T_bc, z_plane_m)[0]


# ================================================================== drawing
def draw_detection(image_rot, det: Detection, loc: dict | None = None, click=None, title: str = ""):
    """Annotated copy of the rotated image: Claude's box (green), centre (red), angle (yellow),
    colour-mask outline (cyan), manual click (magenta), text summary."""
    img = image_rot.copy()
    if det.found and det.bbox_px is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in det.bbox_px)
        cv2.rectangle(img, (x0, y0), (x1, y1), (0, 220, 0), 1)
        if loc and loc.get("refine") and loc["refine"].get("contour_rot"):
            cv2.polylines(img, [np.array(loc["refine"]["contour_rot"], np.int32)], True, (255, 220, 0), 1)
        cu, cv_ = det.center_px
        c = (int(round(cu)), int(round(cv_)))
        if det.angle_deg is not None:
            a = math.radians(det.angle_deg)
            dx, dy = 25 * math.cos(a), -25 * math.sin(a)
            cv2.line(img, (int(cu - dx), int(cv_ - dy)), (int(cu + dx), int(cv_ + dy)), (0, 230, 255), 1)
        cv2.drawMarker(img, c, (0, 0, 255), cv2.MARKER_CROSS, 14, 1)
        cv2.circle(img, c, 2, (0, 0, 255), -1)
    if click is not None:
        cv2.drawMarker(img, (int(round(click[0])), int(round(click[1]))), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 1)
    lines = [title or det.query,
             f"{det.model}  found={det.found}  conf={det.confidence:.2f}  {det.latency_s:.1f}s"]
    if loc and loc.get("xyz_mm"):
        x, y, z = loc["xyz_mm"]
        yaw = loc.get("yaw_deg")
        lines.append(f"base ({x:.1f}, {y:.1f}, {z:.1f}) mm  yaw {'-' if yaw is None else f'{yaw:.0f}'} deg")
    elif det.error:
        lines.append(det.error[:60])
    for i, t in enumerate(lines):
        y = 16 + 16 * i
        cv2.putText(img, t, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, t, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return img
