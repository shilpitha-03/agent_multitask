"""Perception tests with a mocked Claude client and a synthetic camera. No robot, no API."""
import json
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from skills.geometry import CameraModel, raw_to_rot, rotate_image
from skills.perception import (ClaudeDetector, Detection, draw_detection, locate, model_image_limits,
                               parse_detection, resized_size)

W, H = 480, 640   # rotated image


# ------------------------------------------------------------------ parsing / validation
def test_parse_valid_and_fenced():
    js = {"found": True, "center_px": [200.5, 300], "bbox_px": [180, 280, 220, 320], "angle_deg": 100,
          "confidence": 0.9, "notes": ""}
    for text in (json.dumps(js), "```json\n" + json.dumps(js) + "\n```", "Here: " + json.dumps(js)):
        d, err = parse_detection(text, W, H)
        assert err is None and d["center_px"] == [200.5, 300.0]
        assert d["angle_deg"] == pytest.approx(-80.0)           # wrapped into [-90, 90)


@pytest.mark.parametrize("patch,msg", [
    ({"center_px": [500, 300]}, "outside"),
    ({"bbox_px": [180, 280, 170, 320]}, "x1 > x0"),
    ({"center_px": [100, 100]}, "not inside"),
    ({"center_px": [1, 2, 3]}, "must be"),
])
def test_parse_rejects(patch, msg):
    js = {"found": True, "center_px": [200, 300], "bbox_px": [180, 280, 220, 320], "angle_deg": 0,
          "confidence": 0.9, "notes": ""}
    js.update(patch)
    d, err = parse_detection(json.dumps(js), W, H)
    assert d is None and msg in err


def test_parse_not_found_and_garbage():
    d, err = parse_detection('{"found": false, "center_px": [0,0], "bbox_px": [0,0,0,0], "angle_deg": 0, '
                             '"confidence": 0, "notes": "no cube"}', W, H)
    assert err is None and d["found"] is False and d["center_px"] is None
    assert parse_detection("I see a cube", W, H)[0] is None


def test_image_size_rules():
    assert resized_size(480, 640, *model_image_limits("claude-sonnet-5-5")) == (480, 640)
    assert resized_size(480, 640, *model_image_limits("claude-haiku-4-5")) == (480, 640)
    assert resized_size(1920, 1080, 1568, 1568) == (1456, 819)            # example from the API docs
    assert model_image_limits("claude-haiku-4-5") == (1568, 1568)
    assert model_image_limits("claude-opus-5-5") == (2576, 4784)


# ------------------------------------------------------------------ mocked Claude client
def _resp(text, stop="end_turn", model="claude-sonnet-5-5"):
    return SimpleNamespace(stop_reason=stop, stop_details=None, model=model, _request_id="req_1",
                           content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
                           usage=SimpleNamespace(input_tokens=500, output_tokens=60, cache_read_input_tokens=0,
                                                 cache_creation_input_tokens=0))


class FakeClient:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        return self.replies.pop(0)


VCFG = {"model": "claude-sonnet-5-5", "effort": "medium", "retries": 1, "refusal_fallback": True,
        "structured_output": True, "oversized_image": "error"}


def test_claude_detector_retries_then_succeeds():
    good = {"found": True, "center_px": [240, 320], "bbox_px": [220, 300, 260, 340], "angle_deg": 10,
            "confidence": 0.8, "notes": ""}
    client = FakeClient([_resp('{"found": true, "center_px": [999, 1], "bbox_px": [0,0,1,1], "angle_deg": 0, '
                               '"confidence": 1, "notes": ""}'), _resp(json.dumps(good))])
    det = ClaudeDetector(VCFG, client=client).detect(np.zeros((H, W, 3), np.uint8), "red cube", "a red cube")
    assert det.found and det.center_px == [240, 320] and det.attempts == 2 and det.error is None
    assert det.usage["input_tokens"] == 1000
    first, second = client.calls
    text = first["messages"][0]["content"][1]["text"]
    assert "480 x 640" in text and "TOP face" in text and "red cube" in text
    assert "rejected" in second["messages"][0]["content"][1]["text"]
    assert first["fallbacks"] == "default" and first["betas"] == ["server-side-fallback-2026-07-01"]
    assert first["output_config"]["format"]["type"] == "json_schema"
    assert first["messages"][0]["content"][0]["transformations"] == {"oversized_image": "error"}


def test_claude_detector_refusal():
    det = ClaudeDetector(VCFG, client=FakeClient([_resp("", stop="refusal")])).detect(
        np.zeros((H, W, 3), np.uint8), "red cube")
    assert not det.found and det.error.startswith("refused")


def test_claude_detector_rescales_when_downsized():
    cfg = {**VCFG, "oversized_image": "downsize", "model": "claude-haiku-4-5"}
    big = np.zeros((1080, 1920, 3), np.uint8)                       # processed at 1456x819
    reply = {"found": True, "center_px": [728, 409.5], "bbox_px": [700, 380, 756, 440], "angle_deg": 0,
             "confidence": 0.9, "notes": ""}
    det = ClaudeDetector(cfg, client=FakeClient([_resp(json.dumps(reply))])).detect(big, "red cube")
    assert det.center_px[0] == pytest.approx(728 * 1920 / 1456)
    assert det.center_px[1] == pytest.approx(409.5 * 1080 / 819)


# ------------------------------------------------------------------ locate (synthetic scene)

def look_at(cam_pos, target, up=(0, 0, 1)):
    """OpenCV camera pose in base (x right, y down, z forward) looking at target."""
    cam_pos, target = np.asarray(cam_pos, float), np.asarray(target, float)
    z = target - cam_pos
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([x, y, z]), cam_pos
    return T


class FakeKin:
    def __init__(self, T):
        self.T = T

    def fk(self, q):
        return self.T


def scene(rotation=-90, cube_xy=(0.25, 0.04), yaw_deg=20.0, side=0.025):
    K = np.array([[571.5, 0, 295.0], [0, 570.1, 288.2], [0, 0, 1]])
    cam = CameraModel(K, np.zeros(5), np.eye(4), (640, 480))
    T = look_at([0.12, 0.0, 0.26], [cube_xy[0] + 0.01, cube_xy[1] - 0.01, 0.0])
    c = np.array([*cube_xy, side])
    a = math.radians(yaw_deg)
    ex, ey = np.array([math.cos(a), math.sin(a), 0]) * side / 2, np.array([-math.sin(a), math.cos(a), 0]) * side / 2
    top = np.array([c + ex + ey, c - ex + ey, c - ex - ey, c + ex - ey])
    raw = np.full((480, 640, 3), 120, np.uint8)
    cv2.fillPoly(raw, [np.round(cam.project(top, T)).astype(np.int32)], (30, 30, 210))
    return cam, FakeKin(T), c, top, rotate_image(raw, rotation), T


@pytest.mark.parametrize("rotation", [-90, 90, 0])
def test_locate_recovers_position_and_yaw(rotation):
    cam, kin, c, top, rot, T = scene(rotation)
    uv_c = raw_to_rot(cam.project(c[None], T)[0], rotation, (640, 480))
    tops = raw_to_rot(cam.project(top, T), rotation, (640, 480))
    e = tops[0] - tops[3]                                      # one top edge, in the rotated image
    angle = math.degrees(math.atan2(-e[1], e[0]))              # ccw on screen
    det = Detection("red cube", True, uv_c.tolist(), [*tops.min(0), *tops.max(0)], angle, 0.9)
    loc = locate(det, np.zeros(5), cam, kin, rotation, 0.025, 0.0, image_rot=rot, symmetry_deg=90)
    np.testing.assert_allclose(loc["xyz"], c, atol=1e-6)
    assert abs(((loc["yaw_claude_deg"] - 20) + 45) % 90 - 45) < 3.0   # edge projected through a perspective view
    rf = loc["refine"]
    assert rf["ok"] and abs(((rf["yaw_deg"] - 20) + 45) % 90 - 45) < 3.0
    assert rf["size_mm"][0] == pytest.approx(25, abs=2.5)
    assert np.hypot(*(np.array(rf["centroid_mm"]) - c[:2] * 1000)) < 1.5
    assert draw_detection(rot, det, loc, click=uv_c).shape == rot.shape


def test_locate_not_found():
    cam, kin, *_ = scene()
    loc = locate(Detection("red cube", False, error="nope"), np.zeros(5), cam, kin, -90, 0.025, 0.0)
    assert loc["found"] is False and loc["xyz"] is None


def test_best_match_is_not_found():
    """Dec 6: Claude said found=true for a white eraser while noting it was not black."""
    from skills.perception import parse_detection
    reply = {"reasoning": "only a white eraser; not black", "matches_description": False, "found": True,
             "center_px": [44, 201], "bbox_px": [0, 171, 90, 231], "angle_deg": 10, "confidence": 0.6, "notes": "best"}
    d, err = parse_detection(json.dumps(reply), 480, 640)
    assert err is None and d["found"] is False and "does not match" in d["notes"] and d["center_px"] is None
    reply.update(matches_description=True)
    assert parse_detection(json.dumps(reply), 480, 640)[0]["found"] is True
