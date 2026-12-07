#!/usr/bin/env python
"""Copy the calibration results and URDF used by the hand-eye calibration into assets/,
and write assets/calib_manifest.json (source path, sha256, image size, frames, offsets).

Read-only on the source folders. Safe to re-run: it overwrites assets/ only.

    python tools/make_assets.py
"""
import hashlib
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
HE = Path.home() / "Downloads/so101_handeye_additions/camera-calibration/so101_handeye_scripts"
ARM = Path.home() / "Documents/so101/SO-ARM100"

SOURCES = {
    "camera_matrix.npy": HE / "camera_matrix.npy",
    "dist_coeffs.npy": HE / "dist_coeffs.npy",
    "T_gripper_camera.npy": HE / "outputs/T_gripper_camera.npy",
    "so101_new_calib.urdf": ARM / "Simulation/SO101/so101_new_calib.urdf",
}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ASSETS.mkdir(exist_ok=True)
    files = {}
    for name, src in SOURCES.items():
        if not src.is_file():
            sys.exit(f"missing source: {src}")
        shutil.copy2(src, ASSETS / name)
        files[name] = {"source": str(src), "sha256": sha256(src),
                       "source_mtime": datetime.fromtimestamp(src.stat().st_mtime).isoformat(timespec="seconds")}

    # Kinematics-only URDF: placo cannot load the original without its STL meshes.
    # Removing <visual>/<collision> leaves joints and frames untouched (FK identical, see tests).
    tree = ET.parse(ASSETS / "so101_new_calib.urdf")
    for link in tree.getroot().findall("link"):
        for tag in ("visual", "collision"):
            for e in link.findall(tag):
                link.remove(e)
    kin = ASSETS / "so101_new_calib_kinematic.urdf"
    tree.write(kin, xml_declaration=True, encoding="utf-8")
    files[kin.name] = {"source": "derived from so101_new_calib.urdf (visual/collision removed)",
                       "sha256": sha256(kin)}

    sys.path.insert(0, str(ARM))
    from so101_kinematics import JOINT_OFFSETS_DEG, TCP_FRAME  # noqa: E402

    K = np.load(ASSETS / "camera_matrix.npy")
    manifest = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "files": files,
        "image_size_wh": [640, 480],
        "image_rotation": 0,
        "camera_open": "cv2.VideoCapture(dev, cv2.CAP_V4L2), no size/fourcc set (driver default 640x480)",
        "distortion_model": "opencv plumb_bob (k1, k2, p1, p2, k3)",
        "ee_frame": TCP_FRAME,
        "hand_eye_meaning": "T_gripper_camera = pose of the OpenCV camera frame in gripper_frame_link (tip_offset 0), metres",
        "hand_eye_method": "DANIILIDIS (02_run_handeye_calibration.py, 31 samples)",
        "joint_offsets_deg_at_calibration": [float(v) for v in JOINT_OFFSETS_DEG],
        "K": K.tolist(),
        "notes": [
            "Verified 2026-12-05: re-estimating the ChArUco poses on data/images with camera_matrix.npy "
            "reproduces the stored T_camera_charuco exactly; *_standard_5coef.npy is off by 23-28 mm.",
            "FK of SO101Kinematics(tip_offset_m=0) reproduces every stored T_base_gripper (0.0 mm).",
        ],
    }
    (ASSETS / "calib_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(files)} files + calib_manifest.json to {ASSETS}")


if __name__ == "__main__":
    main()
