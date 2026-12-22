"""Camera v3 for the Isaac twin: Isaac renders an ideal pinhole, so the real lens (Shilpitha's ChArUco intrinsics,
strong barrel distortion, off-centre principal point) is applied afterwards as an image warp.

For every output pixel of the 480x640 portrait wrist image: portrait -> landscape sensor pixel -> undistorted
normalised ray (OpenCV model k1 k2 p1 p2 k3) -> pixel of a wider, centred pinhole render. Saved as a grid for
torch.nn.functional.grid_sample (align_corners=False) plus the render size and focal length.

The radial polynomial folds back at normalised radius 0.95 (distorted 0.65); ~5% of the image (the corners) lies
beyond distorted radius 0.60. There the radius is extended linearly from 0.60 (approximation, no board data there).

    python tools/make_v3_remap.py
"""

import json
from pathlib import Path

import cv2
import numpy as np

ASSETS = Path(__file__).resolve().parent / "wrist_intrinsics_shilpitha"
WIN = Path(__file__).resolve().parents[1] / "isaac/assets/scenes/so101_sharpener_cube/wrist_camera_v3.npz"
RD_SAFE = 0.60
RENDER_F = 500.0  # render focal length in pixels (real camera: 571 at the centre, where it is soft anyway)
APERTURE_MM = 20.955


def undistort_norm(xd, yd, K, D):
    """Distorted normalised landscape coords -> undistorted, with the linear extension past RD_SAFE."""
    k1, k2, p1, p2, k3 = D[:5]
    # iterative inversion of the full model (OpenCV's scheme), many iterations, then fix the outer ring radially
    x, y = xd.copy(), yd.copy()
    for _ in range(200):
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = (xd - dx) / rad, (yd - dy) / rad
    rdd = np.hypot(xd, yd)
    # radial-only inverse table on the monotonic part, and its linear extension
    r = np.linspace(0, 0.95, 40001)
    rd = r * (1 + k1 * r**2 + k2 * r**4 + k3 * r**6)
    i = np.searchsorted(rd, RD_SAFE)
    slope = (r[i] - r[i - 50]) / (rd[i] - rd[i - 50])
    outer = rdd > RD_SAFE
    r_out = r[i] + (rdd[outer] - RD_SAFE) * slope
    s = r_out / rdd[outer]
    x[outer], y[outer] = xd[outer] * s, yd[outer] * s
    return x, y


def main():
    K = np.load(ASSETS / "camera_matrix.npy")
    D = np.load(ASSETS / "dist_coeffs.npy").ravel()
    vp, up = np.meshgrid(np.arange(640) + 0.0, np.arange(480) + 0.0, indexing="ij")  # portrait rows (v), cols (u)
    xl, yl = 639.0 - vp, up  # landscape pixel of each portrait pixel
    xd, yd = (xl - K[0, 2]) / K[0, 0], (yl - K[1, 2]) / K[1, 1]
    xn, yn = undistort_norm(xd, yd, K, D)
    # check the inverse on the safe region with OpenCV's forward model
    safe = np.hypot(xd, yd) <= RD_SAFE
    pts = np.stack([xn[safe], yn[safe], np.ones(safe.sum())], 1)
    back, _ = cv2.projectPoints(pts.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, D)
    err = np.abs(back.reshape(-1, 2) - np.stack([xl[safe], yl[safe]], 1)).max()
    xp, yp = yn, -xn  # portrait normalised, OpenCV (x right, y down)
    half_w = np.abs(xp).max() * 1.02
    half_h = np.abs(yp).max() * 1.02
    W = int(np.ceil(2 * half_w * RENDER_F / 2) * 2)
    H = int(np.ceil(2 * half_h * RENDER_F / 2) * 2)
    cx, cy = W / 2, H / 2
    ur, vr = cx + RENDER_F * xp, cy + RENDER_F * yp  # render pixel (continuous, pixel-centre convention: +0.5)
    grid = np.stack([(ur + 0.5) / W * 2 - 1, (vr + 0.5) / H * 2 - 1], -1).astype(np.float32)  # (640, 480, 2)
    focal_mm = RENDER_F * APERTURE_MM / W
    meta = {"render_width": W, "render_height": H, "render_focal_px": RENDER_F, "focal_length_mm": focal_mm,
            "horizontal_aperture_mm": APERTURE_MM, "inverse_check_max_px": float(err),
            "fraction_extrapolated": float((~safe).mean()), "rd_safe": RD_SAFE,
            "source": "Shilpitha ChArUco intrinsics (assets/wrist_intrinsics_shilpitha)"}
    WIN.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(WIN, grid=grid, meta=json.dumps(meta))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
