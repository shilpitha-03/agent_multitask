"""Camera v3c remap = camera v3/v3b remap with the outer-ring seam removed (2026-12-09).

make_v3_remap.py inverts the full lens model (k1 k2 p1 p2 k3, incl. tangential terms) inside distorted radius
RD_SAFE = 0.60 and switches to a radial-only linear extension outside. The two disagree at the boundary, so the
warped image tears along that ring (seen as "bitten" cubes near the bottom-left corner and arcs along the top edge;
0.2 % of pixels lie on the seam, ~5 % of the image is in the extrapolated ring).

v3c keeps the inner region bit-identical and makes the outer ring continuous: an outer pixel at distorted radius
rd > RD_SAFE takes the full-model inverse of the boundary point in the same direction, scaled radially by the same
linear extension of the radius used before. At rd = RD_SAFE both sides agree exactly. The render size, focal length
and grid convention are those of v3 (unchanged sensor / camera config); only the ring's source pixels move.

    python tools/make_v3c_remap.py
"""
import json
from pathlib import Path

import numpy as np

from make_v3_remap import ASSETS, RD_SAFE, undistort_norm

V3 = Path(__file__).resolve().parents[1] / "isaac/assets/scenes/so101_sharpener_cube/wrist_camera_v3.npz"
OUT = V3.with_name("wrist_camera_v3c.npz")


def full_inverse(xd, yd, D, n=200):
    k1, k2, p1, p2, k3 = D[:5]
    x, y = xd.copy(), yd.copy()
    for _ in range(n):
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x, y = (xd - dx) / rad, (yd - dy) / rad
    return x, y


def main():
    K = np.load(ASSETS / "camera_matrix.npy")
    D = np.load(ASSETS / "dist_coeffs.npy").ravel()
    v3 = np.load(V3)
    meta = json.loads(str(v3["meta"]))
    W, H, F = meta["render_width"], meta["render_height"], meta["render_focal_px"]
    vp, up = np.meshgrid(np.arange(640) + 0.0, np.arange(480) + 0.0, indexing="ij")
    xl, yl = 639.0 - vp, up
    xd, yd = (xl - K[0, 2]) / K[0, 0], (yl - K[1, 2]) / K[1, 1]
    xn, yn = undistort_norm(xd, yd, K, D)  # v3 (inner: full inverse; outer: radial-only extension)
    rdd = np.hypot(xd, yd)
    outer = rdd > RD_SAFE
    # radial extension factor exactly as in v3: r_out(rd) / r_out(RD_SAFE)
    r = np.linspace(0, 0.95, 40001)
    k1, k2, p1, p2, k3 = D[:5]
    rd_tab = r * (1 + k1 * r**2 + k2 * r**4 + k3 * r**6)
    i = np.searchsorted(rd_tab, RD_SAFE)
    slope = (r[i] - r[i - 50]) / (rd_tab[i] - rd_tab[i - 50])
    grow = (r[i] + (rdd[outer] - RD_SAFE) * slope) / r[i]
    bx, by = full_inverse(xd[outer] * RD_SAFE / rdd[outer], yd[outer] * RD_SAFE / rdd[outer], D)
    xn2, yn2 = xn.copy(), yn.copy()
    xn2[outer], yn2[outer] = bx * grow, by * grow
    xp, yp = yn2, -xn2
    ur, vr = W / 2 + F * xp, H / 2 + F * yp
    grid = np.stack([(ur + 0.5) / W * 2 - 1, (vr + 0.5) / H * 2 - 1], -1).astype(np.float32)
    old = v3["grid"]
    inner_same = bool(np.array_equal(grid[~outer], old[~outer]))
    us, vs = ((grid[..., 0] + 1) * W - 1) / 2, ((grid[..., 1] + 1) * H - 1) / 2

    def steps(a, b):
        return np.maximum.reduce([np.abs(np.diff(a, axis=0, prepend=a[:1])), np.abs(np.diff(a, axis=1, prepend=a[:, :1])),
                                  np.abs(np.diff(b, axis=0, prepend=b[:1])), np.abs(np.diff(b, axis=1, prepend=b[:, :1]))])
    uo, vo = ((old[..., 0] + 1) * W - 1) / 2, ((old[..., 1] + 1) * H - 1) / 2
    m = dict(meta, source=meta.get("source", "") + "; v3c: continuous outer ring (make_v3c_remap.py)",
             inner_region_identical_to_v3=inner_same, max_step_px_v3=float(steps(uo, vo).max()),
             max_step_px_v3c=float(steps(us, vs).max()), within_render=bool((np.abs(grid) <= 1).all()),
             max_shift_vs_v3_render_px=float(np.hypot(us - uo, vs - vo).max()), outer_fraction=float(outer.mean()))
    np.savez_compressed(OUT, grid=grid, meta=json.dumps(m))
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
