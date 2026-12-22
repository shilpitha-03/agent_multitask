import math

import torch
import torch.nn.functional as F
from isaaclab.envs import ManagerBasedEnv
from isaaclab.managers import SceneEntityCfg
from leisaac.enhance.envs.mdp import image


def _gaussian_blur(img: torch.Tensor, sigma: float) -> torch.Tensor:
    """(N, C, H, W) float -> same, separable Gaussian with reflect padding."""
    if sigma <= 0:
        return img
    r = max(1, math.ceil(3 * sigma))
    x = torch.arange(-r, r + 1, device=img.device, dtype=img.dtype)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    k = k / k.sum()
    c = img.shape[1]
    img = F.conv2d(F.pad(img, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    return F.conv2d(F.pad(img, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)


def camera_rgb_with_cast(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("wrist"),
    gain: tuple[float, float, float] = (1.0, 1.0, 1.0),
    base_sigma: float = 0.0,
    near_sigma: float = 0.0,
    focus_near: float = 0.2,
    focus_ramp: float = 0.1,
    remap: str | None = None,
) -> torch.Tensor:
    """uint8 RGB as the real USB wrist camera gives it:
    - colour cast: per-channel gain on the true-colour render;
    - softness: Gaussian blur of `base_sigma` px everywhere;
    - fixed focus: pixels nearer than `focus_near` m blur toward `near_sigma` px, fully at
      `focus_near - focus_ramp` (needs "distance_to_image_plane" in the camera's data_types).
    The real camera is sharp on the far wall and cups but smooth on the mat right under the jaws."""
    img = image(env, sensor_cfg, "rgb", normalize=False).float()
    if base_sigma > 0 or near_sigma > 0:
        x = img.permute(0, 3, 1, 2)
        sharp = _gaussian_blur(x, base_sigma)
        if near_sigma > 0:
            depth = env.scene.sensors[sensor_cfg.name].data.output["distance_to_image_plane"].permute(0, 3, 1, 2)
            depth = torch.nan_to_num(depth, nan=10.0, posinf=10.0)
            w = ((focus_near - depth) / focus_ramp).clamp(0, 1)
            sharp = sharp + w * (_gaussian_blur(x, near_sigma) - sharp)
        img = sharp.permute(0, 2, 3, 1)
    g = torch.tensor(gain, device=img.device, dtype=torch.float32)
    jitter = getattr(env, "wrist_camera_jitter", None)  # (N, 3) exposure x colour cast from randomize_appearance
    if jitter is not None:
        g = g * jitter[:, None, None, :]
    img = img * g
    if remap is not None:  # lens model (camera v3): wide pinhole render -> real distorted 480x640 portrait image
        grid = _remap_grid(remap, img.device)
        x = img.permute(0, 3, 1, 2)
        x = F.grid_sample(x, grid.expand(x.shape[0], -1, -1, -1), mode="bilinear", padding_mode="border",
                          align_corners=False)
        img = x.permute(0, 2, 3, 1)
    return img.clamp(0, 255).to(torch.uint8)


_GRIDS: dict = {}


def _remap_grid(path: str, device) -> torch.Tensor:
    """(1, H, W, 2) grid_sample grid from make_v3_remap.py, cached per path and device."""
    key = (path, str(device))
    if key not in _GRIDS:
        import numpy as np

        _GRIDS[key] = torch.from_numpy(np.load(path)["grid"]).to(device)[None]
    return _GRIDS[key]
