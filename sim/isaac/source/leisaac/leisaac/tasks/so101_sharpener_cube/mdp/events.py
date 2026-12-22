import math

import torch
from isaaclab.assets import RigidObject
from isaaclab.envs import ManagerBasedEnv
from leisaac.enhance.envs.mdp.events import _as_env_ids

from ..mat_profile import MAT_VERSION
from ..mat_profile import lift as mat_lift
from ..mat_profile import slope as mat_slope


def place_objects_apart(
    env: ManagerBasedEnv,
    env_ids,
    object_names: list[str],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    min_separation: float,
    yaw_range: tuple[float, float] = (-math.pi / 4, math.pi / 4),
    across_arm: tuple[str, ...] = (),
    jitter: dict[str, float] | None = None,
):
    """Drop `object_names` at random spots of a rectangle (env frame = robot base frame, metres), at least
    `min_separation` apart, with random yaw. Objects in `across_arm` lie with their long (x) axis across the
    arm's heading, as in the real demos. `jitter` {name: metres} shifts other objects (the cups) around their
    default spot."""
    ids = _as_env_ids(env, env_ids)
    n = len(ids)
    xy = {name: torch.zeros(n, 2) for name in object_names}
    lo, span = torch.tensor([x_range[0], y_range[0]]), torch.tensor([x_range[1] - x_range[0], y_range[1] - y_range[0]])
    for i in range(n):
        placed = []
        for name in object_names:
            for _ in range(200):
                p = lo + span * torch.rand(2)
                if all(torch.linalg.norm(p - q) >= min_separation for q in placed):
                    break
            placed.append(p)
            xy[name][i] = p
    for name in object_names:
        yaw = yaw_range[0] + (yaw_range[1] - yaw_range[0]) * torch.rand(n)
        if name in across_arm:
            yaw += torch.atan2(xy[name][:, 1], xy[name][:, 0]) + math.pi / 2
        _write_pose(env, name, ids, xy[name], yaw)
    for name, r in (jitter or {}).items():
        default = env.scene[name].data.default_root_pose.torch[ids, :2].cpu()
        _write_pose(env, name, ids, default + (torch.rand(n, 2) * 2 - 1) * r, torch.zeros(n))


def place_objects_realistic(
    env: ManagerBasedEnv,
    env_ids,
    real_fraction: float = 0.5,
    cup_jitter: float = 0.015,
):
    """Reset: lay out the three objects with placement.sample_layout. A `real_fraction` share of resets uses the
    band the real demos used (target in its own grasp band); the rest use the wider band. The cups shift by up to
    `cup_jitter` m, as they did between real recordings. The target is the current task's object."""
    import numpy as np

    from ..placement import CUPS_XY, OBJECTS, sample_layout
    from ..sharpener_cube_env_cfg import TASKS

    ids = _as_env_ids(env, env_ids)
    target = TASKS[env.cfg.task_index][1]
    rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,))))  # follows torch's seed
    for i in ids.tolist():
        cups = {c: np.asarray(xy) + rng.uniform(-cup_jitter, cup_jitter, 2) for c, xy in CUPS_XY.items()}
        mode = "real" if rng.random() < real_fraction else "wide"
        apply_layout(env, [i], sample_layout(rng, target, mode, cups=cups), cups)


def apply_layout(env, env_ids, objects: dict, cups: dict | None = None):
    """Put objects at {name: (x, y, yaw)} (and cups at {name: (x, y)}) in the given envs (robot base frame)."""
    ids = torch.as_tensor(_as_env_ids(env, env_ids), dtype=torch.long, device=env.device)
    n = len(ids)
    for name, (x, y, yaw) in objects.items():
        _write_pose(env, name, ids, torch.tensor([[x, y]] * n), torch.full((n,), float(yaw)))
    for name, (x, y) in (cups or {}).items():
        _write_pose(env, name, ids, torch.tensor([[float(x), float(y)]] * n), torch.zeros(n))


def _write_pose(env, name, ids, xy, yaw):
    obj: RigidObject = env.scene[name]
    dev = env.device
    pose = obj.data.default_root_pose.torch[ids].clone()
    pose[:, 0:2] = xy.to(dev)
    yaw = yaw.to(dev)
    if MAT_VERSION == "v1":
        pose[:, 3:7] = torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.cos(yaw / 2)], -1)
    else:
        # warped mat (twin v4): rest on the surface at x (+2 mm; the settle steps drop it), tilted to the local slope
        x = pose[:, 0]
        pose[:, 2] += mat_lift(x) + 0.002
        t = -torch.atan(mat_slope(x))  # rotation about world y; negative = the +x side rises
        ct, st, cy, sy = torch.cos(t / 2), torch.sin(t / 2), torch.cos(yaw / 2), torch.sin(yaw / 2)
        pose[:, 3:7] = torch.stack([st * sy, st * cy, ct * sy, ct * cy], -1)  # q_tilt * q_yaw, (x, y, z, w)
    pose[:, 0:3] += env.scene.env_origins[ids]
    obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
    obj.write_root_velocity_to_sim_index(root_velocity=torch.zeros(len(ids), 6, device=dev), env_ids=ids)


def set_material_color(env: ManagerBasedEnv, env_ids, path_suffix: str, color: tuple[float, float, float]):
    """Startup: set `inputs:diffuse_color_constant` on every OmniPBR shader under materials ending in `path_suffix`
    (e.g. recolour the yellow printed parts of the stock SO101 USD to the real robot's off-white PLA)."""
    from isaaclab.sim.utils.stage import get_current_stage
    from pxr import Gf, Sdf

    stage = get_current_stage()
    for prim in stage.Traverse():
        if prim.GetTypeName() == "Shader" and str(prim.GetPath().GetParentPath()).endswith(path_suffix):
            attr = prim.GetAttribute("inputs:diffuse_color_constant")
            if not attr:
                attr = prim.CreateAttribute("inputs:diffuse_color_constant", Sdf.ValueTypeNames.Color3f)
            attr.Set(Gf.Vec3f(*color))


def set_scene_materials(env: ManagerBasedEnv, env_ids, materials: dict | None = None, textures: dict | None = None):
    """Startup (SO101_APPEARANCE >= v2): set the scene's UsdPreviewSurface materials by Looks name in every env:
    `materials` {name: [r, g, b]} -> Shader inputs:diffuseColor, `textures` {name: [r, g, b]} -> Texture inputs:scale
    (alpha kept). Unknown names raise, so a profile cannot silently miss a material."""
    from isaaclab.sim.utils.stage import get_current_stage
    from pxr import Gf, Usd

    stage = get_current_stage()
    want = {("Shader", k): v for k, v in (materials or {}).items()} | {("Texture", k): v for k, v in (textures or {}).items()}
    found = set()
    for i in range(env.num_envs):
        for prim in Usd.PrimRange(stage.GetPrimAtPath(f"/World/envs/env_{i}/Scene")):
            key = (prim.GetName(), prim.GetPath().GetParentPath().name)
            if key not in want:
                continue
            found.add(key)
            if key[0] == "Shader":
                prim.GetAttribute("inputs:diffuseColor").Set(Gf.Vec3f(*want[key]))
            else:
                a = prim.GetAttribute("inputs:scale")
                a.Set(Gf.Vec4f(*want[key], a.Get()[3]))
    if set(want) - found:
        raise KeyError(f"appearance profile: materials not in the scene: {sorted(set(want) - found)}")


def set_joint_limits(env: ManagerBasedEnv, env_ids, limits: dict[str, tuple[float, float]], asset_name: str = "robot"):
    """Startup: widen USD joint limits (rad) to what the real robot reaches (the stock USD stops wrist_flex at
    95 deg and the gripper at 100 deg; the real arm goes to ~114 deg and ~118 deg in these units)."""
    robot = env.scene[asset_name]
    ids = [robot.joint_names.index(n) for n in limits]
    lim = torch.tensor([limits[n] for n in limits], device=env.device).unsqueeze(0).repeat(env.num_envs, 1, 1)
    robot.write_joint_position_limit_to_sim_index(limits=lim, joint_ids=ids)


_APPEARANCE_BASE: dict = {}


def randomize_appearance(
    env: ManagerBasedEnv,
    env_ids,
    light_scale: tuple[float, float] = (0.7, 1.3),
    color_jitter: float = 0.08,
    texture_jitter: float = 0.10,
    camera_gain: tuple[float, float] = (0.8, 1.2),
    camera_channel_jitter: float = 0.05,
):
    """Reset: domain randomisation of what the wrist camera sees, around the calibrated defaults.
    - dome and overhead light intensity x U(light_scale), independently;
    - plain-colour materials (objects, cups): each RGB channel x U(1 +- color_jitter);
    - photo-textured materials (mat, walls): texture scale per channel x U(1 +- texture_jitter);
    - camera exposure x U(camera_gain) and per-channel colour cast x U(1 +- camera_channel_jitter), applied by
      camera_rgb_with_cast. The real camera's exposure varies about +-30% between episodes."""
    from isaaclab.sim.utils.stage import get_current_stage
    from pxr import Gf

    ids = _as_env_ids(env, env_ids)
    stage = get_current_stage()
    rnd = lambda lo, hi, n=None: torch.empty(n if n else 1).uniform_(lo, hi).tolist()  # noqa: E731
    for i in ids.tolist():
        root = f"/World/envs/env_{i}"
        if root not in _APPEARANCE_BASE:  # remember the calibrated values once
            from pxr import Usd

            base = {}
            for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
                path = str(prim.GetPath())
                if "/Robot" in path:
                    continue
                if prim.HasAttribute("inputs:intensity") and prim.GetTypeName().endswith("Light"):
                    base[(path, "inputs:intensity")] = float(prim.GetAttribute("inputs:intensity").Get())
                elif prim.GetName() == "Shader" and prim.HasAttribute("inputs:diffuseColor"):
                    a = prim.GetAttribute("inputs:diffuseColor")
                    if a.Get() is not None and not a.HasAuthoredConnections():
                        base[(path, "inputs:diffuseColor")] = tuple(a.Get())
                elif prim.GetName() == "Texture" and prim.HasAttribute("inputs:scale"):
                    base[(path, "inputs:scale")] = tuple(prim.GetAttribute("inputs:scale").Get())
            _APPEARANCE_BASE[root] = base
        for (path, attr), v in _APPEARANCE_BASE[root].items():
            a = stage.GetPrimAtPath(path).GetAttribute(attr)
            if attr == "inputs:intensity":
                a.Set(v * rnd(*light_scale)[0])
            elif attr == "inputs:diffuseColor":
                j = rnd(1 - color_jitter, 1 + color_jitter, 3)
                a.Set(Gf.Vec3f(*[min(1.0, c * f) for c, f in zip(v, j)]))
            else:
                j = rnd(1 - texture_jitter, 1 + texture_jitter, 3)
                a.Set(Gf.Vec4f(*[c * f for c, f in zip(v[:3], j)], v[3]))
    if not hasattr(env, "wrist_camera_jitter"):
        env.wrist_camera_jitter = torch.ones(env.num_envs, 3, device=env.device)
    n = len(ids)
    exposure = torch.empty(n, 1, device=env.device).uniform_(*camera_gain)
    cast = torch.empty(n, 3, device=env.device).uniform_(1 - camera_channel_jitter, 1 + camera_channel_jitter)
    env.wrist_camera_jitter[ids] = exposure * cast
