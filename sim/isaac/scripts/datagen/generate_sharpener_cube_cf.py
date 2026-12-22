"""Counterfactually balanced scripted demonstrations in the corrected twin v6 (see tasks/so101_sharpener_cube/counterfactual.py).

Runs layout groups from a manifest written by sim/datagen/sample_groups.py. A group = one scene
(cube positions A/B, sharpener pose, the cups at their fixed nominal poses), one shared survey and one appearance
sample, executed as six episodes (red/yellow at A/B x red cube / yellow cube / sharpener). Within a group every episode
starts from the same reset: same object poses (only the cube identities swap), cups, lights, materials, camera
processing, real rest pose, and the same pre-decision commands (rest -> rise -> survey hold); the trajectories
diverge only after the survey. A failed episode is retried (same scene and survey, next pre-validated branch seed).

Each group is recorded into its own LeRobot shard (<out>/shards/<gid>), so an incomplete group never mixes into the
dataset: it is moved to <out>/rejected/<gid> and the slot's next alternate group is run instead. Diagnostics for
every attempt (episode records, joint/object trajectories, survey visibility and colour, wrist videos) go to
<out>/diagnostics/<gid>/.

Twin v6 = SO101_JOINTS v3, ACTUATOR v3, MAT v4, OBJECTS v2b, WRIST_CAMERA v3b, APPEARANCE v2 (validated as
independent/replay_corrected_v6_cove). As in the validated replays, joint commands go through the identified servo
model (servo_response v3); the recorded action is the command (the "leader"), the state the twin's joints.

    isaaclab -p scripts/datagen/generate_sharpener_cube_cf.py --manifest <out>/manifest/groups_manifest.json
        --out <out> --slots F00 E00 [--viz --overview --hold] [--worker w0]
Create <out>/STOP to finish the current group and exit.
"""
import argparse
import json
import os
import shutil
from fractions import Fraction
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True)
ap.add_argument("--out", required=True, help="run root (shards/, rejected/, diagnostics/)")
ap.add_argument("--slots", nargs="+", required=True)
ap.add_argument("--viz", action="store_true", help="Isaac window, real-time pace")
ap.add_argument("--speed", type=float, default=1.0)
ap.add_argument("--overview", action="store_true", help="also record a third-person workspace video")
ap.add_argument("--hold", action="store_true", help="(viz) keep the window open after the last group")
ap.add_argument("--max_branch_attempts", type=int, default=3)
ap.add_argument("--video_every", type=int, default=2, help="wrist diagnostic video: every n-th frame (0 = none)")
ap.add_argument("--worker", default="w0")
ap.add_argument("--twin", required=True, choices=["v6flat", "v6flat_v3c", "v6cove"],
                help="v6flat: twin v6 on the measured mat surface (SO101_MAT=v2, no wall rise); v6cove: with the 4.2 cm "
                     "visual mat cove (SO101_MAT=v4), superseded - the cove is not supported by the real frames")
ap.add_argument("--preview", action="store_true", help="(viz) show each slot's scene and shared survey; record nothing")
args = ap.parse_args()

TWINS = {"v6cove": dict(SO101_JOINTS="v3", SO101_ACTUATOR="v3", SO101_MAT="v4", SO101_OBJECTS="v2b", SO101_WRIST_CAMERA="v3b",
                        SO101_APPEARANCE="v2")}
TWINS["v6flat"] = dict(TWINS["v6cove"], SO101_MAT="v2")
TWINS["v6flat_v3c"] = dict(TWINS["v6flat"], SO101_WRIST_CAMERA="v3c")  # v6flat + continuous lens remap (v3 table tore)
TWIN = TWINS[args.twin]
os.environ.update(TWIN)  # before the task modules are imported

from isaaclab.app import AppLauncher  # noqa: E402

app = AppLauncher({"enable_cameras": True, **({"visualizer": ["kit"]} if args.viz else {"headless": True})}).app

import av  # noqa: E402
import gymnasium as gym  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
import isaaclab.utils.math as mu  # noqa: E402
import leisaac  # noqa: E402,F401
import leisaac.enhance.datasets.lerobot_dataset_handler as H  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.managers import DatasetExportMode, SceneEntityCfg, TerminationTermCfg  # noqa: E402
from isaaclab.managers import EventTermCfg as EventTerm  # noqa: E402
from isaaclab.sensors import TiledCameraCfg  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from leisaac.enhance.datasets.lerobot_dataset_handler import LeRobotDatasetCfg  # noqa: E402
from leisaac.enhance.managers.lerobot_recorder_manager import LeRobotRecorderManager  # noqa: E402
from leisaac.tasks.so101_sharpener_cube import counterfactual as cf  # noqa: E402
from leisaac.tasks.so101_sharpener_cube.joint_map import JOINT_LIMITS_RAD, JOINTS, real_to_sim, sim_to_real  # noqa: E402
from leisaac.tasks.so101_sharpener_cube.kinematics import ARM_LIMITS, TIP_OFFSET, SO101Kinematics  # noqa: E402
from leisaac.tasks.so101_sharpener_cube.mat_profile import lift as mat_lift  # noqa: E402
from leisaac.tasks.so101_sharpener_cube.mdp.events import apply_layout  # noqa: E402
from leisaac.tasks.so101_sharpener_cube.scripted import PlanError, ScriptedPickPlace  # noqa: E402
from leisaac.tasks.so101_sharpener_cube.servo_response import ServoResponse  # noqa: E402
from leisaac.tasks.so101_sharpener_cube.sharpener_cube_env_cfg import (  # noqa: E402
    REST_POSE_REAL, SCENE_USD_PATH, TASKS, WRIST_CAMERA)
from leisaac.utils.constant import ASSETS_ROOT  # noqa: E402

assert tuple(REST_POSE_REAL) == tuple(cf.REST_POSE_REAL)
TASK = "LeIsaac-SO101-SharpenerCube-v0"
FPS, PRE = 30, 5  # PRE: rest frames before the plan = the frames the LeRobot recorder skips after each reset
OBJECTS, CUPS = ("red_cube", "yellow_cube", "sharpener"), ("brown_cup", "red_cup")
if args.manifest.endswith(".jsonl"):  # the sampler's incremental file (groups_partial.jsonl), while it still runs
    from leisaac.tasks.so101_sharpener_cube.placement import CUPS_XY as _CUPS

    M = {"cups_nominal_xy": {k: list(v) for k, v in _CUPS.items()}, "groups": [json.loads(s) for s in open(args.manifest)]}
else:
    M = json.load(open(args.manifest))
CUPS_XY = {k: tuple(v) for k, v in M["cups_nominal_xy"].items()}
OUT = Path(args.out)
for d in ("shards", "rejected", "diagnostics", "logs"):
    (OUT / d).mkdir(parents=True, exist_ok=True)
(OUT / "logs" / f"worker_{args.worker}.pid").write_text(str(os.getpid()))
STOP = OUT / "STOP"
CUR = {"objects": None, "cups": CUPS_XY, "appearance": None, "applied": None, "cmd": np.zeros(6, np.float32)}


def log(msg):
    print(f"[cf {args.worker} {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --- reset events: the group's exact scene and appearance on every reset ---------------------------------------------
def cf_place(env, env_ids):
    apply_layout(env, env_ids, CUR["objects"], CUR["cups"])  # nominal cups: no jitter


_BASE: dict = {}


def cf_appearance(env, env_ids):
    """Deterministic per-group appearance around the v6 nominal (counterfactual.sample_appearance): both lights x
    their scales, plain-colour materials x per-channel factors and textures x per-channel scales from the group's
    material seed (same values on every reset), camera exposure x colour cast."""
    from isaaclab.sim.utils.stage import get_current_stage
    from pxr import Gf, Usd

    p, stage, root = CUR["appearance"], get_current_stage(), "/World/envs/env_0"
    if not _BASE:  # the calibrated v6 values (after the startup events), once
        for prim in Usd.PrimRange(stage.GetPrimAtPath(root)):
            path = str(prim.GetPath())
            if "/Robot" in path:
                continue
            if prim.HasAttribute("inputs:intensity") and prim.GetTypeName().endswith("Light"):
                _BASE[(path, "inputs:intensity")] = float(prim.GetAttribute("inputs:intensity").Get())
            elif prim.GetName() == "Shader" and prim.HasAttribute("inputs:diffuseColor"):
                a = prim.GetAttribute("inputs:diffuseColor")
                if a.Get() is not None and not a.HasAuthoredConnections():
                    _BASE[(path, "inputs:diffuseColor")] = tuple(a.Get())
            elif prim.GetName() == "Texture" and prim.HasAttribute("inputs:scale"):
                _BASE[(path, "inputs:scale")] = tuple(prim.GetAttribute("inputs:scale").Get())
        log(f"appearance base: {len(_BASE)} attributes: " + ", ".join(sorted({k[0].split('/')[-2] + ':' + k[1].split(':')[1] for k in _BASE})))
    rng = np.random.default_rng(p["material_seed"])
    applied = {"lights": {}, "materials": {}, "textures": {}}
    for (path, attr), v in sorted(_BASE.items()):
        a = stage.GetPrimAtPath(path).GetAttribute(attr)
        name = path.split("/")[-2] if attr != "inputs:intensity" else path.split("/")[-1]
        if attr == "inputs:intensity":
            s = p["ceiling_scale"] if "Ceiling" in path else p["dome_scale"]
            a.Set(v * s)
            applied["lights"][name] = round(s, 4)
        elif attr == "inputs:diffuseColor":
            j = rng.uniform(1 - p["color_jitter"], 1 + p["color_jitter"], 3)
            a.Set(Gf.Vec3f(*[min(1.0, c * f) for c, f in zip(v, j)]))
            applied["materials"][name] = [round(float(x), 4) for x in j]
        else:
            j = rng.uniform(1 - p["texture_jitter"], 1 + p["texture_jitter"], 3)
            a.Set(Gf.Vec4f(*[c * f for c, f in zip(v[:3], j)], v[3]))
            applied["textures"][name] = [round(float(x), 4) for x in j]
    gain = torch.tensor([p["exposure"] * c for c in p["cast"]], device=env.device, dtype=torch.float32)
    env.wrist_camera_jitter = gain.view(1, 3).repeat(env.num_envs, 1)
    CUR["applied"] = applied


def constant(value):
    return TerminationTermCfg(func=lambda env: torch.full((env.num_envs,), value, dtype=torch.bool, device=env.device))


cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
cfg.use_teleop_device("so101leader")  # absolute joint targets, recorded in real degrees
cfg.seed = 0
cfg.terminations.time_out = None
cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_SUCCEEDED_ONLY
real_success = cfg.terminations.success
cfg.terminations.success = constant(False)  # judged at the end of the planned motion
cfg.events.place_objects = EventTerm(func=cf_place, mode="reset")
cfg.events.appearance = EventTerm(func=cf_appearance, mode="reset")
EYE, TARGET = (-0.25, 0.32, 0.42), (0.28, -0.02, 0.0)  # third person behind/left of the robot: the whole workspace
cfg.viewer.eye, cfg.viewer.lookat = EYE, TARGET
if args.overview:
    q = mu.quat_from_matrix(mu.create_rotation_matrix_from_view(torch.tensor([EYE]), torch.tensor([TARGET]), up_axis="Z", device="cpu"))
    cfg.scene.overview = TiledCameraCfg(
        prim_path="{ENV_REGEX_NS}/overview_cam", offset=TiledCameraCfg.OffsetCfg(pos=EYE, rot=tuple(float(v) for v in q[0]), convention="opengl"),
        data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=14.0, horizontal_aperture=20.955, clipping_range=(0.01, 10.0)),
        width=960, height=720)
env = gym.make(TASK, cfg=cfg).unwrapped
import leisaac.enhance.managers.lerobot_recorder_manager as _RM  # noqa: E402

_features = _RM.build_feature_from_env


def build_features(env_, dataset_cfg):
    """Dataset features as in the real dataset: only the wrist video, at the policy-image size (640x480 after the
    lens remap; the camera sensor itself renders the wider 916x770 pinhole). The overview camera is diagnostics only."""
    f = {k: v for k, v in _features(env_, dataset_cfg).items() if not k.startswith("observation.images.") or k == "observation.images.wrist"}
    w = f["observation.images.wrist"]
    w["shape"] = [640, 480, 3]
    w["video_info"].update({"video.height": 640, "video.width": 480})
    return f


_RM.build_feature_from_env = build_features
del env.recorder_manager
_create = H.LeRobotDataset.create
H.LeRobotDataset.create = classmethod(lambda cls, **kw: _create(root=CUR["shard_root"], **kw))
_build = env.cfg.build_lerobot_frame


def build_frame(episode_data, dataset_cfg):
    frame = _build(episode_data, dataset_cfg)
    frame["action"] = CUR["cmd"].astype(np.float32).copy()  # the command (leader), real degrees
    return frame


env.cfg.build_lerobot_frame = build_frame
robot = env.scene["robot"]
GID = robot.body_names.index("gripper")
origin = env.scene.env_origins[0]
kin = SO101Kinematics(f"{ASSETS_ROOT}/robots/so101_follower.usd")
planner = cf.configure_planner(ScriptedPickPlace(kin, f"{ASSETS_ROOT}/scenes/so101_sharpener_cube/demo_stats.json"))
Q_REST = torch.tensor([real_to_sim(REST_POSE_REAL)], dtype=torch.float32, device=env.device)
REAL_ACT_MIN = np.array([-40.571, -1.495, -136.835, 12.132, -22.198, 0.0])  # real dataset meta/stats.json action min
REAL_ACT_MAX = np.array([36.703, 149.099, 0.747, 103.033, 35.824, 100.0])  # ... and max (real degrees)
LIMITS = np.array([JOINT_LIMITS_RAD.get(n, lim) for n, lim in zip(JOINTS[:5], ARM_LIMITS.tolist())])
log(f"twin {TWIN}; scene {SCENE_USD_PATH}; physics {env.cfg.sim.dt:.5f} s x {env.cfg.decimation} = "
    f"{1 / (env.cfg.sim.dt * env.cfg.decimation):.1f} Hz; cups {CUPS_XY}; slots {args.slots}")

# --- policy-image geometry: wide pinhole render -> lens remap -> 480x640 ---------------------------------------------
CAM = env.scene["wrist"]
_grid = np.load(WRIST_CAMERA["remap"])["grid"]  # (640, 480, 2), grid_sample coords into the render
RW, RH = WRIST_CAMERA["width"], WRIST_CAMERA["height"]
_us = np.round(((_grid[..., 0] + 1) * RW - 1) / 2).astype(int)
_vs = np.round(((_grid[..., 1] + 1) * RH - 1) / 2).astype(int)
INV = np.full((RH, RW), -1, np.int64)  # render pixel -> flat index of the policy-image pixel that samples it
_ok = (_us >= 0) & (_us < RW) & (_vs >= 0) & (_vs < RH)
INV[_vs[_ok], _us[_ok]] = np.arange(640 * 480).reshape(640, 480)[_ok]
for _ in range(3):  # fill the gaps between samples from 4-neighbours
    for dv, du in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        src = np.roll(INV, (dv, du), (0, 1))
        hole = INV < 0
        INV[hole] = src[hole]
CAM_OFF_POS = torch.tensor(WRIST_CAMERA["pos"], device=env.device)
CAM_OFF_R = mu.matrix_from_quat(torch.tensor([WRIST_CAMERA["rot"]], device=env.device))[0]  # xyzw (Isaac Lab 3)
SAMPLES = {n: cf.surface_samples(n) for n in OBJECTS + CUPS}


def survey_view(img, names=OBJECTS + CUPS):
    """Visibility and colour of each object in the policy image just rendered: camera-facing surface samples whose
    rendered depth matches (not occluded), mapped through the lens remap into the 480x640 image."""
    K = CAM.data.intrinsic_matrices[0].cpu().numpy()
    depth = CAM.data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy()
    Rg = mu.matrix_from_quat(robot.data.body_quat_w.torch[0, GID][None])[0]
    pg = robot.data.body_pos_w.torch[0, GID] - origin
    c = (pg + Rg @ CAM_OFF_POS).cpu().numpy()
    R = (Rg @ CAM_OFF_R).cpu().numpy()  # columns: camera x right, y up, z back (OpenGL)
    out = {}
    for n in names:
        pts, nrm = SAMPLES[n]
        Ro = mu.matrix_from_quat(env.scene[n].data.root_quat_w.torch[0][None])[0].cpu().numpy()
        po = (env.scene[n].data.root_pos_w.torch[0] - origin).cpu().numpy()
        pw, nw = pts @ Ro.T + po, nrm @ Ro.T
        front = ((c - pw) * nw).sum(1) > 0
        pc = (pw - c) @ R
        z = -pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            us, vs = K[0, 0] * pc[:, 0] / z + K[0, 2], -K[1, 1] * pc[:, 1] / z + K[1, 2]
        ui, vi = np.floor(us).astype(int), np.floor(vs).astype(int)
        inr = front & (z > 0) & (ui >= 0) & (ui < RW) & (vi >= 0) & (vi < RH)
        uic, vic = np.clip(ui, 0, RW - 1), np.clip(vi, 0, RH - 1)
        unocc = inr & (np.abs(depth[vic, uic] - z) < 0.008)
        f = np.where(inr, INV[vic, uic], -1)
        vf, uf = f // 480, f % 480
        inimg = (f >= 0) & (uf >= 3) & (uf <= 476) & (vf >= 3) & (vf <= 636)
        vis = unocc & inimg
        nf = max(int(front.sum()), 1)
        col = img[vf[vis], uf[vis]].astype(float).mean(0) if vis.any() else None
        out[n] = {"visible_frac": round(float(vis.sum() / nf), 3), "truncated_frac": round(float((front & ~inimg).sum() / nf), 3),
                  "occluded_frac": round(float((inr & inimg & ~unocc).sum() / nf), 3),
                  "centroid_uv": [round(float(uf[vis].mean()), 1), round(float(vf[vis].mean()), 1)] if vis.any() else None,
                  "rgb": None if col is None else [round(float(x), 1) for x in col],
                  "lab": None if col is None else [round(float(x), 2) for x in cf.srgb_to_lab(col[None])[0]],
                  "hsv": None if col is None else [round(float(x), 1) for x in cf.rgb_to_hsv_cv(col)]}
    return out


# --- GUI ------------------------------------------------------------------------------------------------------------
panel = label = None
if args.viz:
    import omni.ui as ui

    panel = ui.ByteImageProvider()
    _win = ui.Window("Wrist camera (policy image, 480x640)", width=520, height=780)
    with _win.frame:
        with ui.VStack():
            label = ui.Label("", height=60, word_wrap=True)
            ui.ImageWithProvider(panel, fill_policy=ui.IwpFillPolicy.IWP_PRESERVE_ASPECT_FIT)


def show(img):
    if panel is None:
        return
    rgba = torch.cat([img[..., :3], torch.full_like(img[..., :1], 255)], -1).contiguous().cpu().numpy()
    h, w = rgba.shape[:2]
    panel.set_data_array(rgba, [w, h]) if hasattr(panel, "set_data_array") else panel.set_bytes_data(rgba.flatten().tolist(), [w, h])


class Video:
    def __init__(self, path, fps):
        self.path, self.fps, self.c, self.s = path, fps, None, None

    def add(self, f):
        f = np.ascontiguousarray(f)
        if self.c is None:
            self.c = av.open(str(self.path), "w")
            self.s = self.c.add_stream("mpeg4", rate=Fraction(self.fps).limit_denominator(1000))
            self.s.height, self.s.width = f.shape[:2]
            self.s.pix_fmt, self.s.bit_rate = "yuv420p", 4_000_000
        self.c.mux(self.s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")))

    def close(self):
        if self.c is not None:
            self.c.mux(self.s.encode())
            self.c.close()


def set_success(value):
    env.termination_manager.set_term_cfg("success", constant(value))
    env.termination_manager.compute()


def pose(name):
    return (env.scene[name].data.root_pos_w.torch[0] - origin).cpu().numpy(), env.scene[name].data.root_quat_w.torch[0].cpu().numpy()


def run_episode(g, k, attempt, bseed, ref):
    arr, task = cf.EPISODES[k]
    text, obj, cup = TASKS[task]
    other = [o for o in OBJECTS if o != obj]
    objs = cf.objects_for(g, arr)
    CUR.update(objects=objs, appearance=g["appearance"])
    env.cfg.set_task(task)
    set_success(False)
    env.reset()
    robot.write_joint_position_to_sim(Q_REST)  # the real rest pose (the env default is clipped into the stock USD limits)
    robot.write_joint_velocity_to_sim(torch.zeros_like(Q_REST))
    q_rest = Q_REST[0].cpu().numpy().astype(float)
    x = objs[obj][0]
    plan = planner.plan(np.random.default_rng(bseed), q_rest, obj, objs[obj], cup, CUPS_XY[cup], shared_seed=g["survey_seed"],
                        obj_z=float(mat_lift(np.array([x]))[0]) + cf.HALF_HEIGHT[obj])
    q = np.concatenate([np.repeat(q_rest[None], PRE, 0), plan.q])
    ph = {n: (a + PRE, b + PRE) for n, (a, b) in plan.phases.items()}
    se = plan.info["shared_end"] + PRE
    prec = np.zeros(len(q), bool)
    prec[PRE:] = cf.precise_mask(plan)
    cmds = cf.servo_commands(q, se, prec)
    if ref["cmds"] is None:
        ref["cmds"], ref["q"] = cmds[: se + 1].copy(), q[: se + 1].copy()
    shared_identical = bool(q[: se + 1].shape == ref["q"].shape and np.array_equal(q[: se + 1], ref["q"])
                            and np.array_equal(cmds[: se + 1], ref["cmds"]))
    servo = ServoResponse(np.asarray(REST_POSE_REAL, float), version="v3")
    T = len(cmds)
    L = {k_: np.zeros(s) for k_, s in (("joint", (T, 6)), ("tip", (T, 3)), ("obj", (T, 3, 3)), ("objq", (T, 3, 4)),
                                         ("cup", (T, 2, 3)), ("cupq", (T, 2, 4)))}
    views = {}
    tag = f"{g['gid']}_ep{k + 1}_{arr}_t{task}_a{attempt}"
    ddir = OUT / "diagnostics" / g["gid"]
    vw = Video(ddir / f"{tag}_wrist.mp4", FPS / max(args.video_every, 1)) if args.video_every else None
    vo = Video(ddir / f"{tag}_overview.mp4", FPS / 2) if args.overview else None
    if label is not None:
        label.text = (f"Group {g['gid']} ({g['subset']}, {g['pair_type']})   episode {k + 1}/6   attempt {attempt + 1}\n"
                      f"{'ORIGINAL: red at A, yellow at B' if arr == 'original' else 'SWAPPED: yellow at A, red at B'}\n\"{text}\"")
    log(f"{tag}: \"{text}\" red@{'A' if arr == 'original' else 'B'} | {len(q) / FPS:.1f} s, shared until {(se - PRE) / FPS:.2f} s "
        f"(dataset frame {se - PRE}), shared identical {shared_identical}")
    t0, dt = time.time(), 1.0 / (FPS * args.speed)
    for i in range(T):
        ts = time.time()
        CUR["cmd"] = cmds[i]
        obs, *_ = env.step(torch.tensor(real_to_sim(servo(cmds[i])), dtype=torch.float32, device=env.device)[None])
        L["joint"][i] = robot.data.joint_pos.torch[0].cpu().numpy()
        gp, gq = robot.data.body_pos_w.torch[0, GID], robot.data.body_quat_w.torch[0, GID]
        L["tip"][i] = (gp + mu.quat_apply(gq[None], torch.tensor([TIP_OFFSET], dtype=torch.float32, device=env.device))[0] - origin).cpu().numpy()
        for j, n in enumerate(OBJECTS):
            L["obj"][i, j], L["objq"][i, j] = pose(n)
        for j, n in enumerate(CUPS):
            L["cup"][i, j], L["cupq"][i, j] = pose(n)
        img = obs["policy"]["wrist"][0]
        if i in (ph["survey"][0], se):  # post-step obs of step i = the state after command i
            views["hold_start" if i == ph["survey"][0] else "hold_end"] = survey_view(img.cpu().numpy())
        show(img)
        if vw is not None and i % args.video_every == 0:
            vw.add(img.cpu().numpy())
        if vo is not None and i % 2 == 0:
            vo.add(env.scene["overview"].data.output["rgb"][0, ..., :3].cpu().numpy())
        if args.viz:
            if not app.is_running():
                raise KeyboardInterrupt
            time.sleep(max(0.0, dt - (time.time() - ts)))
    for v in (vw, vo):
        if v is not None:
            v.close()
    # --- acceptance ---------------------------------------------------------------------------------------------
    ti, oi = OBJECTS.index(obj), [OBJECTS.index(o) for o in other]
    z0 = L["obj"][PRE, ti, 2]
    c0 = ph["close"][0]
    d_close = {n: float(np.linalg.norm(L["obj"][c0, OBJECTS.index(n), :2] - L["tip"][c0, :2])) for n in OBJECTS}
    lift_end, tr = ph["lift"][1], ph["transport"]
    lifted = float(L["obj"][lift_end, ti, 2] - z0)
    carried = L["obj"][tr[0]:tr[1] + 1, ti]
    carry_gap = float(np.linalg.norm(carried - L["tip"][tr[0]:tr[1] + 1], axis=1).max())
    min_carry_z = float((carried[:, 2] - z0).min())
    params = dict(real_success.params, object_cfg=SceneEntityCfg(obj), container_cfg=SceneEntityCfg(cup))
    wrong = dict(real_success.params, object_cfg=SceneEntityCfg(obj), container_cfg=SceneEntityCfg([c for c in CUPS if c != cup][0]))
    for pp in (params, wrong):
        for cc in (pp["object_cfg"], pp["container_cfg"]):
            cc.resolve(env.scene)
    in_cup = bool(real_success.func(env, **params)[0])
    in_wrong = bool(real_success.func(env, **wrong)[0])
    rest_err = float(np.abs(L["joint"][-1, :5] - q_rest[:5]).max())
    disp = {OBJECTS[j]: float(np.linalg.norm(L["obj"][PRE:, j, :2] - L["obj"][PRE, j, :2], axis=1).max()) for j in oi}
    dz = {OBJECTS[j]: float(np.abs(L["obj"][PRE:, j, 2] - L["obj"][PRE, j, 2]).max()) for j in oi}
    cup_disp = float(np.linalg.norm(L["cup"][PRE:] - L["cup"][PRE], axis=2).max())
    cup_rot = float(np.degrees(2 * np.arccos(np.clip(np.abs((L["cupq"][PRE:] * L["cupq"][PRE]).sum(-1)), 0, 1))).max())
    jl = L["joint"][PRE:, :5]
    limit_violation = float(max((LIMITS[:, 0] - jl).max(), (jl - LIMITS[:, 1]).max(), 0.0))
    nearest = min(d_close, key=d_close.get)
    checks = {
        "approached_target": nearest == obj and d_close[obj] < 0.03,
        "grasped_lifted_target": lifted > 0.03,
        "carried_without_drop": min_carry_z > 0.02 and carry_gap < 0.05,
        "placed_in_correct_cup": in_cup and not in_wrong,
        "returned_to_rest": rest_err < 0.1,
        "no_collision_other_objects": all(v < 0.01 for v in disp.values()) and all(v < 0.008 for v in dz.values()),
        "cups_unmoved": cup_disp < 0.003 and cup_rot < 1.0,
        "within_joint_limits": limit_violation < 0.01,
        # familiar workspace: arm commands inside the real demonstrations' action range +-5 deg (real dataset stats);
        # expanded layouts reach beyond the human workspace by design and are bounded by the joint limits only
        "within_real_action_range": g["subset"] != "familiar" or bool(
            np.all(cmds[:, :5] >= REAL_ACT_MIN[:5] - 5.0) and np.all(cmds[:, :5] <= REAL_ACT_MAX[:5] + 5.0)),
        "shared_phase_identical": shared_identical,
        # >= 80 % of each object's camera-facing surface visible (unoccluded, inside the image; truncated parts count as
        # not visible) at the start and end of the shared survey hold: the sampler's pre-registered threshold (VIS_FRAC)
        "survey_all_visible": all(views.get(s, {}).get(n, {}).get("visible_frac", 0) >= 0.8
                                  for s in ("hold_start", "hold_end") for n in OBJECTS),
    }
    accepted = all(checks.values())
    set_success(accepted)
    env.recorder_manager.record_pre_reset([0])
    env.recorder_manager.export_episodes([0])
    D = T - PRE  # dataset frames
    rec = {
        "twin": args.twin, "twin_env": TWIN, "scene_usd": SCENE_USD_PATH,
        "gid": g["gid"], "slot": g["slot"], "subset": g["subset"], "pair_type": g["pair_type"], "cells": g.get("cells"),
        "episode_in_group": k + 1, "arrangement": arr, "red_at": "A" if arr == "original" else "B", "task_index": task,
        "instruction": text, "target": obj, "cup": cup, "attempt": attempt, "branch_seed": bseed, "survey_seed": g["survey_seed"],
        "survey_trajectory_id": f"{g['gid']}-s{g['survey_seed']}", "accepted": accepted,
        "rejection_reasons": [c for c, v in checks.items() if not v], "checks": checks,
        "n_frames": D, "phases_frames": {n: [a - PRE, b - PRE] for n, (a, b) in ph.items()},
        "phases_s": {n: [round((a - PRE) / FPS, 3), round((b - PRE) / FPS, 3)] for n, (a, b) in ph.items()},
        "shared_end_frame": se - PRE, "layout_xyyaw": {n: list(v) for n, v in objs.items()},
        "object_poses_initial": {n: {"pos": L["obj"][PRE, j].round(5).tolist(), "quat_xyzw": L["objq"][PRE, j].round(5).tolist()} for j, n in enumerate(OBJECTS)},
        "cup_poses_initial": {n: {"pos": L["cup"][PRE, j].round(5).tolist(), "quat_xyzw": L["cupq"][PRE, j].round(5).tolist()} for j, n in enumerate(CUPS)},
        "cup_poses_final": {n: {"pos": L["cup"][-1, j].round(5).tolist(), "quat_xyzw": L["cupq"][-1, j].round(5).tolist()} for j, n in enumerate(CUPS)},
        "initial_state_real_deg": sim_to_real(L["joint"][PRE - 1]).round(3).tolist(),
        "appearance": g["appearance"], "appearance_applied": CUR["applied"], "survey_view": views,
        "outcome": {"lift_cm": round(lifted * 100, 2), "min_carry_height_cm": round(min_carry_z * 100, 2),
                    "carry_gap_cm": round(carry_gap * 100, 2), "in_cup": in_cup, "in_wrong_cup": in_wrong,
                    "final_xy": L["obj"][-1, ti, :2].round(4).tolist(), "tip_to_objects_at_close_cm": {n: round(v * 100, 2) for n, v in d_close.items()},
                    "rest_err_rad": round(rest_err, 4), "other_disp_cm": {n: round(v * 100, 2) for n, v in disp.items()},
                    "cup_disp_mm": round(cup_disp * 1000, 2), "cup_rot_deg": round(cup_rot, 3), "joint_limit_excess_rad": round(limit_violation, 4)},
        "plan": {k_: v for k_, v in plan.info.items()}, "wall_s": round(time.time() - t0, 1),
    }
    np.savez_compressed(ddir / f"{tag}.npz", cmds_real=cmds.astype(np.float32), plan_sim=q.astype(np.float32),
                        joint_sim=L["joint"].astype(np.float32), tip=L["tip"].astype(np.float32), obj=L["obj"].astype(np.float32),
                        objq=L["objq"].astype(np.float32), cup=L["cup"].astype(np.float32), cupq=L["cupq"].astype(np.float32),
                        pre=PRE, objects=np.array(OBJECTS), cups=np.array(CUPS))
    log(f"{tag}: {'ACCEPTED' if accepted else 'rejected ' + str(rec['rejection_reasons'])} | lift {lifted * 100:.1f} cm, "
        f"in cup {in_cup}, others moved {max(disp.values()) * 100:.1f} cm, cups {cup_disp * 1000:.1f} mm, "
        f"survey vis {min(views.get(s, {}).get(n, {}).get('visible_frac', 0) for s in ('hold_start', 'hold_end') for n in OBJECTS):.2f} | {rec['wall_s']:.0f}s wall")
    return rec


class _NoRecorder:
    active_terms = []

    def __getattr__(self, name):
        return lambda *a, **k: {}


def preview_group(g):
    """GUI only: the group's scene (original arrangement) and the shared rest -> rise -> survey motion; no recording."""
    env.recorder_manager = _NoRecorder()
    CUR.update(objects=cf.objects_for(g, "original"), appearance=g["appearance"])
    set_success(False)
    env.reset()
    robot.write_joint_position_to_sim(Q_REST)
    robot.write_joint_velocity_to_sim(torch.zeros_like(Q_REST))
    q_rest = Q_REST[0].cpu().numpy().astype(float)
    text, obj, cup = TASKS[0]
    objs = CUR["objects"]
    plan = planner.plan(np.random.default_rng(g["branch_seeds"][0][0]), q_rest, obj, objs[obj], cup, CUPS_XY[cup],
                        shared_seed=g["survey_seed"], obj_z=float(mat_lift(np.array([objs[obj][0]]))[0]) + cf.HALF_HEIGHT[obj])
    q = np.concatenate([np.repeat(q_rest[None], PRE, 0), plan.q])
    se = plan.info["shared_end"] + PRE
    cmds = cf.servo_commands(q, se)[: se + 1]
    servo = ServoResponse(np.asarray(REST_POSE_REAL, float), version="v3")
    if label is not None:
        label.text = f"PREVIEW twin {args.twin} - group {g['gid']} ({g['subset']}): shared survey, nothing recorded"
    log(f"preview {g['gid']}: {len(cmds)} frames of shared motion")
    for _ in range(2):
        for i in range(len(cmds)):
            ts = time.time()
            obs, *_ = env.step(torch.tensor(real_to_sim(servo(cmds[i])), dtype=torch.float32, device=env.device)[None])
            show(obs["policy"]["wrist"][0])
            if not app.is_running():
                raise KeyboardInterrupt
            time.sleep(max(0.0, 1.0 / FPS - (time.time() - ts)))
        for _ in range(60):  # hold the survey pose 2 s
            obs, *_ = env.step(torch.tensor(real_to_sim(servo(cmds[-1])), dtype=torch.float32, device=env.device)[None])
            show(obs["policy"]["wrist"][0])


def run_group(g):
    gid = g["gid"]
    shard, ddir = OUT / "shards" / gid, OUT / "diagnostics" / gid
    if shard.exists():  # left over from an interrupted run: never reuse
        shutil.move(str(shard), str(OUT / "rejected" / f"{gid}_unfinished_{int(time.time())}"))
    if (ddir / "episodes.jsonl").exists():  # attempts of an interrupted run: kept, but not mixed with this run's records
        shutil.move(str(ddir / "episodes.jsonl"), str(ddir / f"episodes_unfinished_{int(time.time())}.jsonl"))
    ddir.mkdir(parents=True, exist_ok=True)
    (ddir / "group.json").write_text(json.dumps(g, indent=1))
    CUR["shard_root"] = str(shard)
    env.recorder_manager = LeRobotRecorderManager(cfg.recorders, LeRobotDatasetCfg(repo_id=f"local/so101_cf_{args.twin}_{gid}", fps=FPS), env)
    ref, recs, complete, tg = {"cmds": None, "q": None}, [], True, time.time()
    log(f"===== group {gid} ({g['subset']}, cells {g.get('cells')}, {g['pair_type']}, cube distance {g['cube_distance'] * 100:.1f} cm) "
        f"A {np.round(g['pos_A'], 3).tolist()} B {np.round(g['pos_B'], 3).tolist()} sharpener {np.round(g['sharpener'], 3).tolist()} "
        f"light x{g['appearance']['light_scale']:.2f} exposure x{g['appearance']['exposure']:.2f}")
    with open(ddir / "episodes.jsonl", "a") as fh:
        for k in range(6):
            ok = False
            for attempt, bseed in enumerate(g["branch_seeds"][k][: args.max_branch_attempts]):
                try:
                    rec = run_episode(g, k, attempt, bseed, ref)
                except PlanError as e:
                    rec = {"gid": gid, "episode_in_group": k + 1, "attempt": attempt, "accepted": False, "rejection_reasons": [f"plan: {e}"]}
                    log(f"{gid} ep{k + 1} attempt {attempt}: plan failed ({e})")
                rec["shard_episode_index"] = len([r for r in recs if r.get("accepted")]) if rec.get("accepted") else None
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                recs.append(rec)
                if rec.get("accepted"):
                    ok = True
                    break
            if not ok:
                complete = False
                log(f"{gid}: episode {k + 1} failed {args.max_branch_attempts} attempts -> group incomplete")
                break
    env.recorder_manager.finalize()
    summary = {"twin": args.twin, "gid": gid, "slot": g["slot"], "complete": complete, "attempts": len(recs),
               "accepted": sum(bool(r.get("accepted")) for r in recs), "wall_min": round((time.time() - tg) / 60, 1)}
    if complete:
        acc = [r for r in recs if r.get("accepted")]
        cupi = np.array([[r["cup_poses_initial"][c]["pos"] + r["cup_poses_initial"][c]["quat_xyzw"] for c in CUPS] for r in acc])
        summary["cup_pose_spread"] = float(np.abs(cupi - cupi[0]).max())
        (ddir / "group_done.json").write_text(json.dumps(summary, indent=1))
    else:
        shutil.move(str(shard), str(OUT / "rejected" / gid))
    log(f"===== group {gid}: {'COMPLETE' if complete else 'INCOMPLETE (shard moved to rejected/)'} - {summary['accepted']} accepted "
        f"of {summary['attempts']} attempts, {summary['wall_min']} min")
    return complete


try:
    for slot in args.slots:
        if STOP.exists():
            log("STOP file found: exiting before slot " + slot)
            break
        alts = sorted((g for g in M["groups"] if g["slot"] == slot and g["status"] == "ok"), key=lambda g: g["alt"])
        done = None
        for g in alts:
            if (OUT / "diagnostics" / g["gid"] / "group_done.json").exists():
                done = g["gid"]
                log(f"slot {slot}: {g['gid']} already complete")
                break
            if (OUT / "rejected" / g["gid"]).exists():
                continue
            if args.preview:
                preview_group(g)
                done = g["gid"]
                break
            if run_group(g):
                done = g["gid"]
                break
        log(f"slot {slot}: {'filled by ' + done if done else 'FAILED - every alternate group incomplete'}")
        with open(OUT / "logs" / "slots.jsonl", "a") as fh:
            fh.write(json.dumps({"slot": slot, "gid": done, "worker": args.worker, "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    if args.viz and args.hold:
        log("done; holding the last scene. Close the Isaac window to exit.")
        while app.is_running():
            app.update()
            time.sleep(0.05)
except KeyboardInterrupt:
    log("interrupted")
log("exit")
os._exit(0)
