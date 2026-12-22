"""Phase 1 closed-loop evaluation on reconstructed real episodes (evaluation_manifest.json).

For each manifest episode: the reconstructed layout (target, distractors, cups), the recorded initial joints, the
recorded instruction, a fixed noise seed per episode (policy_server reset seed), no domain randomisation.
The policy runs in WSL (policy_server.py) exactly as in eval_sharpener_cube.py: real-degree state, the wrist
observation, full action chunks at 30 Hz.

Raw per-step logs are written; all metrics are computed offline from them (validation/metrics.py), so every
number in the report traces back to a log file:
  <out>/logs/<id>.npz : t, state (real deg), action (real deg), tip (env frame), objects pos/quat, cups pos,
                        success term
  <out>/videos/<id>.mp4 : wrist observation at 10 fps
  <out>/episodes.jsonl : one line per episode (id, seed, success term, timing)
Runs until --max_seconds, or --after_success seconds after the success term first fires (to observe the return).

    isaaclab -p scripts/evaluation/eval_manifest_sharpener_cube.py --manifest <json> --policy <id> --out <dir>
        [--ids ep003 ...] [--limit N] [--max_seconds 45] [--after_success 8]
Set SO101_WRIST_CAMERA=v1|v2 to choose the wrist camera, SO101_ACTUATOR=v1|v2 the servo response model.
"""
import argparse
import json
import os
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", required=True)
parser.add_argument("--policy", default="shilpitha-03/smolvla_sharpener_cube")
parser.add_argument("--ids", nargs="*", default=None)
parser.add_argument("--limit", type=int, default=None)
parser.add_argument("--max_seconds", type=float, default=45.0)
parser.add_argument("--after_success", type=float, default=8.0)
parser.add_argument("--server", default="localhost:5555")
parser.add_argument("--out", required=True)
parser.add_argument("--video_every", type=int, default=3, help="record every Nth step (30/N fps); 0 = no video")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(vars(args)).app

from multiprocessing.connection import Client  # noqa: E402

import gymnasium as gym  # noqa: E402
import leisaac  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402
from isaaclab.managers import TerminationTermCfg  # noqa: E402
from leisaac.tasks.so101_sharpener_cube import sharpener_cube_env_cfg as C  # noqa: E402
from leisaac.tasks.so101_sharpener_cube.joint_map import real_to_sim, sim_to_real  # noqa: E402
from leisaac.tasks.so101_sharpener_cube.mdp.events import apply_layout
from leisaac.tasks.so101_sharpener_cube.servo_response import ACTUATOR_VERSION, ServoResponse  # noqa: E402

TASK = "LeIsaac-SO101-SharpenerCube-v0"
NEVER = TerminationTermCfg(func=lambda env: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
FPS = 30
TIP_OFFSET = (0.012, -0.0002, -0.0981)
OBJECTS = ("red_cube", "yellow_cube", "sharpener")
CUPS = ("brown_cup", "red_cup")
PARK = {"red_cube": (0.05, -0.40, 0.0), "yellow_cube": (0.10, -0.40, 0.0), "sharpener": (0.0, -0.40, 0.0)}

man = json.loads(Path(args.manifest).read_text())
eps = [e for e in man["episodes"] if args.ids is None or e["id"] in args.ids][: args.limit]
out = Path(args.out)
(out / "logs").mkdir(parents=True, exist_ok=True)
(out / "videos").mkdir(exist_ok=True)


def write_video(path, frames, fps):
    import av

    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.height, stream.width = frames[0].shape[:2]
        stream.pix_fmt, stream.bit_rate = "yuv420p", 1_500_000
        for f in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f), format="rgb24")))
        container.mux(stream.encode())


host, port = args.server.split(":")
conn = Client((host, int(port)), authkey=b"so101-sim")


def call(req):
    conn.send(req)
    rep = conn.recv()
    if "error" in rep:
        raise RuntimeError(f"policy server: {rep['error']}")
    return rep


loaded = call({"cmd": "load", "policy": args.policy})
print("[eval] policy:", loaded, "camera", C.WRIST_CAMERA_VERSION, flush=True)

cfg = parse_env_cfg(TASK, device="cuda:0", num_envs=1)
cfg.use_teleop_device("so101leader")
cfg.terminations.time_out = None
cfg.events.place_objects = None
cfg.events.appearance = None  # no domain randomisation in Phase 1
cfg.recorders = None
env = gym.make(TASK, cfg=cfg).unwrapped
robot = env.scene["robot"]
gripper_id = robot.body_names.index("gripper")
tip_offset = torch.tensor([TIP_OFFSET], device=env.device)
origin = env.scene.env_origins[0]
(out / "run_config.json").write_text(json.dumps({
    "policy": args.policy, "server_reply": loaded, "camera_version": C.WRIST_CAMERA_VERSION, "actuator_version": ACTUATOR_VERSION, "camera": C.WRIST_CAMERA,
    "manifest": args.manifest, "max_seconds": args.max_seconds, "after_success": args.after_success,
    "domain_randomisation": False, "fps": FPS, "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))

done = set()
if (out / "episodes.jsonl").exists():
    done = {json.loads(l)["id"] for l in (out / "episodes.jsonl").read_text().splitlines() if l.strip()}
for e in eps:
    if e["id"] in done:
        continue
    task = e["task_index"]
    env.cfg.set_task(task)
    term = env.cfg.terminations.success
    for c in (term.params["object_cfg"], term.params["container_cfg"]):
        c.resolve(env.scene)
    # the success check is evaluated here every step; the env's own termination is kept False so that a success
    # does not auto-reset the scene (the return to rest after placing is part of the evaluation)
    env.termination_manager.set_term_cfg("success", NEVER)
    env.termination_manager.compute()
    env.reset()
    lay = dict(PARK)
    lay.update({k: tuple(v) for k, v in e["layout"]["objects"].items()})
    apply_layout(env, [0], lay, {k: tuple(v) for k, v in e["layout"]["cups"].items()})
    q0 = torch.tensor([e["initial_joints_sim_rad"]], dtype=torch.float32, device=env.device)
    for _ in range(10):  # recorded start pose; objects settle
        robot.write_joint_position_to_sim(q0); robot.write_joint_velocity_to_sim(torch.zeros_like(q0))
        obs, *_ = env.step(q0)
    call({"cmd": "reset", "seed": int(e["seed"])})
    servo = ServoResponse(sim_to_real(q0[0].cpu().numpy()))
    L = {k: [] for k in ("state", "action", "tip", "obj_pos", "obj_quat", "cup_pos", "success")}
    frames, steps, t_success, t0 = [], 0, None, time.time()
    max_steps = int(args.max_seconds * FPS)
    while steps < max_steps and (t_success is None or steps < t_success + args.after_success * FPS):
        state = sim_to_real(robot.data.joint_pos.torch[0].cpu().numpy())
        wrist = obs["policy"]["wrist"][0].cpu().numpy()
        chunk = call({"cmd": "act", "state": state, "wrist": wrist, "task": e["instruction"]})["actions"]
        for a in chunk:
            state = sim_to_real(robot.data.joint_pos.torch[0].cpu().numpy())
            tgt = torch.tensor(real_to_sim(servo(a)), dtype=torch.float32, device=env.device)[None]
            obs, *_ = env.step(tgt)
            terminated = term.func(env, **term.params)
            g_pos = robot.data.body_pos_w.torch[0, gripper_id]
            g_quat = robot.data.body_quat_w.torch[0, gripper_id]
            tip = g_pos + quat_apply(g_quat[None], tip_offset)[0] - origin
            L["state"].append(state); L["action"].append(np.asarray(a, np.float32))
            L["tip"].append(tip.cpu().numpy())
            L["obj_pos"].append(np.stack([(env.scene[o].data.root_pos_w.torch[0] - origin).cpu().numpy() for o in OBJECTS]))
            L["obj_quat"].append(np.stack([env.scene[o].data.root_quat_w.torch[0].cpu().numpy() for o in OBJECTS]))
            L["cup_pos"].append(np.stack([(env.scene[c].data.root_pos_w.torch[0] - origin).cpu().numpy() for c in CUPS]))
            ok = bool(terminated[0])
            L["success"].append(ok)
            if ok and t_success is None:
                t_success = steps
            if args.video_every and steps % args.video_every == 0:
                frames.append(obs["policy"]["wrist"][0].cpu().numpy())
            steps += 1
            if steps >= max_steps or (t_success is not None and steps >= t_success + args.after_success * FPS):
                break
    np.savez_compressed(out / "logs" / f"{e['id']}.npz", **{k: np.asarray(v) for k, v in L.items()},
                        objects=np.array(OBJECTS), cups=np.array(CUPS), fps=FPS)
    if frames:
        write_video(out / "videos" / f"{e['id']}.mp4", frames, FPS // args.video_every)
    rec = {"id": e["id"], "episode": e["episode"], "task_index": task, "seed": e["seed"],
           "success_term_ever": t_success is not None,
           "success_term_s": None if t_success is None else round(t_success / FPS, 2),
           "sim_seconds": round(steps / FPS, 1), "wall_seconds": round(time.time() - t0, 1)}
    with open(out / "episodes.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[eval] {e['id']} task {task}: success_term={rec['success_term_ever']} at {rec['success_term_s']} s, "
          f"{rec['sim_seconds']} s sim, {rec['wall_seconds']} s wall", flush=True)
conn.close()
print("[eval] done", flush=True)
os._exit(0)
