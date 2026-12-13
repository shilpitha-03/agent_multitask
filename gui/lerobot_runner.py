"""LeRobotRunner: a LeRobot policy (XVLA, SmolVLA, ...) on the SO-101 follower, for the GUI's policy page.

REFERENCE IMPLEMENTATION, NOT YET RUN ON THE ROBOT. It follows lerobot-rollout's sync inference
(src/lerobot/rollout/context.py and rollout/inference/sync.py): load the policy class from the
checkpoint's config, the checkpoint's pre/post processors, then per step
get_observation -> build_dataset_frame -> prepare_observation_for_inference -> preprocessor ->
select_action -> postprocessor -> send_action.

Check on the machine that runs it (docs/GUI_POLICIES.md):
- the camera names in policies.yaml match the policy's image features (printed after loading), or
  set `rename_map`;
- the policy's state / action are the six SO-101 joints in degrees (use_degrees=True, as recorded);
- the checkpoint loads on the chosen `device`.

Safety, as in the rest of this repo:
- connect() attaches like skills/arm.py: if every servo already has torque on, nothing is reconfigured
  (the arm does not sag). Otherwise LeRobot's configure() runs (torque is briefly OFF: support the arm)
  and torque comes back on where the arm is.
- hold() freezes the arm at its present position, torque on. disconnect() leaves torque on.
- spec["dry_run"] (run_gui.py --dry-run): joints and cameras are read and the policy runs, but nothing is
  ever written to the servos (no configure, no torque change, no action, no hold).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .policy_runner import PolicyRunner


class LeRobotRunner(PolicyRunner):
    def __init__(self, spec: dict):
        super().__init__(spec)
        self.robot = None
        self.policy = None
        self.features: dict = {}
        self.action_names: list[str] = []
        self.dry_run = bool(spec.get("dry_run"))
        self.n = 0
        self._kin = None                                  # forward kinematics, for go_home

    # ------------------------------------------------------------------ robot
    def connect(self) -> str:
        from lerobot.cameras.opencv import OpenCVCameraConfig
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        from lerobot.utils.feature_utils import hw_to_dataset_features

        r = self.spec.get("robot") or {}
        if not r.get("port"):
            raise RuntimeError("no robot port (policies.yaml robot.port, or config.yaml robot.port)")
        cams = {}
        for name, c in (self.spec.get("cameras") or {}).items():
            dev = c.get("device")
            dev = int(dev) if isinstance(dev, int) or (isinstance(dev, str) and dev.isdigit()) else dev
            rot = int(c.get("rotation") or 0)          # policies.yaml: width / height = the RAW capture size;
            w, h = c.get("width"), c.get("height")     # LeRobot's are the rotated frame's, so swap for +-90
            if rot in (90, -90):
                w, h = h, w
            cams[name] = OpenCVCameraConfig(index_or_path=dev, width=w, height=h, fps=c.get("fps"), rotation=rot)
        kw = {"calibration_dir": Path(r["calibration_dir"]).expanduser()} if r.get("calibration_dir") else {}   # LeRobot needs a Path
        self.robot = SO101Follower(SO101FollowerConfig(
            port=r["port"], id=r.get("id"), cameras=cams, use_degrees=True, disable_torque_on_disconnect=False,
            max_relative_target=r.get("max_relative_target"), **kw))
        bus = self.robot.bus
        bus.connect()                                    # open + ping (reads only)
        try:
            torque = bus.sync_read("Torque_Enable", normalize=False)
            if self.dry_run:
                how = "DRY RUN: joints and cameras are read, nothing is written to the servos"
            elif all(int(v) == 1 for v in torque.values()):
                how = "torque was on: attached without reconfiguring (no sag)"
            else:
                orig = bus.configure_motors

                def configure_then_freeze():
                    orig()
                    bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))
                bus.configure_motors = configure_then_freeze
                try:
                    self.robot.configure()               # torque briefly off, back on where the arm is
                finally:
                    bus.configure_motors = orig
                how = "torque was off: configured, then torque on where the arm is"
            for cam in self.robot.cameras.values():
                cam.connect()
        except Exception:
            self._close_quietly()
            raise
        self.features = {**hw_to_dataset_features(self.robot.observation_features, "observation"),
                         **hw_to_dataset_features(self.robot.action_features, "action")}
        self.action_names = list(self.features["action"]["names"])
        return f"robot {r.get('id')} on {r['port']}: {how}; cameras: {', '.join(cams) or 'none'}"

    def observe(self) -> dict:
        obs = self.robot.get_observation()               # reads joints + cameras, sends nothing
        return {name: obs[name] for name in self.robot.cameras if name in obs}

    def hold(self) -> None:
        if self.robot is None or self.dry_run:
            return
        bus = self.robot.bus
        bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))   # stop where it is, torque on

    can_go_home = True

    def go_home(self, stop, log) -> str:
        """Slowly to poses.yaml's `rest` (the agent's go_rest pose), gripper unchanged. Dry run: plan only."""
        import yaml

        from gui.policy_runner import plan_home
        from skills.geometry import load_kinematics
        from skills.settings import load_config

        if self.robot is None:
            raise RuntimeError("not connected")
        cfg = load_config()
        poses = yaml.safe_load(Path(cfg["poses_file"]).read_text()) or {}
        if "rest" not in poses:
            raise RuntimeError(f"no 'rest' pose in {cfg['poses_file']} (record it with tools/pose_arm.py --save rest)")
        if self._kin is None:
            self._kin = load_kinematics(cfg)
        kin, table_mm = self._kin, float((cfg.get("workspace") or {}).get("table_z_mm", 0.0))
        names = list(self.robot.bus.motors)                       # shoulder_pan ... gripper
        pos = self.robot.bus.sync_read("Present_Position")        # degrees (use_degrees=True), gripper 0..100
        q_now = np.array([float(pos[n]) for n in names])
        def xyz(q5):                                              # gripper point, mm, z above the table
            p = kin.fk(np.asarray(q5, float))[:3, 3] * 1000.0
            return p[0], p[1], p[2] - table_mm
        via = [(n, poses[n]["joints_deg"]) for n in ("scene",) if n in poses]
        path, how = plan_home(q_now, poses["rest"]["joints_deg"], xyz, self.fps, via=via)
        log(f"go to rest: {how}")
        if self.dry_run:
            return f"DRY RUN: would move to rest ({how}); nothing sent"
        period = 1.0 / max(self.fps, 1e-3)
        for q in path:
            if stop.is_set():
                return "stopped on the way to rest: the arm holds where it is"
            t = time.perf_counter()
            self.robot.send_action({f"{n}.pos": float(v) for n, v in zip(names, q)})
            stop.wait(max(0.0, period - (time.perf_counter() - t)))
        return "at the rest pose"

    def disconnect(self) -> None:
        if self.robot is not None:
            try:
                self.robot.disconnect()                  # disable_torque_on_disconnect=False: keeps holding
            except Exception:                            # noqa: BLE001
                self._close_quietly()
        self.robot = None

    def _close_quietly(self):
        for cam in getattr(self.robot, "cameras", {}).values():
            try:
                cam.disconnect()
            except Exception:                            # noqa: BLE001
                pass
        try:
            self.robot.bus.port_handler.closePort()
        except Exception:                                # noqa: BLE001
            pass

    # ------------------------------------------------------------------ policy
    def load(self) -> str:
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        path = str(self.spec["checkpoint"])
        device = self.spec.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        pcfg = PreTrainedConfig.from_pretrained(path)
        pcfg.pretrained_path = path
        pcfg.device = device
        self.policy = get_policy_class(pcfg.type).from_pretrained(path, config=pcfg)
        self.policy.to(device)
        self.policy.eval()
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=pcfg, pretrained_path=path,
            preprocessor_overrides={"device_processor": {"device": device},
                                    "rename_observations_processor": {"rename_map": self.spec.get("rename_map") or {}}})
        try:                                             # relative-action policies (as lerobot-rollout does)
            from lerobot.processor.relative_action_processor import bind_relative_anchor
            bind_relative_anchor(self.policy, self.pre)
        except ImportError:
            pass
        self.device = torch.device(device)
        self.use_amp = bool(getattr(pcfg, "use_amp", False))
        images = [k for k in (pcfg.input_features or {}) if "image" in k]
        return f"loaded {pcfg.type} from {path} on {device}; policy image inputs: {', '.join(images) or '?'}"

    def reset(self, task: str) -> None:
        self.policy.reset()
        self.pre.reset()
        self.post.reset()
        self.n = 0

    def step(self, task: str) -> dict:
        from contextlib import nullcontext

        import torch
        from lerobot.policies.utils import prepare_observation_for_inference
        from lerobot.utils.feature_utils import build_dataset_frame

        obs = self.robot.get_observation()
        frame = build_dataset_frame(self.features, obs, prefix="observation")
        amp = (torch.autocast(device_type=self.device.type) if self.device.type == "cuda" and self.use_amp
               else nullcontext())
        with torch.inference_mode(), amp:
            x = prepare_observation_for_inference(frame, self.device, task, self.robot.robot_type)
            action = self.post(self.policy.select_action(self.pre(x)))
        values = action.squeeze(0).float().cpu().tolist()
        act = {name: float(v) for name, v in zip(self.action_names, values)}
        self.n += 1
        if self.dry_run:                                 # computed, never sent
            if self.n % max(int(self.fps), 1) == 1:
                print("dry run, action NOT sent: " + ", ".join(f"{k.removesuffix('.pos')} {v:.1f}"
                                                               for k, v in act.items()))
        else:
            self.robot.send_action(act)
        return {name: obs[name] for name in self.robot.cameras if name in obs}
