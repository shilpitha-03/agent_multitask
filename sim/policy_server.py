"""Serve a LeRobot policy over localhost for simulators that cannot load it themselves (the Isaac twin on Windows).

Uses the stdlib multiprocessing.connection (pickle over TCP + authkey), so the client needs no extra packages.
Requests (dicts):
    {"cmd": "load", "policy": <hub id or pretrained_model dir>}   -> {"policy", "n_action_steps"}
    {"cmd": "reset", "seed": optional int}                         -> {"ok": True}
        with a seed, every following chunk's flow-matching noise is drawn from a generator seeded here, so an
        episode is reproducible (Phase 1 evaluation); without, the policy draws its own noise as before.
    {"cmd": "act", "state": 6 floats (real so_follower degrees, gripper 0..100),
     "wrist": HxWx3 uint8 portrait wrist image, "task": str}       -> {"actions": (n, 6) float32 real degrees}
Same inference path as the real robot: saved pre/post-processors, predict_action_chunk, and the
first n_action_steps actions of each chunk.

    python policy_server.py --policy shilpitha-03/smolvla_sharpener_cube [--port 5555]
"""

import argparse
import time
from multiprocessing.connection import Listener

import numpy as np
import torch

def load_policy(path, device):
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.device = device
    policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg).to(device).eval()
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}}
    )
    return policy, pre, post

AUTHKEY = b"so101-sim"


class Server:
    def __init__(self, device, n_action_steps=None):
        self.device, self.n_override = device, n_action_steps
        self.path = self.policy = None
        self.gen = None

    def load(self, path):
        if path != self.path:
            t0 = time.time()
            self.policy, self.pre, self.post = load_policy(path, self.device)
            self.path = path
            print(f"loaded {path} in {time.time() - t0:.0f}s", flush=True)
        self.n_exec = self.n_override or self.policy.config.n_action_steps
        return {"policy": path, "n_action_steps": self.n_exec}

    def act(self, state, wrist, task):
        from lerobot.policies.utils import prepare_observation_for_inference

        obs = {"observation.state": np.asarray(state, np.float32), "observation.images.wrist": np.asarray(wrist)}
        batch = prepare_observation_for_inference(obs, torch.device(self.device), task=task, robot_type="so_follower")
        noise = None
        if self.gen is not None:
            shape = (1, self.policy.config.chunk_size, self.policy.config.max_action_dim)
            noise = torch.randn(shape, generator=self.gen).to(self.device)
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(self.pre(batch), noise=noise)[:, : self.n_exec]
            return self.post(chunk)[0].float().cpu().numpy()

    def handle(self, req):
        cmd = req["cmd"]
        if cmd == "load":
            return self.load(req["policy"])
        if cmd == "reset":
            self.policy.reset()
            seed = req.get("seed")
            self.gen = None if seed is None else torch.Generator(device="cpu").manual_seed(int(seed))
            return {"ok": True}
        if cmd == "act":
            return {"actions": self.act(req["state"], req["wrist"], req["task"])}
        raise ValueError(f"unknown cmd {cmd!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="asma-4a/smolvla_chromaguard_v3_50k")
    ap.add_argument("--host", default="127.0.0.1", help="localhost only; Windows reaches it via WSL port forwarding")
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--n_action_steps", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    server = Server(args.device, args.n_action_steps)
    server.load(args.policy)
    with Listener((args.host, args.port), authkey=AUTHKEY) as listener:
        print(f"policy server on port {args.port}", flush=True)
        while True:
            with listener.accept() as conn:
                print("client connected", flush=True)
                try:
                    while True:
                        req = conn.recv()
                        try:
                            conn.send(server.handle(req))
                        except Exception as e:  # report to the client, keep serving
                            conn.send({"error": f"{type(e).__name__}: {e}"})
                except (EOFError, ConnectionResetError):
                    print("client disconnected", flush=True)


if __name__ == "__main__":
    main()
