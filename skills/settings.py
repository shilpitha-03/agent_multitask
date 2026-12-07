"""Load config.yaml and resolve paths. Named settings.py (not config.py) on purpose: the
classical scripts put their own top-level `config` module on sys.path."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config.yaml"

_PATH_KEYS = {
    "robot": ["calibration_dir", "leader_calibration_dir"],
    "calibration": ["intrinsics", "distortion", "hand_eye", "urdf", "manifest", "kinematics_dir", "classical_dir"],
    "logging": ["dir"],
}


def _resolve(base: Path, value):
    if value is None:
        return None
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path or DEFAULT_CONFIG).resolve()
    cfg = yaml.safe_load(path.read_text())
    cfg = copy.deepcopy(cfg)
    for section, keys in _PATH_KEYS.items():
        for k in keys:
            if section in cfg and k in cfg[section]:
                cfg[section][k] = _resolve(path.parent, cfg[section][k])
    if cfg.get("poses_file"):
        cfg["poses_file"] = _resolve(path.parent, cfg["poses_file"])
    cfg["_path"] = path
    return cfg


def find_object(cfg: dict, query: str) -> tuple[str | None, dict]:
    """Match a free-text query ("the red cube") to an entry of cfg['objects'].
    Returns (canonical name, spec); (None, {}) if nothing matches."""
    q = query.lower().strip()
    best = (None, {}, 0)
    for name, spec in (cfg.get("objects") or {}).items():
        for cand in [name] + list(spec.get("aliases") or []):
            c = cand.lower()
            if c == q:
                return name, spec
            if c in q and len(c) > best[2]:
                best = (name, spec, len(c))
    return best[0], best[1]
