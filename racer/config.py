"""Loading settings and camera profiles."""
from __future__ import annotations

from pathlib import Path

import yaml

from .camera import CameraModel

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None, trained: bool = True) -> dict:
    """Settings from config.yaml. If training has produced trained/control.yaml (FR-3.6),
    its controller parameters replace the ones in config.yaml."""
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    trained_file = ROOT / cfg.get("trained_control", "trained/control.yaml")
    if trained and trained_file.exists():
        with open(trained_file, encoding="utf-8") as f:
            t = yaml.safe_load(f) or {}
        cfg["control"] = {**cfg.get("control", {}), **t.get("control", {})}
        cfg["control_source"] = str(trained_file.relative_to(ROOT))
    else:
        cfg["control_source"] = "config.yaml"
    # our own car, as measured on car day (tools/car_day.py measure): its physical numbers win over
    # both, and the simulator draws its cars around it instead of around the report's numbers
    car_file = ROOT / cfg.get("our_car", "trained/our_car.yaml")
    if car_file.exists():
        with open(car_file, encoding="utf-8") as f:
            oc = yaml.safe_load(f) or {}
        cfg["control"] = {**cfg.get("control", {}), **oc.get("control", {})}
        sim = cfg.setdefault("sim", {})
        sim["our_car"] = oc.get("sim_car", {})
        sim.setdefault("car_mode", "ours")
        cfg["car_source"] = str(car_file.relative_to(ROOT))
    return cfg


def load_profile(setting: str, width: int, height: int) -> CameraModel:
    """Camera profile for a video of the given size.

    setting: a path to a profile file, or "auto" to pick from profiles/ by size.
    """
    if setting and setting != "auto":
        return CameraModel.load(setting)
    folder = ROOT / "profiles"
    candidates = [CameraModel.load(p) for p in sorted(folder.glob("*.yaml"))]
    for cam in candidates:
        if (cam.width, cam.height) == (width, height):
            return cam
    # same shape, different size: the profile scales with the image
    for cam in candidates:
        if abs(cam.width / cam.height - width / height) < 0.02:
            return cam
    raise FileNotFoundError(
        f"No camera profile for {width}x{height} video. Create one with: "
        f"python tools/calibrate.py <video>")


def boards_folder() -> Path:
    return Path(__file__).resolve().parent.parent / "boards"


def list_boards() -> list:
    return sorted(p.stem for p in boards_folder().glob("*.yaml"))


def apply_board(cfg: dict, name: str) -> dict:
    """Merge boards/<name>.yaml over the settings (its perception, control, car and sim sections; D68)."""
    path = boards_folder() / f"{name}.yaml"
    if not path.exists():
        raise SystemExit(f"No board '{name}'. Known boards: {', '.join(list_boards())}")
    with open(path, encoding="utf-8") as f:
        b = yaml.safe_load(f) or {}
    cfg = dict(cfg)
    bases = b.get("base") or []
    for base in ([bases] if isinstance(bases, str) else bases):
        # a board in another board's colors (D70), or a driving style (D73): those first
        cfg = apply_board(cfg, base)
    for section in ("perception", "control", "car", "sim"):
        if section in b:
            cfg[section] = {**cfg.get(section, {}), **b[section]}
    cfg["board_name"] = name
    print(f"Board: {name} ({path.name})")
    return cfg
