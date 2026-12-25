"""Simulate the pink board with pink_lanes (UDP settings) on a car tuned to ours (25 Dec.):
    python tools/sim_u_turns.py '{"lock_boost": 3.0}' 62 tag
Prints laps, lap times and where the car left the lane (progress along the loop)."""
import sys, io, contextlib, json, time
sys.path.insert(0, "."); sys.path.insert(0, "tools")
import numpy as np
from racer.config import load_config, apply_board
from racer.pipeline import _resolve
from racer.camera import CameraModel
from racer.sim.simulator import CarParams, Effects, Simulator
from racer.perception.perception import Perception
from racer.control.lap_map import make_controller
from control_study import get_track
over = json.loads(sys.argv[1]); dur = float(sys.argv[2]); tag = sys.argv[3]
maxsp = float(sys.argv[4]) if len(sys.argv) > 4 else 14.0
with contextlib.redirect_stdout(io.StringIO()):
    cfg = apply_board(load_config(None), "pink_lanes")
ctl = cfg["control"]
for k, v in list(ctl.items()):
    if k.endswith("_udp"): ctl[k[:-4]] = v
ctl.update(over)
cam = CameraModel.load(_resolve(cfg["sim"]["camera_profile"]))
car = CarParams.from_dict(dict(cfg["sim"]["car"], max_steer_right_deg=24.0, max_steer_left_deg=16.3, max_speed=maxsp,
                               min_speed_pct=10.5, latency=0.28, drop_rate=0.0, model="kinematic"))
tr = get_track("col:pink:pink:0_cw")
sim = Simulator(tr, cam, car, Effects(), fps=17, seed=1)
per = Perception(cam, cfg.get("perception")); c = make_controller(ctl)
base = getattr(c, "base", c)
last = None; log = []; exits = []; was_off = False
while sim.t < dur and not sim.lost:
    ok, frame, t = sim.read()
    if not sim.frame_is_new: sim.advance(0.01); continue
    dt = sim.frame_time - last if last else 1/17; last = sim.frame_time
    v = per.process(frame, dt, hint=c.motion_hint(dt))
    base.floor_stopped = False
    cmd = c.step(v, max(dt, 1e-3)); sim.send(cmd.wheel, cmd.speed); sim.advance(0.01)
    _, off_, _ = tr.locate(np.array([[sim.x, sim.y]]))
    log.append((sim.t, sim.progress, cmd.wheel, cmd.speed, float(off_[0])))
    if sim._off and not was_off: exits.append(round(sim.progress % tr.length, 1))
    was_off = sim._off
L = np.array(log); s = sim.summary()
json.dump({"tag": tag, "over": over, "laps": s["laps"], "lap_times": s["lap_times"], "exits": exits, "len": tr.length,
           "mean_offset": s["mean_offset"], "max_offset": s["max_offset"], "log": L.tolist()}, open(f"/tmp/sim_{tag}.json", "w"))
print(tag, over, "laps", s["laps"], s["lap_times"], "exits at", exits, "offset %.2f/%.2f" % (s["mean_offset"], s["max_offset"]))
