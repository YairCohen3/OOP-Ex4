"""What did the car see before an exit? (20 Dec. 2026, simulator loop)

Re-runs one simulated drive exactly as tools/sim_bench.py does (same board, track, seed and control
overrides - the runs are deterministic) with the debug overlay, and saves overlay frames from a little
before each exit to just after it, with the simulator's truth drawn on top: the true road middle in
magenta and the true road edges (middle +- half the road width) in thin green, both for the pose the
frame was taken from (the video delay). Compare them with the car's own lines to tell a PERCEPTION exit
(wrong middle, wrong road, a missed edge, a fake lane) from a DRIVING one (seen right, driven wrong).

    BOARD=pink_race python tools/sim_exit_frames.py real_pink_r+68 3 300 '{"u_lock_count_scale":0.83}' out_dir [t1,t2,...]

Without exit times it finds them in a first, unrecorded run. Frames every `STEP` s (default 0.2) from
`BEFORE` s (default 2.2) before each exit to 0.4 s after it, as out_dir/exit<k>_t<time>.jpg (WIDTH, default 800 wide).
"""
import contextlib, io, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, ROOT + "/tools")
import numpy as np
import cv2


def main():
    tname, seed, dur = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    over = json.loads(sys.argv[4]); out = sys.argv[5]
    times = [float(x) for x in sys.argv[6].split(",")] if len(sys.argv) > 6 and sys.argv[6] else None
    before, step = float(os.environ.get("BEFORE", 2.2)), float(os.environ.get("STEP", 0.2))
    os.makedirs(out, exist_ok=True)
    from racer.config import load_config, apply_board
    import racer.pipeline as pl
    import control_study as cs

    def setup():
        with contextlib.redirect_stdout(io.StringIO()):
            cfg = apply_board(load_config(None), os.environ.get("BOARD", "pink_race"))
        per_over = over.pop("perception", {}) if "perception" in over else {}
        cfg["perception"] = {**cfg.get("perception", {}), **per_over}
        cfg["debug_overlay"] = True
        return cfg, {**cfg["control"], **over}

    if times is None:
        cfg, params = setup()
        with contextlib.redirect_stdout(io.StringIO()):
            r = pl.run_sim(cfg, seed=seed, duration=dur, realtime=False, show=False, record=False,
                           params=params, track=cs.get_track(tname))
        times = r["exit_times"]
        print("exit times", times, "durations", r.get("exit_durations"))
    windows = [(t - before, t + 0.4) for t in times]
    state = {"sim": None, "next": {}}
    orig_minimap = pl.minimap
    orig_overlay = pl.draw_overlay
    trace_from = float(os.environ.get("TRACE", 8.0))      # a text trace of every frame from this long before
    trace = open(os.path.join(out, "trace.txt"), "w")
    trace.write("t exit | wheel speed limit | source | true_off(road widths) | mid_err@1.5 mid_err@3 (perceived - true x)\n")

    def draw_overlay(frame, cam, view, cmd, *a, **k):   # keep what the car saw and decided, for the trace
        state["view"], state["cmd"] = view, cmd
        return orig_overlay(frame, cam, view, cmd, *a, **k)

    def minimap(sim, *a, **k):            # the loop hands the simulator to the minimap: keep it
        state["sim"] = sim
        return orig_minimap(sim, *a, **k)

    class Rec:
        def __init__(self, *a, **k):
            self.folder = out

        def write(self, t, index, frame, overlay, wheel, speed, *rest):
            sim = state["sim"]
            for k_, te in enumerate(times):
                if te - trace_from <= sim.t <= te + 0.4:
                    from sim_perception import x_at
                    view, cmd = state["view"], state["cmd"]
                    truth = sim.true_center(sim.frame_pose, max_dist=9.0)
                    _, off, _ = sim.track.locate(np.array(sim.camera_pose()[:2])[None])
                    errs = []
                    for y in (1.5, 3.0):
                        a_ = x_at(view.center, y) if view.center is not None and len(view.center) >= 2 else None
                        b_ = x_at(truth, y)
                        errs.append("  -  " if a_ is None or b_ is None else f"{a_ - b_:+.2f}")
                    trace.write(f"{sim.t:6.2f} {te:6.2f} | {wheel:5.1f} {speed:5.1f} {getattr(cmd, 'limit', '')[:14]:14s} | "
                                f"{view.source[:10]:10s} | {off[0] / sim.track.road_width:+.2f} | {errs[0]} {errs[1]}\n")
                    break
            for k_, (a, b) in enumerate(windows):
                if a <= sim.t <= b and sim.t >= state["next"].get(k_, a):
                    state["next"][k_] = sim.t + step
                    img = overlay.copy()
                    cam = sim.cam
                    truth = sim.true_center(sim.frame_pose, max_dist=9.0)
                    d = np.gradient(truth, axis=0)
                    n = np.column_stack([-d[:, 1], d[:, 0]]) / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
                    hw = sim.track.road_width / 2
                    for pts, col, th in ((truth, (255, 0, 255), 3), (truth + n * hw, (0, 255, 0), 1),
                                         (truth - n * hw, (0, 255, 0), 1)):
                        pts = pts[pts[:, 1] > 0.3]
                        if len(pts) < 2:
                            continue
                        u, v, ok = cam.ground_to_image(pts[:, 0], pts[:, 1])
                        sx, sy = img.shape[1] / cam.width, img.shape[0] / cam.height
                        p = np.column_stack([u * sx, v * sy])[ok]
                        p = p[(np.abs(p[:, 0]) < 4000) & (np.abs(p[:, 1]) < 4000)]
                        if len(p) >= 2:
                            cv2.polylines(img, [p.astype(np.int32)], False, col, th, cv2.LINE_AA)
                    txt = f"t {sim.t:.2f} (exit {times[k_]:.2f})  wheel {wheel:.0f} speed {speed:.1f}  v {sim.v:.2f}"
                    cv2.putText(img, txt, (10, img.shape[0] - 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                    cv2.putText(img, txt, (10, img.shape[0] - 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    h, w = img.shape[:2]
                    W = int(os.environ.get("WIDTH", 800)); img = cv2.resize(img, (W, int(h * W / w)))
                    cv2.imwrite(os.path.join(out, f"exit{k_}_t{sim.t:06.2f}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])

        def close(self):
            pass

    pl.minimap, pl.Recorder, pl.draw_overlay = minimap, Rec, draw_overlay
    cfg, params = setup()
    with contextlib.redirect_stdout(io.StringIO()):
        r = pl.run_sim(cfg, seed=seed, duration=max(times) + 0.6, realtime=False, show=False, record=True,
                       params=params, track=cs.get_track(tname))
    trace.close()
    print("recorded run: exit times", r["exit_times"], "durations", r.get("exit_durations"))


if __name__ == "__main__":
    main()
