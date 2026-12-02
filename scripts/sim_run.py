"""Full simulation of the pipeline.

1. basic   : render the basic camera view, detect the 4 markers, store calib/basic.json
             (+ the reachability map of the work area and the place pose: the "recorded results").
2. trials  : move the camera (random pose + random focal length), put 1-2 cubes, render,
             detect markers -> calibrate -> binarize -> cube xyz/yaw, compare to ground truth.
3. demo    : plan the full pick & place for the first trial, save the joint trajectory + a GIF.

    conda activate lerobot
    python scripts/sim_run.py                       # flat markers
    python scripts/sim_run.py --raise 2=40,1=40     # two markers on 40 mm stands -> DLT
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.path import Path as MPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pickcube.config import load_config, marker_to_base  # noqa: E402
from pickcube.kinematics import SO101  # noqa: E402
from pickcube.planner import common_pitch, plan_pick_place  # noqa: E402
from pickcube.sim_scene import basic_camera, random_camera, red_zone_from_cfg, render, sample_cubes  # noqa: E402
from pickcube.vision import (  # noqa: E402
    ViewCalib, calibrate_view, cube_corners, marker_frame, detect_cubes, detect_markers, detect_red_zone,
    homography_new_to_basic, localize_cube, marker_world_corners, work_polygon_world,
)

RED_ZONE = None  # set from the config in main(): (cx, cy, width, length)


def _reach_row(args):
    cfg, poly, x, ys = args
    kin = SO101(cfg)
    m = cfg["motion"]
    row = []
    for y in ys:
        if not MPath(poly).contains_point((x, y), radius=-1) or np.hypot(x, y) < 90:
            row.append(np.nan)
            continue
        p = common_pitch(kin, [np.array([x, y, m["hover_z_mm"]]), np.array([x, y, m["grasp_z_mm"]])], 0.0)
        row.append(np.nan if p is None else p)
    return row


def reach_map(kin, cfg, poly, step=20.0):
    """Tool pitch needed at every grid point of the work area (NaN = unreachable). Cached in
    calib/reach_cache.json for the same robot / motion / marker settings."""
    import hashlib
    from concurrent.futures import ProcessPoolExecutor

    lo, hi = poly.min(0) - 20, poly.max(0) + 20
    xs, ys = np.arange(lo[0], hi[0] + 1, step), np.arange(lo[1], hi[1] + 1, step)
    key = hashlib.md5(json.dumps([cfg["robot"], cfg["motion"], cfg["markers"], step], sort_keys=True).encode()).hexdigest()
    cache = ROOT / "calib" / "reach_cache.json"
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("key") == key:
            return np.array(c["xs"]), np.array(c["ys"]), np.array(c["grid"], dtype=float)
    with ProcessPoolExecutor() as ex:
        grid = np.array(list(ex.map(_reach_row, [(cfg, poly, x, ys) for x in xs])), dtype=float)
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps({"key": key, "xs": xs.tolist(), "ys": ys.tolist(),
                                 "grid": np.where(np.isnan(grid), None, grid).tolist()}))
    return xs, ys, grid


def run_basic(cfg, kin, out):
    cam = basic_camera(cfg)
    img = render(cam, cfg, [], np.random.default_rng(0), RED_ZONE)
    cv2.imwrite(str(out / "basic.png"), img)
    mk = detect_markers(img, cfg)
    calib = calibrate_view(mk, cfg, "auto")
    rz = detect_red_zone(img, calib, marker_to_base(cfg, cfg["place"]["center_marker_mm"]) if "pan_axis_in_marker_mm" in cfg["markers"] else None)
    poly = work_polygon_world(cfg)
    xs, ys, grid = reach_map(kin, cfg, poly)
    place = rz[0][:2] if rz is not None else np.array(RED_ZONE[:2])
    m = cfg["motion"]
    place_pitch = common_pitch(kin, [np.r_[place, m["lift_z_mm"]], np.r_[place, cfg["place"]["release_z_mm"]]], None)
    inside = MPath(poly).contains_points(np.array([[x, y] for x in xs for y in ys])).reshape(grid.shape)
    reach_frac = float(np.mean(~np.isnan(grid[inside])))
    basic = {
        "image_size": [img.shape[1], img.shape[0]],
        "markers_px": {str(k): v.tolist() for k, v in mk.items()},
        "calib": calib.to_dict(),
        "red_zone_center_mm": None if rz is None else rz[0].tolist(),
        "place_pitch_deg": place_pitch,
        "work_polygon_mm": poly.tolist(),
        "reach_grid": {"xs": xs.tolist(), "ys": ys.tolist(), "pitch_deg": np.where(np.isnan(grid), None, grid).tolist()},
        "reachable_fraction_of_work_area": reach_frac,
    }
    (ROOT / "calib").mkdir(exist_ok=True)
    (ROOT / "calib" / "basic_sim.json").write_text(json.dumps(basic, indent=1))
    print(f"[basic] markers {sorted(mk)}  method={calib.method}  reproj={calib.reproj_px:.2f}px  "
          f"red zone={None if rz is None else np.round(rz[0][:2], 1)} (true {RED_ZONE[:2]})")
    print(f"[basic] reachable with top approach: {reach_frac * 100:.0f}% of the work area; place pitch={place_pitch}")
    return mk, calib, (xs, ys, grid), place


def estimate(img, cfg, method, basic_mk, basic_calib):
    mk = detect_markers(img, cfg)
    if len(mk) < 3:
        return None, mk, None
    h, w = img.shape[:2]
    if method == "homography":
        # user's plan: new pixel -> basic pixel (marker H) -> world (basic H)
        H_nb = homography_new_to_basic(mk, basic_mk)
        H_px_to_world = np.linalg.inv(basic_calib.H0) @ H_nb
        calib = ViewCalib("homography", np.linalg.inv(H_px_to_world))
    else:
        calib = calibrate_view(mk, cfg, method, (w, h))
    rz = detect_red_zone(img, calib, marker_to_base(cfg, cfg["place"]["center_marker_mm"]) if "pan_axis_in_marker_mm" in cfg["markers"] else None)
    excl = [] if rz is None else [cv2.convexHull(rz[1].astype(np.float32)).reshape(-1, 2) * 1.0]
    if rz is not None:  # exclude the whole red outline (dilated)
        c = rz[1].mean(0)
        excl = [(rz[1] - c) * 1.25 + c]
    dets, binm, thr = detect_cubes(img, calib, cfg, excl)
    for d in dets:
        localize_cube(d, calib, cfg, img.shape)
    return calib, mk, (dets, rz, binm)


def match(dets, gt):
    res = []
    used = set()
    for g in gt:
        best, bd = None, 1e9
        for i, d in enumerate(dets):
            if i in used:
                continue
            e = np.hypot(d.xyz[0] - g[0], d.xyz[1] - g[1])
            if e < bd:
                best, bd = i, e
        if best is not None and bd < 40:
            used.add(best)
            dy = abs(((dets[best].yaw_deg - g[2]) + 45) % 90 - 45)
            res.append((bd, dy))
        else:
            res.append((np.nan, np.nan))
    return res, len(dets) - len(used)


# ----------------------------------------------------------------------------- drawing
def draw_overlay(img, calib, mk, dets, rz, cfg):
    o = img.copy()
    for k, c in mk.items():
        cv2.polylines(o, [c.astype(np.int32)], True, (0, 200, 0), 1)
        cv2.putText(o, str(k), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 160, 0), 1)
    poly = calib.world_to_px(np.column_stack([work_polygon_world(cfg), np.zeros(4)]))
    cv2.polylines(o, [poly.astype(np.int32)], True, (255, 160, 0), 1)
    if rz is not None:
        cv2.polylines(o, [rz[1].astype(np.int32)], True, (255, 0, 255), 1)
    for d in dets:
        cv2.drawContours(o, [d.contour_px.astype(np.int32)], -1, (0, 255, 255), 1)
        if calib.P is not None:
            sil = calib.world_to_px(cube_corners(d.xyz[:2], d.yaw_deg, cfg["cube"]["size_mm"]))
            for a, b in [(4, 5), (5, 6), (6, 7), (7, 4)]:
                cv2.line(o, tuple(sil[a].astype(int)), tuple(sil[b].astype(int)), (0, 0, 255), 1)
        cv2.putText(o, f"({d.xyz[0]:.0f},{d.xyz[1]:.0f}) {d.yaw_deg:.0f}d", tuple((d.centroid_px + [8, -8]).astype(int)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    return o


def draw_arm(ax, kin, f):
    q = {k[:-4]: v for k, v in f.items() if k.endswith(".pos")}
    p = kin.fk_points(q)
    ch = p["chain"]
    ax.plot(ch[:, 0], ch[:, 1], ch[:, 2], "-o", color="tab:blue", lw=3, ms=3)
    ax.plot(*np.vstack([ch[-1], p["tip"]]).T, color="tab:blue", lw=2)
    # jaws: two short fingers across the closing direction, spread by the gripper value
    jd = np.deg2rad(kin.jaw_dir_world_deg(q))
    half = 5 + 25 * q["gripper"] / 100
    d = np.array([np.cos(jd), np.sin(jd), 0])
    for sgn in (-1, 1):
        a = p["tip"] + sgn * half * d
        ax.plot([a[0], a[0]], [a[1], a[1]], [a[2], a[2] + 25], color="tab:orange", lw=2)


def cube_mesh(ax, xyz, yaw, size, color):
    V = cube_corners(np.asarray(xyz[:2]), yaw, size)
    V[:, 2] += xyz[2] - size / 2
    for e in [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]:
        ax.plot(*V[list(e)].T, color=color, lw=1.2)


def make_gif(kin, cfg, frames_all, cubes_gt, place, out_path, every=3):
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(projection="3d")
    size = cfg["cube"]["size_mm"]
    mw = marker_world_corners(cfg)
    seq = frames_all[::every]
    # where is each cube at each frame (picked up between 'close' and 'release')
    pos = [np.r_[c[0], c[1], size / 2] for c in cubes_gt]
    states = []
    carrying = None
    for f in frames_all:
        ci = f.get("_cube")
        if f["_phase"] == "close" and carrying is None and f["gripper.pos"] < 50:
            carrying = ci
        if f["_phase"] == "release":
            carrying = None
        if carrying is not None:
            pos[carrying] = np.array(f["_tip"]) + [0, 0, size / 2 - cfg["motion"]["grasp_z_mm"] + 0]
            pos[carrying][2] = max(pos[carrying][2], size / 2)
        states.append([p.copy() for p in pos])
    states = states[::every]

    def upd(i):
        ax.cla()
        ax.set_xlim(-80, 420), ax.set_ylim(-300, 200), ax.set_zlim(0, 300)
        ax.set_box_aspect((500, 500, 300))
        ax.set_xlabel("x"), ax.set_ylabel("y")
        for c in mw.values():
            ax.plot(*np.vstack([c, c[:1]]).T, color="k", lw=1)
        cx, cy, rw, rh = RED_ZONE
        up, right = marker_frame(cfg)
        cc = np.array([cx, cy])
        rect = np.array([cc + sa * up * rh / 2 + sb * right * rw / 2 for sa, sb in [(1, 1), (1, -1), (-1, -1), (-1, 1), (1, 1)]])
        ax.plot(rect[:, 0], rect[:, 1], 0, color="r")
        for k, p in enumerate(states[i]):
            cube_mesh(ax, p, cubes_gt[k][2], size, "k")
        draw_arm(ax, kin, seq[i])
        ax.set_title(f"{seq[i]['_phase']}  grip={seq[i]['gripper.pos']:.0f}")
        ax.view_init(28, -150)

    anim = FuncAnimation(fig, upd, frames=len(seq))
    anim.save(out_path, writer=PillowWriter(fps=max(1, cfg["motion"]["fps"] // every)))
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--raise", dest="raise_", default="", help="e.g. 2=40,1=40 : marker id = height mm")
    ap.add_argument("--tilt-max", type=float, default=30.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-gif", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.raise_:
        cfg = copy.deepcopy(cfg)
        for kv in args.raise_.split(","):
            k, v = kv.split("=")
            cfg["markers"]["centers_mm"][k][2] = float(v)
    tag = "raised" if args.raise_ else "flat"
    out = Path(args.out) if args.out else ROOT / "outputs" / f"sim_{tag}"
    out.mkdir(parents=True, exist_ok=True)
    kin = SO101(cfg)
    global RED_ZONE
    RED_ZONE = red_zone_from_cfg(cfg)

    flat_cfg = copy.deepcopy(cfg)
    for v in flat_cfg["markers"]["centers_mm"].values():
        v[2] = 0.0
    basic_mk, basic_calib, reach, place_basic = run_basic(flat_cfg if args.raise_ else cfg, kin, out)

    methods = ["dlt"] if args.raise_ else ["homography", "selfcal"]
    rng = np.random.default_rng(args.seed)
    poly = work_polygon_world(cfg)
    stats = {m: {"err": [], "yaw": [], "miss": 0, "fp": 0, "n": 0} for m in methods}
    demo = None
    for t in range(args.trials):
        for _ in range(50):
            cam = random_camera(rng, cfg, tilt_max=args.tilt_max)
            allpts = np.concatenate(list(marker_world_corners(cfg).values()))
            uv, dep = cam.project(allpts)
            if (dep > 0).all() and (uv[:, 0] > 5).all() and (uv[:, 0] < 635).all() and (uv[:, 1] > 5).all() and (uv[:, 1] < 475).all():
                break
        cubes = sample_cubes(rng, cfg, int(rng.integers(1, 3)), poly, RED_ZONE)
        img = render(cam, cfg, cubes, rng, RED_ZONE)
        for m in methods:
            calib, mk, res = estimate(img, cfg, m, basic_mk, basic_calib)
            st = stats[m]
            st["n"] += len(cubes)
            if calib is None:
                st["miss"] += len(cubes)
                continue
            dets, rz, binm = res
            mres, fp = match(dets, cubes)
            st["fp"] += fp
            for e, dy in mres:
                if np.isnan(e):
                    st["miss"] += 1
                else:
                    st["err"].append(e), st["yaw"].append(dy)
                    if e > 5 or dy > 10:
                        print(f"  [outlier] trial {t} {m}: err {e:.1f} mm, yaw err {dy:.1f} deg, cubes "
                              f"{[np.round(c[:2]).tolist() for c in cubes]}, f={cam.K[0, 0]:.0f}")
                        dbg = out / "outliers"
                        dbg.mkdir(exist_ok=True)
                        cv2.imwrite(str(dbg / f"t{t:02d}_{m}.png"), draw_overlay(img, calib, mk, dets, rz, cfg))
                        cv2.imwrite(str(dbg / f"t{t:02d}_{m}_bin.png"), binm)
            if demo is None and m == methods[-1] and fp == 0 and not any(np.isnan(e) for e, _ in mres):
                demo = (img, calib, mk, dets, rz, cubes, cam)

    print(f"\n=== {args.trials} random camera poses (tilt <= {args.tilt_max} deg, dist 850-1250 mm, f 650-1050 px), {tag} markers ===")
    summary = {}
    for m, st in stats.items():
        e, y = np.array(st["err"]), np.array(st["yaw"])
        ok = float(np.mean((e < 8) & (y < 10))) if len(e) else 0.0
        summary[m] = {"cubes": st["n"], "missed": st["miss"], "false_pos": st["fp"],
                      "xy_err_mean_mm": float(e.mean()) if len(e) else None,
                      "xy_err_p95_mm": float(np.percentile(e, 95)) if len(e) else None,
                      "xy_err_max_mm": float(e.max()) if len(e) else None,
                      "yaw_err_mean_deg": float(y.mean()) if len(y) else None,
                      "grasp_ok_rate(err<8mm,yaw<10)": ok}
        print(f"{m:11s} cubes={st['n']:3d} missed={st['miss']} fp={st['fp']}  "
              f"xy err mean={e.mean():.1f} p95={np.percentile(e, 95):.1f} max={e.max():.1f} mm   "
              f"yaw err mean={y.mean():.1f} deg   ok={ok * 100:.0f}%")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
    for m, st in stats.items():
        axs[0].hist(st["err"], bins=25, alpha=0.6, label=m)
        axs[1].hist(st["yaw"], bins=20, alpha=0.6, label=m)
    axs[0].set_xlabel("cube xy error (mm)"), axs[1].set_xlabel("cube yaw error (deg)")
    axs[0].legend(), fig.tight_layout(), fig.savefig(out / "errors.png", dpi=110), plt.close(fig)

    if demo is None:
        print("no clean demo trial")
        return
    img, calib, mk, dets, rz, cubes, cam = demo
    cv2.imwrite(str(out / "demo_camera.png"), draw_overlay(img, calib, mk, dets, rz, cfg))
    place = rz[0][:2] if rz is not None else np.array(RED_ZONE[:2])

    # top view: reachability + truth vs estimate
    xs, ys, grid = reach
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.pcolormesh(ys, xs, grid, cmap="viridis", shading="nearest", vmin=-90, vmax=-45)
    ax.contourf(ys, xs, np.isnan(grid).astype(float), levels=[0.5, 1.5], colors=["#ff000040"])
    plt.colorbar(im, ax=ax, label="tool pitch used (deg, -90 = straight down); red = unreachable")
    for c in marker_world_corners(cfg).values():
        ax.fill(c[:, 1], c[:, 0], color="k")
    wp = np.vstack([poly, poly[:1]])
    ax.plot(wp[:, 1], wp[:, 0], "c--", label="work area")
    for c in cubes:
        ax.plot(c[1], c[0], "gs", ms=10, mfc="none", label="truth")
    for d in dets:
        ax.plot(d.xyz[1], d.xyz[0], "r+", ms=12, label="estimate")
    ax.plot(place[1], place[0], "m*", ms=14, label="place")
    ax.plot(0, 0, "bo", label="robot base")
    ax.set_xlabel("y (mm, robot left)"), ax.set_ylabel("x (mm, forward)")
    ax.invert_yaxis(), ax.set_aspect("equal")  # same orientation as the camera (robot at the top)
    h, l = ax.get_legend_handles_labels()
    ax.legend(dict(zip(l, h)).values(), dict(zip(l, h)).keys(), fontsize=8, loc="lower left")
    fig.tight_layout(), fig.savefig(out / "demo_topview.png", dpi=110), plt.close(fig)

    # plan every detected cube (nearest first), then the GIF
    frames_all, infos = [], []
    order = sorted(range(len(dets)), key=lambda i: np.hypot(*dets[i].xyz[:2]))
    truth_idx = [int(np.argmin([np.hypot(d.xyz[0] - c[0], d.xyz[1] - c[1]) for c in cubes])) for d in dets]
    for i in order:
        d = dets[i]
        frames, info = plan_pick_place(kin, d.xyz, d.yaw_deg, place, cfg)
        if frames is None:
            print("plan failed:", info)
            continue
        for f in frames:
            f["_cube"] = truth_idx[i]
        frames_all += frames
        infos.append(info)
        print(f"[plan] cube ({d.xyz[0]:.0f},{d.xyz[1]:.0f}) yaw {d.yaw_deg:.0f}: {info}")
    (out / "trajectory.json").write_text(json.dumps({"fps": cfg["motion"]["fps"], "frames": frames_all}, indent=0))

    t = np.arange(len(frames_all)) / cfg["motion"]["fps"]
    fig, ax = plt.subplots(figsize=(9, 3.5))
    for j in ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]:
        ax.plot(t, [f[f"{j}.pos"] for f in frames_all], label=j)
    ax.set_xlabel("s"), ax.set_ylabel("lerobot deg / gripper 0-100"), ax.legend(fontsize=7, ncol=3)
    fig.tight_layout(), fig.savefig(out / "demo_joints.png", dpi=110), plt.close(fig)
    if not args.no_gif and frames_all:
        make_gif(kin, cfg, frames_all, cubes, place, out / "pick_place.gif")
    print(f"\noutputs -> {out}")


if __name__ == "__main__":
    main()
