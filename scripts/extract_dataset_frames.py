"""Pull frames + joint states out of a recorded lerobot dataset (v3, AV1 video).

For each episode: frame 0 (cubes untouched) and every 'grasp' moment (gripper closes on a cube
and stays partly open), saved as PNG plus a JSON with the joint state of each saved frame.

    python scripts/extract_dataset_frames.py ~/.cache/huggingface/lerobot/group1/pick_place_P0_backup86 --episodes 0-85
"""

import argparse
import glob
import json
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--episodes", default="0-9")
ap.add_argument("--last", action="store_true", help="also the last frame (cubes already in the red zone)")
ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "data" / "real_frames"))
args = ap.parse_args()
root = Path(args.root).expanduser()
a, b = (int(x) for x in args.episodes.split("-")) if "-" in args.episodes else (int(args.episodes),) * 2
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

eps = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "meta/episodes/chunk-*/*.parquet")))])
data = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(root / "data/chunk-*/*.parquet")))])
key = "observation.images.front"
fps = json.loads((root / "meta/info.json").read_text())["fps"]


def grasp_indices(g):
    idx = []
    for i in range(10, len(g) - 15):
        if g[i - 10] - g[i] > 6 and abs(g[i + 15] - g[i]) < 1.5 and g[i] > 4 and (not idx or i - idx[-1] > 60):
            idx.append(i)
    return idx


index = {}
for _, e in eps.iterrows():
    ep = int(e["episode_index"])
    if not a <= ep <= b:
        continue
    d = data[data.episode_index == ep].sort_values("frame_index")
    state = np.stack(d["observation.state"].values)
    want = [0] + grasp_indices(state[:, 5]) + ([len(state) - 1] if args.last else [])
    vid = root / f"videos/{key}/chunk-{int(e[f'videos/{key}/chunk_index']):03d}/file-{int(e[f'videos/{key}/file_index']):03d}.mp4"
    t0 = float(e[f"videos/{key}/from_timestamp"])
    with av.open(str(vid)) as c:
        s = c.streams.video[0]
        c.seek(int(max(0, t0 - 1) / s.time_base), stream=s, backward=True)
        targets = {round((t0 + i / fps) * 1000): i for i in want}
        got = {}
        for fr in c.decode(s):
            t = float(fr.pts * s.time_base)
            k = round(t * 1000)
            for tk, i in targets.items():
                if i not in got and abs(tk - k) <= 5:
                    got[i] = fr.to_ndarray(format="bgr24")
            if len(got) == len(want) or t > t0 + max(want) / fps + 0.2:
                break
    for i, img in got.items():
        name = f"ep{ep:03d}_f{i:04d}.png"
        cv2.imwrite(str(out / name), img)
        index[name] = {"episode": ep, "frame": i, "kind": "start" if i == 0 else ("end" if i == len(state) - 1 and args.last else "grasp"),
                       "state": dict(zip(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"],
                                         map(float, state[i])))}
    print(ep, sorted(got))
idx_path = out / "index.json"
old = json.loads(idx_path.read_text()) if idx_path.exists() else {}
old.update(index)
idx_path.write_text(json.dumps(old, indent=1))
