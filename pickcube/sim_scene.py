"""Synthetic 640x480 camera images of the work table (markers, red zone, black cubes).

The camera is a pinhole with a random focal length and pose: the vision code never sees K,
it only gets the image, exactly like on the real setup.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .vision import aruco_dict, cube_corners, marker_frame


@dataclass
class Camera:
    K: np.ndarray
    R: np.ndarray  # world -> camera
    t: np.ndarray
    size: tuple[int, int] = (640, 480)

    @property
    def center(self):
        return -self.R.T @ self.t

    @property
    def P(self):
        return self.K @ np.column_stack([self.R, self.t])

    def project(self, X):
        X = np.atleast_2d(X)
        c = (self.R @ X.T).T + self.t
        uv = (self.K @ c.T).T
        return uv[:, :2] / uv[:, 2:3], c[:, 2]

    def plane_H(self, z):
        P = self.P
        return np.column_stack([P[:, 0], P[:, 1], z * P[:, 2] + P[:, 3]])

    @staticmethod
    def look_at(C, target, f, size=(640, 480), up_world=(-1.0, 0.0, 0.0), roll_deg=0.0):
        C, target, up = map(lambda v: np.asarray(v, float), (C, target, up_world))
        z = target - C
        z /= np.linalg.norm(z)
        y = -(up - np.dot(up, z) * z)
        y /= np.linalg.norm(y)
        x = np.cross(y, z)
        a = np.deg2rad(roll_deg)
        x, y = np.cos(a) * x + np.sin(a) * y, -np.sin(a) * x + np.cos(a) * y
        R = np.vstack([x, y, z])
        w, h = size
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        return Camera(K, R, -R @ C, size)


def basic_camera(cfg):
    """The real P0 camera as estimated from the recorded images (config camera_p0)."""
    c = cfg["camera_p0"]
    return Camera.look_at(c["center_mm"], c["look_at_mm"], c["focal_px"], up_world=(-1.0, 0.0, 0.0), roll_deg=-6.9)


def random_camera(rng, cfg, tilt_max=30.0, dist=(850, 1250), f=(650, 1050), roll_max=15.0):
    """A moved camera: random tilt direction/amount, distance, focal length (zoom) and roll."""
    tilt = np.deg2rad(rng.uniform(0, tilt_max))
    az = rng.uniform(0, 2 * np.pi)
    d = rng.uniform(*dist)
    target = np.asarray(cfg["camera_p0"]["look_at_mm"]) + np.r_[rng.uniform(-40, 40, 2), 0]
    C = target + d * np.array([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])
    return Camera.look_at(C, target, rng.uniform(*f), roll_deg=rng.uniform(-roll_max, roll_max) - 6.9)


def red_zone_from_cfg(cfg):
    """(center_xy_base, w_mm along marker 'right', h_mm along marker 'up') of the red outline."""
    from .config import marker_to_base

    L, W = cfg["place"]["size_mm"]
    return (*marker_to_base(cfg, cfg["place"]["center_marker_mm"]).tolist(), W, L)


# ------------------------------------------------------------------------------- rendering
def _warp_plane_texture(img, cam, tex, A, z):
    """Paste texture onto the horizontal plane z. A: 3x3 texture px -> world (x, y, 1)."""
    M = cam.plane_H(z) @ A
    h, w = img.shape[:2]
    warped = cv2.warpPerspective(tex, M, (w, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full(tex.shape[:2], 255, np.uint8), M, (w, h), flags=cv2.INTER_LINEAR)
    a = (mask.astype(np.float32) / 255)[..., None]
    img[:] = (img * (1 - a) + warped * a).astype(np.uint8)


def _card_A(center, up, right, w_mm, h_mm, ppm):
    # texture (u right, v down) -> world: right * (u/ppm - w/2) - up * (v/ppm - h/2) + center
    A = np.eye(3)
    A[:2, 0] = right / ppm
    A[:2, 1] = -up / ppm
    A[:2, 2] = center - right * w_mm / 2 + up * h_mm / 2
    return A


def _fill_world_poly(img, cam, X, color):
    uv, depth = cam.project(X)
    if (depth <= 0).any():
        return
    cv2.fillConvexPoly(img, np.round(uv * 16).astype(np.int32), color, cv2.LINE_AA, shift=4)


def render(cam: Camera, cfg: dict, cubes: list[tuple[float, float, float]], rng=None, red_zone=None, noise=3.0):
    """cubes: [(x, y, yaw_deg)]; red_zone: (cx, cy, w_mm, h_mm) of the red outline."""
    rng = rng or np.random.default_rng(0)
    w, h = cam.size
    # table with a soft light gradient
    yy, xx = np.mgrid[0:h, 0:w]
    base = 195 + 20 * np.cos((xx - w * rng.uniform(0.2, 0.8)) / w * 2) * np.cos((yy - h / 2) / h * 2)
    img = np.repeat(base[..., None], 3, axis=2).astype(np.uint8)
    img = (img * np.array([0.97, 0.98, 1.0])).astype(np.uint8)

    up, right = marker_frame(cfg)
    ppm = 4.0
    s = cfg["markers"]["size_mm"]
    # marker cards (raised ones get a grey stand under them)
    for k, v in cfg["markers"]["centers_mm"].items():
        c = np.asarray(v[:2], float)
        z = float(v[2]) if len(v) > 2 else 0.0
        cw, ch = s + 30, s + 45
        if z > 0:
            for face in _box_faces(c, cw, ch, z, up, right):
                _fill_world_poly(img, cam, face, (150, 150, 150))
        side = int(s * ppm)
        mk = cv2.aruco.generateImageMarker(aruco_dict(cfg), int(k), side, borderBits=1)
        tex = np.full((int(ch * ppm), int(cw * ppm)), 245, np.uint8)
        oy, ox = int((ch - s) / 2 * ppm), int((cw - s) / 2 * ppm)
        tex[oy:oy + side, ox:ox + side] = mk
        cv2.arrowedLine(tex, (tex.shape[1] // 2, tex.shape[0] - 8), (tex.shape[1] // 2, oy + side + 8), 60, 2, tipLength=0.4)
        _warp_plane_texture(img, cam, cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR), _card_A(c, up, right, cw, ch, ppm), z)

    if red_zone is not None:
        cx, cy, rw, rh = red_zone
        pw, ph = rw + 50, rh + 60
        tex = np.full((int(ph * ppm), int(pw * ppm), 3), 248, np.uint8)
        x0, y0 = int(25 * ppm), int(30 * ppm)
        cv2.rectangle(tex, (x0, y0), (x0 + int(rw * ppm), y0 + int(rh * ppm)), (60, 30, 225), int(2.5 * ppm))
        # red zone long side along x (as in reference.png) -> card 'up' = -x, w along y
        _warp_plane_texture(img, cam, tex, _card_A(np.array([cx, cy]), up, right, pw, ph, ppm), 0.0)

    # cubes: draw far to near, visible faces only
    size = cfg["cube"]["size_mm"]
    C = cam.center
    order = sorted(cubes, key=lambda c: -np.linalg.norm(np.r_[c[0], c[1], size / 2] - C))
    for (x, y, yaw) in order:
        V = cube_corners(np.array([x, y]), yaw, size)
        faces = [[4, 5, 6, 7]] + [[i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4] for i in range(4)]
        ctr = np.r_[x, y, size / 2]
        drawn = []
        for f in faces:
            F = V[f]
            n = F.mean(0) - ctr
            if np.dot(n, C - F.mean(0)) > 0:  # facing the camera
                drawn.append(F)
        for F in sorted(drawn, key=lambda F: -np.linalg.norm(F.mean(0) - C)):
            top = F[:, 2].min() > size - 1e-6
            g = int(rng.uniform(38, 55)) if top else int(rng.uniform(18, 35))
            _fill_world_poly(img, cam, F, (g, g, g))
        # soft shadow is not modelled on purpose (worst case for thresholding is the cube itself)

    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = np.clip(img.astype(np.float32) + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


def _box_faces(c, cw, ch, z, up, right):
    a, b = right * cw / 2, up * ch / 2
    q = [c - a + b, c + a + b, c + a - b, c - a - b]
    bot = [np.r_[p, 0.0] for p in q]
    top = [np.r_[p, z] for p in q]
    faces = [np.array([bot[i], bot[(i + 1) % 4], top[(i + 1) % 4], top[i]]) for i in range(4)]
    return faces


def sample_cubes(rng, cfg, n, work_poly, red_zone, min_gap=45.0, tries=500):
    """n random cubes inside the work polygon, not overlapping each other / the red-zone paper."""
    from matplotlib.path import Path as MPath

    poly = MPath(work_poly)
    lo, hi = work_poly.min(0), work_poly.max(0)
    out = []
    for _ in range(tries):
        if len(out) == n:
            break
        p = rng.uniform(lo, hi)
        if not poly.contains_point(p, radius=-25):
            continue
        if red_zone is not None:
            cx, cy, rw, rh = red_zone
            if abs(p[0] - cx) < (rh + 60) / 2 + 25 and abs(p[1] - cy) < (rw + 50) / 2 + 25:
                continue
        if any(np.hypot(*(p - np.asarray(v[:2]))) < 60 for v in cfg["markers"]["centers_mm"].values()):
            continue
        if np.hypot(*p) < 110:  # robot base
            continue
        if any(np.hypot(*(p - q[:2])) < min_gap for q in out):
            continue
        out.append((float(p[0]), float(p[1]), float(rng.uniform(-45, 45))))
    return out
