"""ArUco view calibration, black-cube detection and pixel -> robot base frame.

座標: base frame (mm)。不需要相機內參，三種方法:

* "homography" : 4 個 marker 都平貼桌面 -> 只有桌面 (z=0) 的 3x3 H。
                 方塊頂面在 z=30 mm，會有視差 (parallax) 誤差，模擬會量出有多大。
* "selfcal"    : 同樣只用平面 marker，但從 H 反推焦距 (Zhang 的 r1.r2=0 條件)，得到完整
                 投影矩陣 P，再修正方塊高度造成的視差。相機幾乎正上方往下看時會退化 -> 用 fallback 焦距。
* "dlt"        : 至少一個 marker 墊高 (非共面)，直接用 DLT 解 3x4 投影矩陣 P，完全不需要內參，
                 任何高度的平面都能精確對應。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

P0_VIEW = Path(__file__).resolve().parents[1] / "config" / "p0_view.json"


# ----------------------------------------------------------------------------- markers
def aruco_dict(cfg: dict):
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["markers"]["dictionary"]))


def detect_markers(img: np.ndarray, cfg: dict) -> dict[int, np.ndarray]:
    """{id: (4, 2) corners in aruco order TL, TR, BR, BL} for the ids listed in the config."""
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(aruco_dict(cfg), params)
    corners, ids, _ = det.detectMarkers(img)
    wanted = {int(k) for k in cfg["markers"]["centers_mm"]}
    out = {}
    if ids is not None:
        for c, i in zip(corners, ids.ravel()):
            if int(i) in wanted:
                out[int(i)] = c.reshape(4, 2).astype(np.float64)
    return out


def marker_frame(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """ArUco 'up' and 'right' directions of the printed markers in the robot base frame.
    cfg up_dir is given in the marker frame; base_yaw_deg rotates the marker frame w.r.t. the base."""
    up = np.asarray(cfg["markers"]["up_dir"], np.float64)
    th = -np.deg2rad(cfg["markers"].get("base_yaw_deg", 0.0))
    up = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ up
    up /= np.linalg.norm(up)
    right = np.array([up[1], -up[0]])  # up rotated -90 deg (seen from above)
    return up, right


def marker_world_corners(cfg: dict) -> dict[int, np.ndarray]:
    """{id: (4, 3)} world corners in aruco order TL, TR, BR, BL."""
    s = cfg["markers"]["size_mm"] / 2
    up, right = marker_frame(cfg)
    out = {}
    for k, v in cfg["markers"]["centers_mm"].items():
        c = np.asarray(v[:2], np.float64)
        z = float(v[2]) if len(v) > 2 else 0.0
        pts = [c + up * s - right * s, c + up * s + right * s, c - up * s + right * s, c - up * s - right * s]
        out[int(k)] = np.array([[p[0], p[1], z] for p in pts])
    return out


# ----------------------------------------------------------------------------- calibration
@dataclass
class ViewCalib:
    method: str
    H0: np.ndarray  # world (x, y, 1) on z=0  ->  pixel
    P: np.ndarray | None = None  # 3x4 world -> pixel (None for pure homography)
    reproj_px: float = 0.0
    info: dict = field(default_factory=dict)

    def plane_H(self, z: float) -> np.ndarray:
        """3x3 mapping (x, y, 1) on the horizontal plane at height z -> pixel."""
        if self.P is None:
            return self.H0  # homography only knows the table plane
        p = self.P
        return np.column_stack([p[:, 0], p[:, 1], z * p[:, 2] + p[:, 3]])

    def px_to_world(self, uv: np.ndarray, z: float = 0.0) -> np.ndarray:
        uv = np.atleast_2d(np.asarray(uv, np.float64))
        Hi = np.linalg.inv(self.plane_H(z))
        q = (Hi @ np.column_stack([uv, np.ones(len(uv))]).T).T
        xy = q[:, :2] / q[:, 2:3]
        return np.column_stack([xy, np.full(len(xy), z if self.P is not None else 0.0)])

    def world_to_px(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, np.float64))
        if self.P is None:
            q = (self.H0 @ np.column_stack([X[:, :2], np.ones(len(X))]).T).T
        else:
            q = (self.P @ np.column_stack([X, np.ones(len(X))]).T).T
        return q[:, :2] / q[:, 2:3]

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "H0_world_to_px": self.H0.tolist(),
            "P_world_to_px": None if self.P is None else self.P.tolist(),
            "reproj_px": self.reproj_px,
            "info": self.info,
        }


def _correspondences(markers_px: dict[int, np.ndarray], cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    world = marker_world_corners(cfg)
    ids = sorted(set(markers_px) & set(world))
    if len(ids) < 3:
        raise RuntimeError(f"Need >= 3 markers, saw {sorted(markers_px)}")
    W = np.concatenate([world[i] for i in ids])
    U = np.concatenate([markers_px[i] for i in ids])
    return W, U


def _normalize(pts: np.ndarray) -> np.ndarray:
    c = pts.mean(0)
    s = np.sqrt(pts.shape[1]) / np.mean(np.linalg.norm(pts - c, axis=1))
    T = np.eye(pts.shape[1] + 1)
    T[:-1, :-1] *= s
    T[:-1, -1] = -s * c
    return T


def _dlt_P(W: np.ndarray, U: np.ndarray) -> np.ndarray:
    Tw, Tu = _normalize(W), _normalize(U)
    Wn = (Tw @ np.column_stack([W, np.ones(len(W))]).T).T
    Un = (Tu @ np.column_stack([U, np.ones(len(U))]).T).T
    A = []
    for X, u in zip(Wn, Un):
        A.append(np.r_[np.zeros(4), -u[2] * X, u[1] * X])
        A.append(np.r_[u[2] * X, np.zeros(4), -u[0] * X])
    _, _, Vt = np.linalg.svd(np.asarray(A))
    P = np.linalg.inv(Tu) @ Vt[-1].reshape(3, 4) @ Tw

    def resid(p):
        q = (p.reshape(3, 4) @ np.column_stack([W, np.ones(len(W))]).T).T
        return (q[:, :2] / q[:, 2:3] - U).ravel()

    P = least_squares(resid, (P / np.linalg.norm(P)).ravel(), method="lm").x.reshape(3, 4)
    return P


def focal_from_H(H: np.ndarray, cx: float, cy: float) -> float | None:
    """Focal length from a plane homography (principal point at the image center, square pixels)."""
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], np.float64)
    G = T @ H
    h1, h2 = G[:, 0], G[:, 1]
    ests = []
    den = h1[2] * h2[2]
    if abs(den) > 1e-12:
        v = -(h1[0] * h2[0] + h1[1] * h2[1]) / den
        if v > 0:
            ests.append(np.sqrt(v))
    den = h2[2] ** 2 - h1[2] ** 2
    if abs(den) > 1e-12:
        v = (h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2) / den
        if v > 0:
            ests.append(np.sqrt(v))
    ests = [f for f in ests if 150 < f < 5000]
    return float(np.median(ests)) if ests else None


def _selfcal_P(H: np.ndarray, W: np.ndarray, U: np.ndarray, size: tuple[int, int], fallback_hfov: float):
    w, h = size
    cx, cy = w / 2, h / 2
    f = focal_from_H(H, cx, cy)
    degenerate = f is None
    if degenerate:
        f = (w / 2) / np.tan(np.deg2rad(fallback_hfov) / 2)
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    B = np.linalg.inv(K) @ H
    lam = 2.0 / (np.linalg.norm(B[:, 0]) + np.linalg.norm(B[:, 1]))
    if B[2, 2] * lam < 0:
        lam = -lam
    r1, r2, t = lam * B[:, 0], lam * B[:, 1], lam * B[:, 2]
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    Uu, _, Vt = np.linalg.svd(R)
    R = Uu @ Vt
    rvec, _ = cv2.Rodrigues(R)
    # refine f, R, t on all corners (f free only if not degenerate)
    def resid(p):
        ff = p[0] if not degenerate else f
        Kk = np.array([[ff, 0, cx], [0, ff, cy], [0, 0, 1]])
        proj, _ = cv2.projectPoints(W, p[1:4], p[4:7], Kk, None)
        return (proj.reshape(-1, 2) - U).ravel()

    x0 = np.r_[f, rvec.ravel(), t]
    lo = np.r_[150.0, np.full(6, -np.inf)]
    hi = np.r_[3000.0, np.full(6, np.inf)]
    x0[0] = np.clip(x0[0], 151.0, 2999.0)
    p = least_squares(resid, x0, bounds=(lo, hi)).x
    if not degenerate:
        f = p[0]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    R, _ = cv2.Rodrigues(p[1:4])
    P = K @ np.column_stack([R, p[4:7]])
    return P, {"focal_px": float(f), "focal_degenerate": degenerate, "camera_center_mm": (-R.T @ p[4:7]).tolist()}


def calibrate_view(
    markers_px: dict[int, np.ndarray],
    cfg: dict,
    method: str = "auto",
    image_size: tuple[int, int] = (640, 480),
    fallback_hfov: float = 60.0,
) -> ViewCalib:
    W, U = _correspondences(markers_px, cfg)
    coplanar = np.ptp(W[:, 2]) < 1.0
    if method == "auto":
        method = "selfcal" if coplanar else "dlt"  # selfcal beat plain homography in the simulation
    if method == "dlt":
        if coplanar:
            raise RuntimeError("DLT needs at least one raised marker (non-coplanar points).")
        P = _dlt_P(W, U)
        H0 = P[:, [0, 1, 3]]
        calib = ViewCalib("dlt", H0, P)
    else:
        if not coplanar:
            raise RuntimeError(f"{method} assumes all markers lie on the table (z equal).")
        z0 = W[0, 2]
        H, _ = cv2.findHomography(W[:, :2], U, 0)
        if z0 != 0:
            raise RuntimeError("Flat markers must have z = 0.")
        if method == "homography":
            calib = ViewCalib("homography", H)
        elif method == "selfcal":
            P, info = _selfcal_P(H, W, U, image_size, fallback_hfov)
            calib = ViewCalib("selfcal", P[:, [0, 1, 3]], P, info=info)
        else:
            raise ValueError(method)
    calib.reproj_px = float(np.mean(np.linalg.norm(calib.world_to_px(W) - U, axis=1)))
    return calib


def fixed_view(cfg: dict, method: str = "selfcal", image_size: tuple[int, int] = (640, 480)) -> ViewCalib:
    """The view calibration of the P0 camera position (config/p0_view.json), the same for every photo:
    what the programs use with --no-calibrate. Right only while the camera stands exactly at P0."""
    d = json.loads(P0_VIEW.read_text())
    if tuple(d["image_size"]) != tuple(image_size):
        raise RuntimeError(f"fixed P0 view is for {d['image_size']} images, this one is {list(image_size)}")
    mk = {int(k): np.asarray(v, np.float64) for k, v in d["markers_px"].items()}
    calib = calibrate_view(mk, cfg, method, tuple(image_size))
    calib.method = f"fixed P0 ({calib.method})"
    return calib


def homography_new_to_basic(markers_new: dict, markers_basic: dict) -> np.ndarray:
    """Image-to-image H (new camera pixel -> basic camera pixel) from shared marker corners.
    Only valid for points on the table plane."""
    ids = sorted(set(markers_new) & set(markers_basic))
    a = np.concatenate([markers_new[i] for i in ids])
    b = np.concatenate([markers_basic[i] for i in ids])
    H, _ = cv2.findHomography(a, b, 0)
    return H


# ----------------------------------------------------------------------------- work area / red zone
def work_polygon_world(cfg: dict) -> np.ndarray:
    """Quad of the marker centers grown outward by half a marker + work_area_margin_mm (cubes may
    lie between the markers or slightly beyond them). (N, 2) mm, counter-clockwise."""
    pts = np.float32([v[:2] for v in cfg["markers"]["centers_mm"].values()])
    hull = cv2.convexHull(pts).reshape(-1, 2).astype(np.float64)
    if cv2.contourArea(hull.astype(np.float32), oriented=True) < 0:
        hull = hull[::-1]
    d = -(cfg["markers"]["size_mm"] / 2 + cfg["cube"]["work_area_margin_mm"])  # negative = outward
    n = len(hull)
    lines = []
    for i in range(n):
        p, q = hull[i], hull[(i + 1) % n]
        e = (q - p) / np.linalg.norm(q - p)
        nrm = np.array([-e[1], e[0]])
        if np.dot(hull.mean(0) - p, nrm) < 0:
            nrm = -nrm
        lines.append((p + nrm * d, e))
    out = []
    for i in range(n):
        (p1, e1), (p2, e2) = lines[i - 1], lines[i]
        s_ = np.linalg.solve(np.column_stack([e1, -e2]), p2 - p1)
        out.append(p1 + s_[0] * e1)
    return np.array(out)


def marker_masks_px(cfg: dict, calib: "ViewCalib", grow_mm: float = 10.0) -> list[np.ndarray]:
    """Image polygons of the black marker squares (grown), excluded from cube detection."""
    out = []
    for c in marker_world_corners(cfg).values():
        ctr = c.mean(0)
        g = ctr + (c - ctr) * (1 + 2 * grow_mm / cfg["markers"]["size_mm"])
        out.append(calib.world_to_px(g))
    return out


def detect_red_zone(img: np.ndarray, calib: ViewCalib, expected_xy=None, max_dist_mm: float = 80.0,
                    size_mm=(100.0, 50.0), min_area_px: int = 300):
    """Red rectangle outline -> (center_world (3,), polygon_px (N,2)) or None.
    Red cables on the arm are also red: candidates must be about the expected size (world area) and,
    when expected_xy is given, near it."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, (0, 90, 60), (10, 255, 255)) | cv2.inRange(hsv, (165, 90, 60), (180, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    want_area = size_mm[0] * size_mm[1]
    best = None
    for c in cnts:
        hull = cv2.convexHull(c).reshape(-1, 2).astype(np.float64)
        if cv2.contourArea(hull.astype(np.float32)) < min_area_px:
            continue
        world = calib.px_to_world(hull, 0.0)[:, :2]
        area = cv2.contourArea(world.astype(np.float32))
        if not 0.4 * want_area < area < 2.0 * want_area:
            continue
        M = cv2.moments(world.astype(np.float32))
        center = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"], 0.0])
        d = 0.0 if expected_xy is None else float(np.hypot(*(center[:2] - np.asarray(expected_xy))))
        if d > max_dist_mm:
            continue
        score = d + abs(area - want_area) / want_area * 50
        if best is None or score < best[0]:
            best = (score, center, hull)
    return None if best is None else (best[1], best[2])


# ----------------------------------------------------------------------------- cubes
@dataclass
class CubeDetection:
    centroid_px: np.ndarray
    contour_px: np.ndarray
    area_px: float
    xyz: np.ndarray | None = None  # cube center, base frame mm
    yaw_deg: float | None = None  # in [-45, 45)


def cube_corners(center_xy: np.ndarray, yaw_deg: float, size: float) -> np.ndarray:
    """(8, 3) corners of a cube standing on the table."""
    s = size / 2
    c, si = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
    R = np.array([[c, -si], [si, c]])
    sq = np.array([[-s, -s], [s, -s], [s, s], [-s, s]]) @ R.T + center_xy
    return np.vstack([np.column_stack([sq, np.zeros(4)]), np.column_stack([sq, np.full(4, size)])])


def _poly_centroid(poly: np.ndarray) -> np.ndarray:
    M = cv2.moments(poly.astype(np.float32))
    return np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])


def detect_cubes(img: np.ndarray, calib: ViewCalib, cfg: dict, exclude_px: list[np.ndarray] = ()):
    cc = cfg["cube"]
    size = cc["size_mm"]
    h, w = img.shape[:2]
    poly = calib.world_to_px(np.column_stack([work_polygon_world(cfg), np.zeros(4)]))
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(poly).astype(np.int32)], 255)
    for ex in list(exclude_px) + marker_masks_px(cfg, calib):
        cv2.fillPoly(mask, [np.round(ex).astype(np.int32)], 0)
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    vals = gray[mask > 0]
    otsu, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = min(otsu, cc["max_gray"])
    binm = ((gray < thr) & (mask > 0)).astype(np.uint8) * 255
    binm = cv2.morphologyEx(binm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binm = cv2.morphologyEx(binm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(binm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    dets = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < 20:
            continue
        M = cv2.moments(c)
        cen = np.array([M["m10"] / M["m00"], M["m01"] / M["m00"]])
        # expected image area of the cube's footprint at this place
        xy = calib.px_to_world(cen, 0.0)[0, :2]
        sq = cube_corners(xy, 0, size)[:4]
        exp_area = cv2.contourArea(calib.world_to_px(sq).astype(np.float32))
        ratio = area / max(exp_area, 1)
        (_, _), (rw, rh), _ = cv2.minAreaRect(c)
        fill = area / max(rw * rh, 1)
        if cc["min_area_ratio"] <= ratio <= cc["max_area_ratio"] and fill >= cc["min_fill"]:
            dets.append(CubeDetection(cen, c.reshape(-1, 2).astype(np.float64), area))
    return dets, binm, thr


def localize_cube(det: CubeDetection, calib: ViewCalib, cfg: dict, img_shape) -> CubeDetection:
    size = cfg["cube"]["size_mm"]
    if calib.P is None:
        # pure table homography: the blob is treated as if it lay on the table (parallax not corrected)
        xy = calib.px_to_world(det.centroid_px, 0.0)[0, :2]
        wc = calib.px_to_world(det.contour_px, 0.0)[:, :2]
        yaw = cv2.minAreaRect(wc.astype(np.float32))[2]
        det.xyz = np.r_[xy, size / 2]
        det.yaw_deg = ((yaw + 45) % 90) - 45
        return det

    # full projection: fit the projected cube silhouette to the blob
    h, w = img_shape[:2]
    blob = np.zeros((h, w), np.uint8)
    cv2.fillPoly(blob, [np.round(det.contour_px).astype(np.int32)], 1)
    x0, y0, bw, bh = cv2.boundingRect(det.contour_px.astype(np.int32))
    pad = 20
    sl = (slice(max(0, y0 - pad), y0 + bh + pad), slice(max(0, x0 - pad), x0 + bw + pad))
    blob_c = blob[sl]
    off = np.array([sl[1].start, sl[0].start])

    def silhouette(xy, yaw):
        p = calib.world_to_px(cube_corners(xy, yaw, size))
        return cv2.convexHull(p.astype(np.float32)).reshape(-1, 2).astype(np.float64)

    def iou(xy, yaw):
        m = np.zeros_like(blob_c)
        cv2.fillPoly(m, [np.round(silhouette(xy, yaw) - off).astype(np.int32)], 1)
        inter = np.logical_and(m, blob_c).sum()
        return inter / max(np.logical_or(m, blob_c).sum(), 1)

    xy = calib.px_to_world(det.centroid_px, size / 2)[0, :2]
    yaw = 0.0
    for _ in range(3):
        for _ in range(8):  # centroid matching on the mid plane
            pred = _poly_centroid(silhouette(xy, yaw))
            d = calib.px_to_world(det.centroid_px, size / 2)[0, :2] - calib.px_to_world(pred, size / 2)[0, :2]
            xy = xy + d
            if np.linalg.norm(d) < 0.05:
                break
        yaws = np.arange(-45, 45, 1.0)
        scores = [iou(xy, a) for a in yaws]
        yaw = float(yaws[int(np.argmax(scores))])
    det.xyz = np.r_[xy, size / 2]
    det.yaw_deg = yaw
    return det


def robot_mask_px(kin, q: dict, calib: ViewCalib, radius_mm: float = 45.0, n: int = 12,
                  tip_radius_mm: float = 25.0) -> list[np.ndarray]:
    """Image polygons covering the arm in pose q (FK chain with its real heights when calib has P,
    projected straight down to the table otherwise), so black servos are not taken for cubes.
    The last segment (wrist -> fingertips) is slim, so it gets a smaller radius: a cube lying right
    next to the parked fingers must not be masked away."""
    pts = kin.fk_points(q)["chain"]
    dense, rad = [], []
    for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        last = i == len(pts) - 2
        for t in np.linspace(0, 1, n):
            dense.append(a + (b - a) * t)
            rad.append(radius_mm + (tip_radius_mm - radius_mm) * t if last else radius_mm)
    dense = np.array(dense)
    if calib.P is None:
        dense[:, 2] = 0.0
    polys = []
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    for p, r in zip(dense, rad):
        ring = np.column_stack([p[0] + r * np.cos(ang), p[1] + r * np.sin(ang), np.full(12, p[2])])
        polys.append(cv2.convexHull(calib.world_to_px(ring).astype(np.float32)).reshape(-1, 2).astype(np.float64))
    return polys
