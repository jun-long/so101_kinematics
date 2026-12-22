"""Forward kinematics straight from the official SO-101 URDF (so101_new_calib.urdf), numpy only.

so101_new_calib.urdf is built so that its joint zero = lerobot's calibrated zero, and joint angles
are lerobot degrees converted to radians (that is how lerobot's own RobotKinematics uses it).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URDF = ROOT / "assets" / "so101" / "so101_new_calib.urdf"


# 【FK 工具】URDF 的 roll/pitch/yaw (rad) -> 3x3 旋轉矩陣 (Rz·Ry·Rx)
def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


# 【FK 工具】繞任意軸 axis 轉 a (rad) 的旋轉矩陣 (Rodrigues 公式)；關節轉動就是用這個
def _axis_angle(axis, a):
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class URDFChain:
    def __init__(self, urdf: str | Path = DEFAULT_URDF, base="base_link", tip="gripper_frame_link"):
        root = ET.parse(str(urdf)).getroot()
        by_child = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            ax = j.find("axis")
            lim = j.find("limit")
            # 每個關節記下：父連桿、固定的安裝位姿 T (URDF origin)、轉軸 axis。
            # 用「子連桿」當 key，之後才能從夾爪一路往回找到底座
            by_child[j.find("child").get("link")] = {
                "name": j.get("name"), "type": j.get("type"), "parent": j.find("parent").get("link"),
                "T": self._T(_rpy(*rpy), np.array(xyz)),
                "axis": [float(v) for v in ax.get("xyz").split()] if ax is not None else [0, 0, 1],
                "limit": (float(lim.get("lower")), float(lim.get("upper"))) if lim is not None and lim.get("lower") else None,
            }
        self.by_child = by_child
        self.chains = {}
        self.base = base
        self.tip = tip

    @staticmethod
    def _T(R, p):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        return T

    def chain(self, link):
        if link not in self.chains:
            # 從 link 往父連桿走到 base，再反轉成「底座 -> link」的順序
            c, cur = [], link
            while cur != self.base:
                j = self.by_child[cur]
                c.append(j)
                cur = j["parent"]
            self.chains[link] = c[::-1]
        return self.chains[link]

    def fk(self, q_deg: dict[str, float], link: str | None = None) -> np.ndarray:
        """4x4 pose of `link` (default: tip) in base_link, meters. q in lerobot degrees."""
        # 正向運動學：從底座開始，依序乘上每個關節的
        #   (固定安裝位姿) × (繞關節軸轉 q 度)
        # 乘完就是 link 在底座座標的 4x4 位姿 (單位 m)
        T = np.eye(4)
        for j in self.chain(link or self.tip):
            T = T @ j["T"]
            if j["type"] in ("revolute", "continuous"):
                T = T @ self._T(_axis_angle(j["axis"], np.deg2rad(q_deg.get(j["name"], 0.0))), np.zeros(3))
        return T

    def joint_points(self, q_deg: dict[str, float]) -> list[np.ndarray]:
        """Origins of every joint frame on the way to the tip (for drawing), meters."""
        pts, T = [np.zeros(3)], np.eye(4)
        for j in self.chain(self.tip):
            T = T @ j["T"]
            if j["type"] in ("revolute", "continuous"):
                T = T @ self._T(_axis_angle(j["axis"], np.deg2rad(q_deg.get(j["name"], 0.0))), np.zeros(3))
            pts.append(T[:3, 3].copy())
        return pts
