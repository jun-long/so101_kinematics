"""Second training loss (v7): where the gripper ends up, in mm, through the arm's forward kinematics.

ACT's own loss is the L1 error of the normalized joint commands. A pan error of 1 deg costs the same
everywhere, but moves the grasp point ~1.7 mm at r = 100 mm and ~5 mm at r = 290 mm; v5 missed far
cubes on the arm's right by 15-18 mm with only a 3-6 deg pan error. This loss measures the error
where it matters:

    grasp_mm : |FK(predicted) - FK(target)| of the grasp point, mean over the chunk frames whose
               TARGET grasp point is near the cube (horizontally < RADIUS_MM from the env cube x/y,
               lower than Z_MAX_MM): the way down, the grasp, the start of the lift
    place_mm : the same with the held-cube point (held_offset_tip_mm) near the slot (env slot x/y)

loss = ACT loss (L1 + KL) + LAMBDA * (grasp_mm + place_mm). LAMBDA = 0: training unchanged, the two
distances are only computed and logged (the baseline to compare with).

install() patches lerobot's ACTPolicy.forward (the checkpoints stay plain "act" policies) and adds
grasp_mm / place_mm / fk_frames to the training log; after every eval pass it logs
"eval_parts: l1=... grasp_mm=... place_mm=..." (the line before lerobot's "step N: eval_loss=...").
Used by scripts/train_act_fk.py.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch

from .common import JOINTS, use_kin

use_kin()

ARM = JOINTS[:5]
RADIUS_MM = 20.0
Z_MAX_MM = 40.0


def _skew(k):
    return np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])


class TorchFK(torch.nn.Module):
    """Batched forward kinematics of the SO-101 URDF chain (pickcube.kinematics.SO101): joint angles
    (..., 5) in lerobot degrees -> points (..., 3) in the base frame (mm) for a tip-frame offset."""

    def __init__(self, cfg):
        super().__init__()
        from pickcube.kinematics import SO101

        kin = SO101(cfg)
        fixed, axes, idx = [], [], []
        for j in kin.chain.chain(kin.chain.tip):
            fixed.append(j["T"])
            rev = j["type"] in ("revolute", "continuous")
            axes.append(np.asarray(j["axis"], float) / np.linalg.norm(j["axis"]) if rev else np.zeros(3))
            idx.append(ARM.index(j["name"]) if rev and j["name"] in ARM else -1)
        self.idx = idx
        self.register_buffer("fixed", torch.tensor(np.array(fixed), dtype=torch.float32))
        K = np.array([_skew(a) for a in axes])
        self.register_buffer("K", torch.tensor(K, dtype=torch.float32))
        self.register_buffer("K2", torch.tensor(K @ K, dtype=torch.float32))
        self.register_buffer("offset", torch.tensor(kin.offset, dtype=torch.float32))
        self.register_buffer("grasp_off", torch.tensor(kin.grasp_off[:3] / 1000.0, dtype=torch.float32))
        self.register_buffer("held_off", torch.tensor(kin.held_off[:3] / 1000.0, dtype=torch.float32))

    def forward(self, q_deg: torch.Tensor, point: str = "grasp") -> torch.Tensor:
        sh = q_deg.shape[:-1]
        q = torch.deg2rad(q_deg.reshape(-1, q_deg.shape[-1]).float())
        n = q.shape[0]
        T = torch.eye(4, device=q.device).expand(n, 4, 4)
        eye = torch.eye(3, device=q.device)
        for i, ji in enumerate(self.idx):
            T = T @ self.fixed[i]
            if ji >= 0:
                a = q[:, ji][:, None, None]
                R = eye + torch.sin(a) * self.K[i] + (1 - torch.cos(a)) * self.K2[i]
                T = torch.cat([torch.cat([T[:, :3, :3] @ R, T[:, :3, 3:]], 2), T[:, 3:]], 1)
        off = self.grasp_off if point == "grasp" else self.held_off
        p = (T[:, :3, :3] @ off + T[:, :3, 3]) * 1000.0 - self.offset
        return p.reshape(*sh, 3)


class FKLoss:
    def __init__(self, cfg, stats: dict, lam: float, radius_mm=RADIUS_MM, z_max_mm=Z_MAX_MM):
        self.fk = TorchFK(cfg)
        self.lam = float(lam)
        self.radius, self.zmax = float(radius_mm), float(z_max_mm)
        a, e = stats["action"], stats["observation.environment_state"]
        self.a_mean, self.a_std = torch.tensor(a["mean"][:5]), torch.tensor(a["std"][:5])
        self.e_mean, self.e_std = torch.tensor(e["mean"]), torch.tensor(e["std"])
        self.eval_sum = {}

    def to(self, dev):
        if self.a_mean.device != dev:
            self.fk = self.fk.to(dev)
            self.a_mean, self.a_std, self.e_mean, self.e_std = (t.to(dev) for t in (self.a_mean, self.a_std, self.e_mean, self.e_std))
        return self

    def __call__(self, batch, actions_hat):
        """(grasp_mm, place_mm, n_grasp, n_place) of one batch; batch / actions_hat normalized."""
        self.to(actions_hat.device)
        q_t = batch["action"][..., :5] * self.a_std + self.a_mean  # (B, chunk, 5) degrees
        q_p = actions_hat[..., :5] * self.a_std + self.a_mean
        env = batch["observation.environment_state"] * self.e_std + self.e_mean  # (B, 8)
        valid = ~batch["action_is_pad"]
        out = []
        for point, xy in (("grasp", env[:, None, 0:2]), ("held", env[:, None, 6:8])):
            with torch.no_grad():
                t = self.fk(q_t, point)
                sel = valid & ((t[..., :2] - xy).norm(dim=-1) < self.radius) & (t[..., 2] < self.zmax)
            n = sel.sum()
            if n == 0:
                out += [actions_hat.new_zeros(()), 0]
                continue
            p = self.fk(q_p[sel], point)
            out += [(p - t[sel]).norm(dim=-1).mean(), int(n)]
        return out[0], out[2], out[1], out[3]


_STATE = {}


def install(cfg, stats: dict, lam: float, radius_mm=RADIUS_MM, z_max_mm=Z_MAX_MM):
    """Patch lerobot's ACTPolicy.forward / .train (see the module docstring)."""
    import torch.nn.functional as F
    from lerobot.policies.act.modeling_act import ACTPolicy

    fkl = FKLoss(cfg, stats, lam, radius_mm, z_max_mm)
    _STATE["fk"] = fkl

    def forward(self, batch):
        if self.config.image_features:
            batch = dict(batch)
            batch["observation.images"] = [batch[k] for k in self.config.image_features]
        actions_hat, (mu_hat, log_sigma_x2_hat) = self.model(batch)
        abs_err = F.l1_loss(batch["action"], actions_hat, reduction="none")
        valid_mask = ~batch["action_is_pad"].unsqueeze(-1)
        l1_loss = (abs_err * valid_mask).sum() / (valid_mask.sum() * abs_err.shape[-1]).clamp_min(1)
        loss = l1_loss
        loss_dict = {"l1_loss": l1_loss.item()}
        if self.config.use_vae and log_sigma_x2_hat is not None:
            kld = (-0.5 * (1 + log_sigma_x2_hat - mu_hat.pow(2) - log_sigma_x2_hat.exp())).sum(-1).mean()
            loss_dict["kld_loss"] = kld.item()
            loss = loss + kld * self.config.kl_weight
        if fkl.lam > 0 and self.training:
            g, p, ng, npl = fkl(batch, actions_hat)
        else:
            with torch.no_grad():
                g, p, ng, npl = fkl(batch, actions_hat)
        if fkl.lam > 0:
            loss = loss + fkl.lam * (g + p)
        if ng:  # batches without such frames are not averaged in as 0
            loss_dict["grasp_mm"] = g.item()
        if npl:
            loss_dict["place_mm"] = p.item()
        if not self.training:  # eval pass: frame-weighted sums, logged when training resumes
            s = fkl.eval_sum
            for k, v, w in (("l1", l1_loss.item(), 1), ("grasp_mm", g.item() * ng, ng), ("place_mm", p.item() * npl, npl)):
                s[k] = s.get(k, 0.0) + v
                s["n_" + k] = s.get("n_" + k, 0) + w
        return loss, loss_dict

    orig_train = ACTPolicy.train

    def train(self, mode=True):
        s = fkl.eval_sum
        if mode and s:
            parts = " ".join(f"{k}={s[k] / max(s['n_' + k], 1):.4f}" for k in ("l1", "grasp_mm", "place_mm"))
            logging.info(f"eval_parts: {parts}")
            s.clear()
        return orig_train(self, mode)

    ACTPolicy.forward = forward
    ACTPolicy.train = train
    print(f"fk_loss: lambda={fkl.lam} radius_mm={fkl.radius} z_max_mm={fkl.zmax}")
    return fkl


def load_stats(dataset_root) -> dict:
    return json.loads((Path(dataset_root) / "meta" / "stats.json").read_text())
