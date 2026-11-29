"""二维质点玩具世界，用来离线验证 TokenMPPI（不需要 GPU / IsaacLab）。

- 状态：位置 (x, y) 和上一步速度 (vx, vy)。
- token k ∈ [0, K)：朝第 k 个方向（均匀分布在 360°）走 speed 米。
- "先验"：一个手写的动量先验——偏好和上一步方向接近的 token（模拟"动作要连贯"）。
- 代价：到目标的距离（阶段+终端）、撞到圆形障碍 → done（相当于摔倒）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch


@dataclass
class ToyWorldCfg:
    num_tokens: int = 16
    speed: float = 0.05
    goal: tuple[float, float] = (1.0, 0.0)
    obstacles: list[tuple[float, float, float]] = field(default_factory=lambda: [(0.5, 0.0, 0.18)])   # (cx, cy, r)
    history: int = 5
    dist_weight: float = 1.0
    momentum_sharpness: float = 2.0   # 先验：logit = sharpness · cos(角差)


class ToyWorld:
    """实现 chip.planner.mppi.World 协议。prop = [x, y, vx, vy, gx - x, gy - y]（6 维）。"""

    PROP_DIM = 6

    def __init__(self, cfg: ToyWorldCfg, device="cpu"):
        self.cfg = cfg
        self.device = torch.device(device)
        K = cfg.num_tokens
        ang = torch.arange(K, device=self.device) * (2 * math.pi / K)
        self.dirs = torch.stack([ang.cos(), ang.sin()], -1) * cfg.speed          # (K, 2)
        self.goal = torch.tensor(cfg.goal, device=self.device)
        self.obs = torch.tensor(cfg.obstacles, device=self.device).view(-1, 3)
        # 真实世界状态（1 个）
        self.real_pos = torch.zeros(2, device=self.device)
        self.real_vel = torch.zeros(2, device=self.device)
        self.real_hist = torch.zeros(cfg.history, self.PROP_DIM, device=self.device)
        self._sync_real_hist()
        # 想象副本
        self.pos = self.vel = self.hist = None

    # ---- 真实世界 ----
    def _prop_of(self, pos, vel):
        return torch.cat([pos, vel, self.goal - pos], -1)

    def _sync_real_hist(self):
        self.real_hist = self._prop_of(self.real_pos, self.real_vel)[None].repeat(self.cfg.history, 1)

    def real_step(self, token: torch.Tensor) -> tuple[float, bool]:
        v = self.dirs[token]
        self.real_pos = self.real_pos + v
        self.real_vel = v
        self.real_hist = torch.cat([self.real_hist[1:], self._prop_of(self.real_pos, self.real_vel)[None]], 0)
        return float((self.real_pos - self.goal).norm()), bool(self._hit(self.real_pos[None])[0])

    def real_dist(self) -> float:
        return float((self.real_pos - self.goal).norm())

    # ---- World 协议 ----
    def reset_to_snapshot(self, S: int) -> None:
        self.pos = self.real_pos[None].repeat(S, 1).clone()
        self.vel = self.real_vel[None].repeat(S, 1).clone()
        self.hist = self.real_hist[None].repeat(S, 1, 1).clone()

    def prop_hist(self) -> torch.Tensor:
        return self.hist

    def prop(self) -> torch.Tensor:
        return self.hist[:, -1]

    def _hit(self, pos: torch.Tensor) -> torch.Tensor:
        d = (pos[:, None, :] - self.obs[None, :, :2]).norm(dim=-1)                 # (S, O)
        return (d < self.obs[None, :, 2]).any(-1)

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """actions = 速度向量 (S, 2)（解码器的输出）。"""
        self.pos = self.pos + actions
        self.vel = actions
        self.hist = torch.cat([self.hist[:, 1:], self._prop_of(self.pos, self.vel)[:, None]], 1)
        cost = self.cfg.dist_weight * (self.pos - self.goal).norm(dim=-1)
        return cost, self._hit(self.pos)

    def terminal_cost(self) -> torch.Tensor:
        return 5.0 * (self.pos - self.goal).norm(dim=-1)

    # ---- 先验 & 解码器（给 TokenMPPI 的两个回调） ----
    def prior_logits(self, prop_hist: torch.Tensor) -> torch.Tensor:
        """动量先验：上一步速度方向与各 token 方向的余弦 × sharpness；静止时均匀。"""
        v = prop_hist[:, -1, 2:4]
        n = v.norm(dim=-1, keepdim=True)
        u = torch.where(n > 1e-8, v / n.clamp(min=1e-8), torch.zeros_like(v))
        d = self.dirs / self.cfg.speed
        return self.cfg.momentum_sharpness * (u @ d.T)                               # (S, K)

    def decode(self, prop: torch.Tensor, token: torch.Tensor) -> torch.Tensor:
        return self.dirs[token]
