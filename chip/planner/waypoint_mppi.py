"""航点 MPPI：在"喂给冻结的目标条件策略的假目标点"上做采样规划。

动机（12/13，11 组 token 级消融之后）：直接在 token 上搜，候选里缺"稳稳朝目标走"的序列——先验不知道目标，
步态和平衡全靠搜索碰运气。作者的导航 PPO 是目标条件的（观测里有目标相对位置），它自己会把路走稳。
所以把搜索层级抬高：规划器只决定"接下来每 0.5 s 让策略朝哪个点走"，策略负责怎么走，物理仿真按新代价打分。
这和 BFM-Zero 搜任务潜变量 z 的结构相同，不同的是我们搜的是空间航点，并且用物理仿真评估。

每条候选 = Hw 个航点，第 k 个航点在规划起点的航向坐标系里用极坐标 (r_k, θ_k) 表示，r ∈ [r_min, r_max]，
|θ| ≤ θ_max（策略训练时目标总在前方一两米，别给它身后的点）。航点在规划时换算成世界坐标后固定不动。
rollout：每个航点执行 seg_steps 步：obs → 策略动作 → 世界前进 → 累计代价。代价仍针对**真实**目标（加新任务的约束项）。

World 协议在 mppi.World 的基础上多两个方法：
    pose_xy_yaw()               -> (S, 3)  当前骨盆 xy 与航向角（世界系）
    set_goal_override(xy_w)     -> None    把各副本喂给策略的目标改成 xy_w (S, 2)；传 None 恢复真实目标
策略协议：policy_action(obs) -> (S, A)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import torch


@dataclass
class WaypointConfig:
    num_waypoints: int = 3        # Hw：规划多少个航点
    seg_steps: int = 25           # 每个航点执行多少控制步（50 Hz → 0.5 s）；视野 = Hw·seg_steps
    exec_steps: int = 25          # 真实执行第一个航点多少步后重新规划
    num_samples: int = 128
    iters: int = 2
    lam: float = 1.0
    r_min: float = 0.4
    r_max: float = 1.5
    theta_max_deg: float = 90.0
    sigma_r: float = 0.35         # 采样噪声
    sigma_theta_deg: float = 35.0
    elite_carry: int = 2          # 上一次最好的 N 条航点序列（平移一段）原样带入
    done_cost: float = 10.0
    normalize_costs: bool = True
    seed: Optional[int] = None


@dataclass
class WaypointPlanResult:
    waypoint_w: torch.Tensor              # (2,) 要执行的第一个航点（世界坐标）
    plan_w: torch.Tensor                  # (Hw, 2) 最优候选的全部航点（世界坐标）
    costs: torch.Tensor                   # (S,)
    best_cost: float
    mean_cost: float
    ess: float
    best_src: str = "sample"              # sample / elite / straight


class WaypointMPPI:
    def __init__(self, cfg: WaypointConfig, policy_action: Callable[[dict], torch.Tensor], device="cpu"):
        self.cfg = cfg
        self.policy_action = policy_action
        self.device = device
        self.gen = torch.Generator(device="cpu")
        if cfg.seed is not None:
            self.gen.manual_seed(cfg.seed)
        self.mu: Optional[torch.Tensor] = None       # (Hw, 2) 极坐标均值 (r, θ)，航向系
        self.elites_w: Optional[torch.Tensor] = None # (N, Hw, 2) 上次最好的航点序列，世界坐标

    def reset(self):
        self.mu = None
        self.elites_w = None

    # ---- 坐标换算
    @staticmethod
    def _polar_to_world(polar: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        """polar (S, Hw, 2)=(r, θ) 航向系 → 世界 (S, Hw, 2)。航点相对规划起点的位置，不是逐段累积（策略会自己走过去）。"""
        r, th = polar[..., 0], polar[..., 1]
        yaw = pose[:, 2:3]
        ang = yaw + th
        return torch.stack([pose[:, 0:1] + r * torch.cos(ang), pose[:, 1:2] + r * torch.sin(ang)], dim=-1)

    @staticmethod
    def _world_to_polar(xy_w: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        d = xy_w - pose[:, None, :2]
        r = d.norm(dim=-1)
        th = torch.atan2(d[..., 1], d[..., 0]) - pose[:, None, 2]
        th = torch.atan2(torch.sin(th), torch.cos(th))
        return torch.stack([r, th], dim=-1)

    def _clip(self, polar: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        r = polar[..., 0].clamp(c.r_min, c.r_max)
        th = polar[..., 1].clamp(-torch.deg2rad(torch.tensor(c.theta_max_deg)), torch.deg2rad(torch.tensor(c.theta_max_deg)))
        return torch.stack([r, th], dim=-1)

    # ---- 主循环
    @torch.no_grad()
    def plan(self, world, goal_xy_w: torch.Tensor) -> WaypointPlanResult:
        c, S, Hw = self.cfg, self.cfg.num_samples, self.cfg.num_waypoints
        world.reset_to_snapshot(S)
        pose = world.pose_xy_yaw()                              # (S, 3)，所有副本相同
        # 初始均值：径直朝真实目标（r 截到范围内）
        d = goal_xy_w[0] - pose[0, :2]
        dist = float(d.norm())
        straight = torch.tensor([min(max(dist, c.r_min), c.r_max), float(torch.atan2(d[1], d[0]) - pose[0, 2])])
        straight[1] = torch.atan2(torch.sin(straight[1]), torch.cos(straight[1]))
        if self.mu is None:
            self.mu = straight[None].repeat(Hw, 1)
        mu = self.mu.clone()
        sig = torch.tensor([c.sigma_r, torch.deg2rad(torch.tensor(c.sigma_theta_deg)).item()])

        src = torch.zeros(S, dtype=torch.long)                  # 0 sample, 1 elite, 2 straight
        for it in range(c.iters):
            noise = torch.randn(S, Hw, 2, generator=self.gen) * sig
            polar = self._clip(mu[None] + noise)
            n = 0
            # 副本 0：径直朝目标的"策略原生"方案，作为保底
            polar[0] = straight[None].repeat(Hw, 1); src[0] = 2; n = 1
            if self.elites_w is not None and it == 0:
                k = min(self.elites_w.shape[0], S - n)
                polar[n:n + k] = self._clip(self._world_to_polar(self.elites_w[:k].to(pose.device), pose[:k]).cpu())
                src[n:n + k] = 1; n += k
            polar = polar.to(pose.device)
            wps_w = self._polar_to_world(polar, pose)            # (S, Hw, 2)

            world.reset_to_snapshot(S)
            J = torch.zeros(S, device=pose.device)
            dead = torch.zeros(S, dtype=torch.bool, device=pose.device)
            for k in range(Hw):
                world.set_goal_override(wps_w[:, k])
                for _ in range(c.seg_steps):
                    obs = world.prop()
                    a = self.policy_action(obs)
                    cost, done = world.step(a)
                    J = J + torch.where(dead, torch.full_like(cost, c.done_cost), cost)
                    dead = dead | done
            J = J + torch.where(dead, torch.full_like(J, c.done_cost * Hw), world.terminal_cost())
            world.set_goal_override(None)

            Jn = (J - J.min()) / (J.std() + 1e-6) if c.normalize_costs else J
            w = torch.softmax(-Jn / c.lam, dim=0)
            mu = (w[:, None, None] * polar).sum(0).cpu()
            mu = self._clip(mu[None])[0]

        best = int(J.argmin())
        order = J.argsort()
        self.elites_w = wps_w[order[: c.elite_carry]].clone() if c.elite_carry > 0 else None
        # 下次规划的均值：平移一个航点（第一个已执行），末尾补径直
        self.mu = torch.cat([mu[1:], straight[None]], 0) if Hw > 1 else mu
        srcname = {0: "sample", 1: "elite", 2: "straight"}[int(src[best])]
        return WaypointPlanResult(waypoint_w=wps_w[best, 0], plan_w=wps_w[best], costs=J,
                                  best_cost=float(J.min()), mean_cost=float(J.mean()),
                                  ess=float(1.0 / (w * w).sum()), best_src=srcname)
