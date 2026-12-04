"""IsaacLab 里的"想象世界"：让 TokenMPPI 用 S 个并行 G1 做前向模拟。

用法（仅在 IsaacLab 进程里 import）：
    env = gym.make("Chip-G1-Imitation-Walk-v0", cfg=env_cfg)      # num_envs = S，early_termination 关
    world = IsaacNavWorld(env.unwrapped, goal_xy=(3.0, 0.0), history=5)
    planner = TokenMPPI(cfg, prior_fn, decode_fn, K, device)
    world.reset_real(); ...
    res = planner.plan(world)            # 内部：reset_to_snapshot → S 份想象 → 代价
    world.real_step(decode(prop, res.token))

约定：
- 所有 S 个环境**始终**保存同一个"真实"状态；规划时各自发散，规划完 reset_to_snapshot 把它们拉回来。
  这样真实步只要对全部环境施加同一个动作，不需要单独的"真实环境"。
- 本体观测 = 模仿环境 obs 的前 PROP_DIM 维，和 Stage I/II 训练时完全一致。
- 代价（每步）= w_goal · 到目标的水平距离 + w_head · (1 - cos 朝向差) + w_vel · |速度-期望速度|；
  done = 骨盆高度 < 0.45 m 或 躯干倾角 > 60°（摔倒）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from chip.envs.isaaclab.imitation_env import PROP_DIM, G1ImitationEnv
from chip.envs.rewards import quat_rotate_inverse


@dataclass
class NavCost:
    goal_weight: float = 1.0
    heading_weight: float = 0.3
    speed_weight: float = 0.2
    target_speed: float = 0.8        # m/s，接近目标时自动降为 0
    slow_radius: float = 0.6
    terminal_scale: float = 10.0
    fall_height: float = 0.45
    fall_tilt_deg: float = 60.0


class IsaacNavWorld:
    def __init__(self, env: G1ImitationEnv, goal_xy=(3.0, 0.0), history: int = 5, cost: NavCost | None = None):
        self.env = env
        self.S = env.num_envs
        self.device = env.device
        self.H = history
        self.cost = cost or NavCost()
        self.goal = torch.tensor(goal_xy, device=self.device, dtype=torch.float32)
        self.dt = env.cfg.sim.dt * env.cfg.decimation
        self.hist = torch.zeros(self.S, history, PROP_DIM, device=self.device)
        self._snap = None

    # ------------------------------------------------------------------ 基本量
    def _proprio(self) -> torch.Tensor:
        return self.env._get_observations()["policy"][:, :PROP_DIM]

    def _pelvis_xy(self) -> torch.Tensor:
        return (self.env.robot.data.root_pos_w - self.env.scene.env_origins)[:, :2]

    def _heading(self) -> torch.Tensor:
        """基座 x 轴在世界 xy 平面的朝向角。"""
        q = self.env.robot.data.root_quat_w                      # wxyz
        w, x, y, z = q.unbind(-1)
        fx = 1 - 2 * (y * y + z * z)
        fy = 2 * (x * y + w * z)
        return torch.atan2(fy, fx)

    def _fallen(self) -> torch.Tensor:
        d = self.env.robot.data
        q = d.root_quat_w
        w, x, y, z = q.unbind(-1)
        up_z = 1 - 2 * (x * x + y * y)
        tilt = torch.rad2deg(torch.acos(up_z.clamp(-1, 1)))
        return (d.root_pos_w[:, 2] < self.cost.fall_height) | (tilt > self.cost.fall_tilt_deg)

    def _physics_step(self, actions: torch.Tensor) -> None:
        """绕开 DirectRLEnv.step 的重置/奖励逻辑，只推进物理。"""
        env = self.env
        env._pre_physics_step(actions)
        for _ in range(env.cfg.decimation):
            env._apply_action()
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(dt=env.physics_dt)

    def _push_hist(self) -> None:
        self.hist = torch.cat([self.hist[:, 1:], self._proprio()[:, None]], 1)

    def _stage_cost(self) -> torch.Tensor:
        c = self.cost
        xy = self._pelvis_xy()
        delta = self.goal[None] - xy
        dist = delta.norm(dim=-1)
        goal_dir = torch.atan2(delta[:, 1], delta[:, 0])
        head_err = 1 - torch.cos(goal_dir - self._heading())
        v = self.env.robot.data.root_lin_vel_w[:, :2]
        v_along = (v * delta / dist.clamp(min=1e-6)[:, None]).sum(-1)
        want = c.target_speed * (dist / c.slow_radius).clamp(max=1.0)
        return c.goal_weight * dist + c.heading_weight * head_err + c.speed_weight * (v_along - want).abs()

    # ------------------------------------------------------------------ 真实世界
    def reset_real(self, clip_start: bool = True) -> None:
        """用模仿环境自带的重置把全部环境放到同一条参考片段的起点（站姿合理），然后清历史。"""
        self.env.cfg.reset_time_mode = "start"
        self.env._reset_idx(None)
        self.env.scene.write_data_to_sim()
        self.env.sim.step(render=False)
        self.env.scene.update(dt=self.env.physics_dt)
        p = self._proprio()
        self.hist = p[:, None].repeat(1, self.H, 1)
        self.take_snapshot()

    def real_step(self, action: torch.Tensor) -> dict:
        """所有环境执行同一个动作（action: (A,) 或 (S, A)），然后更新快照。"""
        if action.dim() == 1:
            action = action[None].expand(self.S, -1)
        if self._snap is not None:
            self.reset_to_snapshot(self.S)          # 规划结束时各环境停在想象的终点，必须先拉回真实状态
        self._physics_step(action)
        self._push_hist()
        self.take_snapshot()
        xy = self._pelvis_xy()[0]
        return {"dist": float((self.goal - xy).norm()), "fallen": bool(self._fallen()[0]),
                "xy": xy.detach().cpu(), "height": float(self.env.robot.data.root_pos_w[0, 2])}

    def take_snapshot(self) -> None:
        env = self.env
        d = env.robot.data
        self._snap = {
            # 注意：root_state_w 在 IsaacLab 2.x 是"质心"量；恢复时写的是连杆位姿 + 质心速度，必须对应取
            "root_link_pose": d.root_link_state_w[0, :7].clone(),   # (7,) 连杆 pos + quat(wxyz)
            "root_com_vel": d.root_com_state_w[0, 7:].clone(),      # (6,) 质心 lin + ang
            "jpos": d.joint_pos[0].clone(), "jvel": d.joint_vel[0].clone(),
            "actions": env.actions[0].clone(), "prev_actions": env.prev_actions[0].clone(),
            "hist": self.hist[0].clone(),
        }

    # ------------------------------------------------------------------ World 协议
    def reset_to_snapshot(self, S: int) -> None:
        assert S == self.S, f"规划器的 num_samples ({S}) 必须等于 IsaacLab 的 num_envs ({self.S})"
        env, s = self.env, self._snap
        pose = s["root_link_pose"][None].repeat(S, 1).clone()
        pose[:, :3] = pose[:, :3] - env.scene.env_origins[0] + env.scene.env_origins     # 同一相对位置、各自原点
        env.robot.write_root_link_pose_to_sim(pose)
        env.robot.write_root_com_velocity_to_sim(s["root_com_vel"][None].repeat(S, 1).clone())
        env.robot.write_joint_state_to_sim(s["jpos"][None].repeat(S, 1), s["jvel"][None].repeat(S, 1), None, None)
        env.actions = s["actions"][None].repeat(S, 1).clone()
        env.prev_actions = s["prev_actions"][None].repeat(S, 1).clone()
        env.scene.write_data_to_sim()
        env.scene.update(dt=0.0)
        self.hist = s["hist"][None].repeat(S, 1, 1).clone()

    def prop_hist(self) -> torch.Tensor:
        return self.hist

    def prop(self) -> torch.Tensor:
        return self.hist[:, -1]

    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self._physics_step(actions)
        self._push_hist()
        return self._stage_cost() * self.dt, self._fallen()

    def terminal_cost(self) -> torch.Tensor:
        dist = (self.goal[None] - self._pelvis_xy()).norm(dim=-1)
        return self.cost.terminal_scale * dist * self.dt
