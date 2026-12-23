"""把作者开源环境（chip_release 的 UnitreeG1MultitaskEnv / SceneNavigation）包装成 TokenMPPI 的 World。

和 isaac_world.py 的区别：他们的环境内部状态多（本体历史缓冲、关键帧特征、任务管理器的目标、状态估计器…），
所以快照/恢复用"通用广播"：初始化时扫一遍 env 及其子对象，登记所有第一维 == num_envs 的张量；
快照 = 各张量第 0 号环境那一片的拷贝；恢复 = 把它广播到全部 S 个环境，再把机器人的物理状态写回 PhysX。
S 个环境共享同一个场景（SceneNavigation 只有一个 occupancy 文件、平地），目标点也通过广播统一成 env0 的。

草稿：2026-12-05 写于本地，未在 GPU 上跑过。运行时要核对的点用 TODO 标出。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


def geodesic_around_disk(p: torch.Tensor, g: torch.Tensor, c: torch.Tensor, R: float):
    """平面上从 p 到 g、绕开圆盘 (圆心 c, 半径 R) 的最短路径长度，以及从 p 出发应走的方向。
    p (S, 2)；g (S, 2) 或 (2,)；c (2,)。直线不穿过圆盘时 = 直线距离、方向指向 g；
    穿过时 = 两段切线 + 圆弧，方向指向离目标同侧的切点。p 在圆内时按在圆周上处理。"""
    g = g.expand_as(p)
    seg = g - p
    L2 = (seg * seg).sum(-1).clamp_min(1e-9)
    tproj = (((c - p) * seg).sum(-1) / L2).clamp(0, 1)
    closest = p + tproj[:, None] * seg
    blocked = (closest - c).norm(dim=-1) < R
    straight = seg.norm(dim=-1)
    vp, vg = p - c, g - c
    dp = vp.norm(dim=-1).clamp_min(R + 1e-4)
    dg = vg.norm(dim=-1).clamp_min(R + 1e-4)
    cos_th = ((vp * vg).sum(-1) / (vp.norm(dim=-1) * vg.norm(dim=-1)).clamp_min(1e-9)).clamp(-1, 1)
    theta = torch.acos(cos_th)
    ap, ag = torch.acos((R / dp).clamp(-1, 1)), torch.acos((R / dg).clamp(-1, 1))
    geo = torch.sqrt(dp * dp - R * R) + torch.sqrt(dg * dg - R * R) + R * (theta - ap - ag).clamp_min(0)
    dist = torch.where(blocked, geo, straight)
    cross = vp[:, 0] * vg[:, 1] - vp[:, 1] * vg[:, 0]
    side = torch.where(cross >= 0, torch.ones_like(cross), -torch.ones_like(cross))
    ang = torch.atan2(vp[:, 1], vp[:, 0]) + side * ap
    tangent = c + R * torch.stack([torch.cos(ang), torch.sin(ang)], -1)
    direction = torch.where(blocked[:, None], tangent - p, seg)
    return dist, direction

def geodesic_point(p, g, c, R: float, L: float):
    """沿"绕开圆盘 (c, R) 的最短路径"从 p 走 L 米后的点，以及该点到 g 剩余的路径长度。
    p, g, c 为长度 2 的序列/张量（单点）。直线不被挡时沿直线走。用于两层结合：上层几何路径给出前方的"胡萝卜"点。"""
    import math
    px, py = float(p[0]), float(p[1]); gx, gy = float(g[0]), float(g[1]); cx, cy = float(c[0]), float(c[1])
    sx, sy = gx - px, gy - py; L2 = max(sx * sx + sy * sy, 1e-9)
    t = min(max(((cx - px) * sx + (cy - py) * sy) / L2, 0.0), 1.0)
    blocked = math.hypot(px + t * sx - cx, py + t * sy - cy) < R
    straight = math.sqrt(L2)
    if not blocked:
        if L >= straight: return (gx, gy), 0.0
        return (px + sx / straight * L, py + sy / straight * L), straight - L
    vpx, vpy, vgx, vgy = px - cx, py - cy, gx - cx, gy - cy
    dp, dg = max(math.hypot(vpx, vpy), R + 1e-4), max(math.hypot(vgx, vgy), R + 1e-4)
    th = math.acos(max(-1.0, min(1.0, (vpx * vgx + vpy * vgy) / (math.hypot(vpx, vpy) * math.hypot(vgx, vgy) + 1e-9))))
    ap, ag = math.acos(min(1.0, R / dp)), math.acos(min(1.0, R / dg))
    side = 1.0 if vpx * vgy - vpy * vgx >= 0 else -1.0
    a1 = math.atan2(vpy, vpx) + side * ap                     # 第一个切点的角度
    arc = max(th - ap - ag, 0.0)
    l1, l3 = math.sqrt(max(dp * dp - R * R, 0.0)), math.sqrt(max(dg * dg - R * R, 0.0))
    total = l1 + R * arc + l3
    t1 = (cx + R * math.cos(a1), cy + R * math.sin(a1))
    if L <= l1:
        f = L / max(l1, 1e-9); return (px + f * (t1[0] - px), py + f * (t1[1] - py)), total - L
    if L <= l1 + R * arc:
        a = a1 + side * (L - l1) / R; return (cx + R * math.cos(a), cy + R * math.sin(a)), total - L
    a2 = a1 + side * arc; t2 = (cx + R * math.cos(a2), cy + R * math.sin(a2))
    rem = L - l1 - R * arc
    if rem >= l3: return (gx, gy), 0.0
    f = rem / max(l3, 1e-9); return (t2[0] + f * (gx - t2[0]), t2[1] + f * (gy - t2[1])), total - L


SKIP_ATTRS = {"sim", "scene", "robot", "cfg", "viewport_camera_controller", "_window", "render_mode"}


def collect_env_tensors(root: Any, num_envs: int, max_depth: int = 4, seen: set | None = None) -> list[tuple[Any, Any, torch.Tensor, int]]:
    """递归收集 (容器, 键/属性名, 张量, 环境轴)：张量第 0 维或第 1 维 == num_envs 的都算（执行器延迟缓冲是 (len, N, D)）。"""
    found = []
    seen = set() if seen is None else seen

    def visit(obj, depth):
        if depth > max_depth or id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, torch.nn.Module):          # 网络参数不碰
            return
        items = []
        try:
            if isinstance(obj, dict):
                items = list(obj.items())
            elif isinstance(obj, (list, tuple)):
                items = list(enumerate(obj))
            else:
                d = getattr(obj, "__dict__", None)
                if isinstance(d, dict):
                    items = [(k, v) for k, v in d.items() if k not in SKIP_ATTRS]
        except Exception:          # 某些对象的属性访问会抛异常（如代理对象），跳过
            return
        for k, v in items:
            if v is None or isinstance(v, (str, bytes, int, float, bool, type)):
                continue
            if isinstance(v, torch.Tensor):
                if v.is_sparse or v.dim() < 1:
                    continue
                # 索引常量（arange(N)、*_INDICES、env_ids）不是状态，广播会把它们毁掉
                if isinstance(k, str) and ("INDICES" in k.upper() or k.endswith("env_ids") or k.endswith("_max_len")):
                    continue
                if v.dim() == 1 and v.shape[0] == num_envs and not v.is_floating_point() and v.dtype != torch.bool:
                    try:
                        if bool((v == torch.arange(num_envs, device=v.device)).all()):
                            continue
                    except Exception:  # noqa: BLE001
                        pass
                if v.shape[0] == num_envs:
                    found.append((obj, k, v, 0))
                elif v.dim() >= 2 and v.shape[1] == num_envs and num_envs > 8:   # 避免把 (K, 29) 之类误认
                    found.append((obj, k, v, 1))
            elif isinstance(v, (dict, list, tuple)) or isinstance(getattr(v, "__dict__", None), dict):
                visit(v, depth + 1)

    visit(root, 0)
    return found


@dataclass
class NavCost:
    goal_weight: float = 1.0
    heading_weight: float = 0.3
    terminal_scale: float = 10.0
    fall_height: float = 0.45
    fall_tilt_deg: float = 60.0
    # 软稳定项（每步）：失稳苗头在想象里就扣分，而不是等摔倒才扣 done_cost
    height_weight: float = 5.0        # |h − nominal_height|（米）
    nominal_height: float = 0.78
    tilt_weight: float = 2.0          # 躯干倾角 / 30°
    # 走快一点：朝目标方向的前进速度有奖（负代价），单位 m/s
    progress_weight: float = 0.0
    # 兜底硬项：骨盆低于 crouch_height 直接重罚（半蹲着挪的局面）
    # 蹲下任务（crouch-at-goal）：离目标 crouch_target_r 以内时，骨盆高于 crouch_target_h 的部分按 crouch_target_w 罚；
    # 同时在该范围内不再把骨盆往 nominal_height 拉。成功判定在脚本里（到达 + 保持低姿态）。
    crouch_target_h: float = 0.0
    crouch_target_r: float = 0.5
    crouch_target_w: float = 0.0
    crouch_height: float = 0.0
    crouch_penalty: float = 20.0
    # 最后半米：进入成功圈（dist < reach_radius）每步给负代价，鼓励"真正进圈并待住"，而不是在圈外徘徊
    reach_bonus: float = 0.0
    reach_radius: float = 0.3
    # 距离项的幂：2 时离目标越近梯度越小→不行；用 0.5 时近处梯度反而更大（sqrt），推最后一段
    dist_power: float = 1.0
    # 步态质量（12/10 视频发现规划器是"冲"到目标的：1.6 m/s、前倾；PPO 0.8 m/s）
    speed_cap: float = 0.0            # 水平速度超过 speed_cap (m/s) 的部分按 speed_weight 二次罚；0 关
    speed_weight: float = 5.0
    angvel_weight: float = 0.0        # 躯干角速度范数 (rad/s) 的线性罚
    jacc_weight: float = 0.0          # 关节加速度均方（按 dt 差分）的罚，单位 rad/s²，内部 /1e3 归一
    # 新任务约束（策略没训练过的）：禁区——以 (x, y) 为圆心、半径 radius 的圆柱（规划时世界坐标），进入重罚、靠近线性罚
    nogo_xy: tuple = ()               # 空=无禁区；形如 ((x, y, radius), ...)
    nogo_clearance: float = 0.3       # 圆外多少米内开始罚
    nogo_weight: float = 20.0         # 进入禁区每步的罚
    nogo_geo_margin: float = 0.0      # 绕行路径的圆再放大多少米（让路径离开禁区外的罚分带）
    carrot_lookahead: float = 0.0     # >0：两层结合——每次规划时沿绕行最短路径取前方这么远的点作临时目标（规划内固定）
    nogo_geodesic: bool = False       # True：距离/朝向代价改用"绕过第一个禁区（半径+clearance）的最短路径"，避免停在禁区旁的局部极小


class ReleaseNavWorld:
    """World 协议实现。obs 直接用他们 env 的 obs dict（prop / prop_keyframes / target_location / local_heightmap …）。"""

    def __init__(self, env, cost: NavCost | None = None, verbose: bool = True):
        self.env = env                      # UnitreeG1MultitaskEnv（已 unwrap）
        self.S = env.num_envs
        self.device = env.device
        self.cost = cost or NavCost()
        self.dt = env.step_dt
        self._prev_jvel = None
        sp = float(env.scene.env_origins.norm(dim=-1).max())
        if sp > 1e-6:
            print(f"[ReleaseNavWorld] 警告：环境原点不重合（最大 {sp:.2f} m）。规划时请加 hydra 覆盖 env.scene.env_spacing=0，"
                  f"否则广播 env0 的世界坐标状态（目标点、路径）到其他副本会错位。", flush=True)
        self._tensors = collect_env_tensors(env, self.S)
        # robot 被 SKIP 了（物理句柄），但执行器的延迟缓冲必须快照：单独扫 env.robot.actuators
        try:
            self._tensors += collect_env_tensors(dict(env.robot.actuators), self.S, max_depth=5)
        except Exception as e:  # noqa: BLE001
            print("[ReleaseNavWorld] 扫描执行器失败（忽略）:", e, flush=True)
        # 机器人物理状态单独处理
        if verbose:
            names = sorted({f"{type(h).__name__}.{k}[axis{ax}]" for h, k, _, ax in self._tensors})
            print(f"[ReleaseNavWorld] 登记 {len(self._tensors)} 个按环境索引的张量，例如：", names[:12], flush=True)
        self._snap = None
        self._last_obs = None
        self._dirty = True            # 自上次 observe() 以来物理是否前进过（防止同一状态被推进历史缓冲两次）
        self._true_goal_w = None      # 航点规划时记录真实目标（世界系，含 env_origin）；代价始终针对它

    # ---------------------------------------------------------- 观测 / 目标
    def observe(self) -> dict:
        """取观测。他们的 _get_observations() 会把当前状态推进历史缓冲，所以每个物理状态只能调用一次。"""
        if self._dirty or self._last_obs is None:
            self._last_obs = self.env._get_observations()
            self._dirty = False
        return self._last_obs

    def goal_xy_w(self) -> torch.Tensor:
        """目标点世界坐标 (S, 2)。SceneNavigation 任务里目标张量的名字按候选列表找，第一次调用时打印诊断。"""
        task = self.env.task_manager.tasks[0]
        if not hasattr(self, "_goal_attr"):
            cands = [k for k, v in vars(task).items() if torch.is_tensor(v) and v.dim() == 2 and v.shape[0] == self.S and v.shape[1] in (2, 3)]
            pick = None
            for name in ("target_pos_w", "goal_pos_w", "target_position_w", "target_position", "target_pos", "goal_pos"):
                if name in cands:
                    pick = name; break
            if pick is None:
                raise AttributeError(f"找不到任务目标张量；候选 (S,2/3) 张量有: {cands}")
            self._goal_attr = pick
            g = getattr(task, pick)[0, :2]
            print(f"[ReleaseNavWorld] 目标属性 = {pick}（候选 {cands}）| goal_xy {g.tolist()} | pelvis_xy {self._pelvis_xy()[0].tolist()} | env_origin {self.env.scene.env_origins[0, :2].tolist()}", flush=True)
            obs = self.env._get_observations()
            if "target_location" in obs:
                print(f"[ReleaseNavWorld] obs.target_location[0] = {obs['target_location'][0].flatten()[:6].tolist()}", flush=True)
        if self._true_goal_w is not None:
            return (self._true_goal_w[None, :3].expand(self.S, -1) - self.env.scene.env_origins)[:, :2]
        return (getattr(task, self._goal_attr)[:, :3] - self.env.scene.env_origins)[:, :2]

    # ---------------------------------------------------------- 航点规划用：改写喂给策略的目标
    def pose_xy_yaw(self) -> torch.Tensor:
        q = self.env.robot.data.root_quat_w
        w, x, y, z = q.unbind(-1)
        yaw = torch.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
        return torch.cat([self._pelvis_xy(), yaw[:, None]], dim=-1)

    def set_goal_override(self, xy_w: torch.Tensor | None) -> None:
        """把任务的 target_pos_w（策略观测里的目标）改成 xy_w (S, 2)，None 恢复真实目标。代价函数不受影响（用 _true_goal_w）。"""
        self.goal_xy_w()                                   # 确保 _goal_attr 已解析
        task = self.env.task_manager.tasks[0]
        tgt = getattr(task, self._goal_attr)
        if self._true_goal_w is None:
            self._true_goal_w = tgt[0].clone()
        if xy_w is None:
            tgt[:, :3] = self._true_goal_w[None, :3].expand(self.S, -1) - self.env.scene.env_origins[0] + self.env.scene.env_origins
        else:
            tgt[:, :2] = xy_w + self.env.scene.env_origins[:, :2]
        # 观测里的目标变了。不能整个 _get_observations() 重算（它会把同一物理状态再推进一次历史缓冲），
        # 只重算 target_location 这一个特征（它不碰历史），直接写进缓存的观测。
        if self._last_obs is not None and not self._dirty:
            feat = task._observation_manager.features["target_location"]
            self._last_obs["target_location"] = feat.compute()

    # ---------------------------------------------------------- 物理推进（绕开 DirectRLEnv.step 的重置逻辑）
    def _physics_step(self, actions: torch.Tensor) -> None:
        env = self.env
        env._pre_physics_step(actions)
        for _ in range(env.cfg.decimation):
            env._apply_action()
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(dt=env.physics_dt)
        env._post_physics_step()            # 他们在这里更新 task_manager / state_estimator
        self._dirty = True

    def _pelvis_xy(self):
        """骨盆位置，减去各自环境原点（规划时建议 env_spacing=0，这样原点全为 0）。"""
        return (self.env.robot.data.root_pos_w - self.env.scene.env_origins)[:, :2]

    def _tilt_deg(self) -> torch.Tensor:
        w, x, y, z = self.env.robot.data.root_quat_w.unbind(-1)
        up_z = 1 - 2 * (x * x + y * y)
        return torch.rad2deg(torch.acos(up_z.clamp(-1, 1)))

    def _fallen(self) -> torch.Tensor:
        d = self.env.robot.data
        return (d.root_pos_w[:, 2] < self.cost.fall_height) | (self._tilt_deg() > self.cost.fall_tilt_deg)

    def _goal_dist_dir(self):
        """(距离, 朝向用的方向向量)。开 nogo_geodesic 时按绕禁区的最短路径算。"""
        c = self.cost
        p, g = self._pelvis_xy(), self.goal_xy_w()
        if getattr(self, "_carrot", None) is not None:
            cx, cy, rest = self._carrot
            delta = torch.tensor([cx, cy], device=p.device, dtype=p.dtype) - p
            return delta.norm(dim=-1) + rest, delta
        if c.nogo_geodesic and c.nogo_xy:
            ox, oy, rad = c.nogo_xy[0]
            return geodesic_around_disk(p, g, torch.tensor([ox, oy], device=p.device, dtype=p.dtype), rad + c.nogo_clearance + c.nogo_geo_margin)
        delta = g - p
        return delta.norm(dim=-1), delta

    def update_carrot(self) -> None:
        """两层结合的上层：用真实机器人位置沿绕行最短路径取前方 carrot_lookahead 米的点。规划前调用。"""
        c = self.cost
        if c.carrot_lookahead <= 0:
            self._carrot = None; return
        p, g = self._pelvis_xy()[0], self.goal_xy_w()[0]
        if c.nogo_xy:
            ox, oy, rad = c.nogo_xy[0]
            pt, rest = geodesic_point(p, g, (ox, oy), rad + c.nogo_clearance + c.nogo_geo_margin, c.carrot_lookahead)
        else:
            pt, rest = geodesic_point(p, g, (1e6, 1e6), 0.0, c.carrot_lookahead)
        self._carrot = (pt[0], pt[1], rest)

    def _stage_cost(self) -> torch.Tensor:
        c = self.cost
        dist, delta = self._goal_dist_dir()
        q = self.env.robot.data.root_quat_w
        w, x, y, z = q.unbind(-1)
        heading = torch.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))
        head_err = 1 - torch.cos(torch.atan2(delta[:, 1], delta[:, 0]) - heading)
        h = self.env.robot.data.root_pos_w[:, 2]
        stab = c.height_weight * (h - c.nominal_height).abs() + c.tilt_weight * (self._tilt_deg() / 30.0)
        if c.crouch_target_w > 0:
            near = (dist < c.crouch_target_r).float()
            stab = stab * (1 - near) + near * (c.tilt_weight * (self._tilt_deg() / 30.0)
                                              + c.crouch_target_w * (h - c.crouch_target_h).clamp_min(0.0))
        if c.crouch_height > 0:
            stab = stab + c.crouch_penalty * (h < c.crouch_height).float()
        dterm = dist if c.dist_power == 1.0 else dist.clamp_min(1e-3).pow(c.dist_power)
        cost = c.goal_weight * dterm + c.heading_weight * head_err * (dist > 0.5).float() + stab
        if c.reach_bonus > 0:
            cost = cost - c.reach_bonus * (dist < c.reach_radius).float()
        if c.progress_weight > 0:
            # 速度在目标方向上的投影；离目标 < 0.3 m 已算成功，不再奖励冲刺
            v = self.env.robot.data.root_lin_vel_w[:, :2]
            toward = (v * delta).sum(-1) / dist.clamp_min(1e-3)
            cost = cost - c.progress_weight * toward.clamp(max=1.5) * (dist > 0.3).float()
        if c.speed_cap > 0:
            sp = self.env.robot.data.root_lin_vel_w[:, :2].norm(dim=-1)
            cost = cost + c.speed_weight * (sp - c.speed_cap).clamp_min(0).pow(2)
        if c.angvel_weight > 0:
            cost = cost + c.angvel_weight * self.env.robot.data.root_ang_vel_w.norm(dim=-1)
        if c.jacc_weight > 0 and self._prev_jvel is not None:
            jacc = (self.env.robot.data.joint_vel - self._prev_jvel) / self.dt
            cost = cost + c.jacc_weight * jacc.pow(2).mean(-1) / 1e3
        if c.nogo_xy:
            p = self._pelvis_xy()
            for (ox, oy, rad) in c.nogo_xy:
                dd = (p - torch.tensor([ox, oy], device=p.device)).norm(dim=-1) - rad
                cost = cost + c.nogo_weight * ((dd < 0).float() + (dd.clamp(0, c.nogo_clearance) - c.nogo_clearance).abs() / c.nogo_clearance)
        return cost

    def nogo_violated(self) -> torch.Tensor:
        p = self._pelvis_xy()
        out = torch.zeros(self.S, dtype=torch.bool, device=p.device)
        for (ox, oy, rad) in self.cost.nogo_xy:
            out |= (p - torch.tensor([ox, oy], device=p.device)).norm(dim=-1) < rad
        return out

    # ---------------------------------------------------------- 快照 / 恢复
    def take_snapshot(self) -> None:
        d = self.env.robot.data
        self._snap = {
            "tensors": [t.select(ax, 0).clone() for _, _, t, ax in self._tensors],
            "root_link_pose": d.root_link_state_w[0, :7].clone(),
            "root_com_vel": d.root_com_state_w[0, 7:].clone(),
            "jpos": d.joint_pos[0].clone(), "jvel": d.joint_vel[0].clone(),
            # 快照时的观测（已含最新历史）：恢复后直接复用，不再调用 _get_observations
            "obs": ({k: v[0:1].expand(self.S, *v.shape[1:]).clone() for k, v in self._last_obs.items()} if (self._last_obs is not None and not self._dirty) else None),
        }

    def reset_to_snapshot(self, S: int) -> None:
        assert S == self.S
        s, env = self._snap, self.env
        for (holder, k, t, ax), v in zip(self._tensors, s["tensors"]):
            t.copy_(v.unsqueeze(ax).expand_as(t))
        pose = s["root_link_pose"][None].repeat(S, 1).clone()
        pose[:, :3] = pose[:, :3] - env.scene.env_origins[0] + env.scene.env_origins
        env.robot.write_root_link_pose_to_sim(pose)
        env.robot.write_root_com_velocity_to_sim(s["root_com_vel"][None].repeat(S, 1).clone())
        env.robot.write_joint_state_to_sim(s["jpos"][None].repeat(S, 1), s["jvel"][None].repeat(S, 1), None, None)
        env.scene.write_data_to_sim()
        env.scene.update(dt=0.0)
        self._last_obs = {k: v.clone() for k, v in s["obs"].items()} if s.get("obs") is not None else None
        self._dirty = self._last_obs is None

    # ---------------------------------------------------------- World 协议
    def prop_hist(self):
        return self.observe()              # 这里返回整个 obs dict，交给 prior_logits 回调

    def prop(self):
        return self.observe()               # observe() 自带"每个物理状态只推进一次历史"的保护

    def step(self, actions: torch.Tensor):
        self._prev_jvel = self.env.robot.data.joint_vel.clone()
        self._physics_step(actions)
        return self._stage_cost() * self.dt, self._fallen()

    def terminal_cost(self):
        dist, _ = self._goal_dist_dir()
        return self.cost.terminal_scale * dist * self.dt

    # ---------------------------------------------------------- 真实步
    def real_step(self, action: torch.Tensor) -> dict:
        if action.dim() == 1:
            action = action[None].expand(self.S, -1)
        if self._snap is not None:
            self.reset_to_snapshot(self.S)
        self._apply_pending_push()
        self._prev_jvel = self.env.robot.data.joint_vel.clone()
        self._physics_step(action)
        self.observe()                      # 先把新状态推进历史缓冲，再存快照
        self.take_snapshot()
        dist = float((self.goal_xy_w()[0] - self._pelvis_xy()[0]).norm())
        d = self.env.robot.data
        return {"dist": dist, "fallen": bool(self._fallen()[0]), "height": float(d.root_pos_w[0, 2]),
                "speed": float(d.root_lin_vel_w[0, :2].norm()), "tilt_deg": float(self._tilt_deg()[0]),
                "nogo": bool(self.nogo_violated()[0]) if self.cost.nogo_xy else False}

    def _apply_pending_push(self) -> None:
        """抗干扰测试：在真实步之前给机器人骨盆加一个突然的水平速度（所有副本同样加，因为它们都代表同一个真实机器人）。
        规划器事先不知道这一推。"""
        dv = getattr(self, "_pending_push", None)
        if dv is None:
            return
        self._pending_push = None
        r = self.env.robot
        vel = r.data.root_lin_vel_w.clone(); ang = r.data.root_ang_vel_w.clone()
        vel[:, 0] += float(dv[0]); vel[:, 1] += float(dv[1])
        v6 = torch.cat([vel, ang], dim=-1)
        fn = getattr(r, "write_root_com_velocity_to_sim", None) or getattr(r, "write_root_velocity_to_sim")
        fn(v6)

    def real_step_toward(self, waypoint_xy_w: torch.Tensor, policy_action) -> dict:
        """航点模式的真实步：所有副本的目标改成航点，策略出动作，前进一步。目标改写保留在快照里（下次 plan 会重设）。"""
        if self._snap is not None:
            self.reset_to_snapshot(self.S)
        self.set_goal_override(waypoint_xy_w[None].expand(self.S, -1))
        self._apply_pending_push()
        a = policy_action(self.observe())
        self._prev_jvel = self.env.robot.data.joint_vel.clone()
        self._physics_step(a)
        self.observe()
        self.take_snapshot()
        r = {"dist": float((self.goal_xy_w()[0] - self._pelvis_xy()[0]).norm())}
        d = self.env.robot.data
        r.update({"fallen": bool(self._fallen()[0]), "height": float(d.root_pos_w[0, 2]),
                  "speed": float(d.root_lin_vel_w[0, :2].norm()), "tilt_deg": float(self._tilt_deg()[0]),
                  "nogo": bool(self.nogo_violated()[0]) if self.cost.nogo_xy else False})
        return r
