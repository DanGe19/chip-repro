"""航点规划器的玩具测试：2-D 质点"策略"按给定目标匀速走；真实目标前方有禁区，径直走必穿过。"""
import math

import torch

from chip.planner.waypoint_mppi import WaypointConfig, WaypointMPPI


class ToyWorld:
    """S 个副本的质点。策略：朝 override 目标以 1 m/s 走（dt 0.02）。代价：离真实目标的距离 + 禁区。"""

    def __init__(self, S, goal, nogo, dt=0.02):
        self.S, self.dt = S, dt
        self.goal = torch.tensor(goal).float()
        self.nogo = nogo                      # (x, y, r)
        self.x = torch.zeros(S, 2)
        self.yaw = torch.zeros(S)
        self.override = None
        self.snap = (self.x[:1].clone(), self.yaw[:1].clone())
        self.violations = 0

    def take_snapshot(self):
        self.snap = (self.x[:1].clone(), self.yaw[:1].clone())

    def reset_to_snapshot(self, S):
        self.x = self.snap[0].repeat(S, 1); self.yaw = self.snap[1].repeat(S)

    def pose_xy_yaw(self):
        return torch.cat([self.x, self.yaw[:, None]], -1)

    def set_goal_override(self, xy):
        self.override = xy

    def prop(self):
        return {"x": self.x}

    def _nogo_dist(self):
        c = torch.tensor(self.nogo[:2]).float()
        return (self.x - c).norm(dim=-1) - self.nogo[2]

    def policy_action(self, obs):
        tgt = self.override if self.override is not None else self.goal[None].expand(self.S, -1)
        d = tgt - self.x
        return d / d.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    def step(self, a):
        self.x = self.x + a * self.dt * 1.0
        self.yaw = torch.atan2(a[:, 1], a[:, 0])
        dist = (self.goal[None] - self.x).norm(dim=-1)
        nd = self._nogo_dist()
        cost = dist + 20.0 * (nd < 0).float() + 20.0 * (nd.clamp(0, 0.3) - 0.3).abs() / 0.3
        return cost * self.dt, torch.zeros(self.S, dtype=torch.bool)

    def terminal_cost(self):
        return 10.0 * (self.goal[None] - self.x).norm(dim=-1) * self.dt

    def real_step_toward(self, wp):
        self.reset_to_snapshot(self.S)
        self.set_goal_override(wp[None].expand(self.S, -1))
        a = self.policy_action(None)
        self.x = self.x + a * self.dt
        self.yaw = torch.atan2(a[:, 1], a[:, 0])
        self.violations += int(self._nogo_dist()[0] < 0)
        self.take_snapshot()
        return float((self.goal - self.x[0]).norm())


def run(world, planner, max_steps=400, exec_steps=25):
    wp = None
    for t in range(max_steps):
        if t % exec_steps == 0:
            res = planner.plan(world, world.goal[None].expand(world.S, -1))
            wp = res.waypoint_w
        d = world.real_step_toward(wp)
        if d < 0.1:
            return True, t, world.violations
    return False, max_steps, world.violations


def test_waypoints_route_around_nogo_zone():
    goal, nogo = (3.0, 0.0), (1.5, 0.0, 0.5)
    cfg = WaypointConfig(num_waypoints=3, seg_steps=25, exec_steps=25, num_samples=64, iters=2, lam=1.0, seed=0)
    w = ToyWorld(64, goal, nogo)
    planner = WaypointMPPI(cfg, w.policy_action)
    ok, t, viol = run(w, planner)
    assert ok, f"没到达，t={t}"
    assert viol == 0, f"闯禁区 {viol} 步"


def test_straight_policy_violates_nogo():
    goal, nogo = (3.0, 0.0), (1.5, 0.0, 0.5)
    w = ToyWorld(1, goal, nogo)
    viol = 0
    for _ in range(400):
        a = w.policy_action(None); w.x = w.x + a * w.dt
        viol += int(w._nogo_dist()[0] < 0)
        if (w.goal - w.x[0]).norm() < 0.1:
            break
    assert viol > 0


def test_plan_result_shapes():
    cfg = WaypointConfig(num_waypoints=2, seg_steps=5, num_samples=16, iters=1, seed=1)
    w = ToyWorld(16, (2.0, 1.0), (10, 10, 0.1))
    res = WaypointMPPI(cfg, w.policy_action).plan(w, w.goal[None].expand(16, -1))
    assert res.waypoint_w.shape == (2,) and res.plan_w.shape == (2, 2) and res.costs.shape == (16,)
    r = res.waypoint_w.norm()
    assert cfg.r_min - 1e-6 <= r <= cfg.r_max + 1e-6
