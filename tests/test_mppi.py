import math

import pytest
import torch

from chip.planner.mppi import MPPIConfig, TokenMPPI
from chip.planner.toy_world import ToyWorld, ToyWorldCfg


def run_episode(world: ToyWorld, planner: TokenMPPI, max_steps=80, goal_tol=0.08):
    planner.reset()
    for t in range(max_steps):
        res = planner.plan(world)
        dist, hit = world.real_step(res.token)
        assert not hit, f"第 {t} 步撞到障碍"
        if dist < goal_tol:
            return t + 1
    return None


def test_mppi_reaches_goal_around_obstacle():
    torch.manual_seed(0)
    world = ToyWorld(ToyWorldCfg())
    cfg = MPPIConfig(horizon=12, num_samples=256, iters=2, lam=0.2, prior_weight=0.02, seed=0)
    planner = TokenMPPI(cfg, world.prior_logits, world.decode, num_tokens=world.cfg.num_tokens)
    steps = run_episode(world, planner)
    # 直线距离 1.0 m / 0.05 m 每步 = 20 步；绕障碍多花一些，但要在 40 步内到
    assert steps is not None and steps <= 40, steps


def test_greedy_prior_only_hits_obstacle():
    """对照：只按先验（动量）走、不规划 → 直接撞上正前方的障碍。"""
    world = ToyWorld(ToyWorldCfg())
    tok = torch.tensor(0)                                    # 朝 +x
    hit = False
    for _ in range(30):
        _, hit = world.real_step(tok)
        if hit:
            break
    assert hit


def test_plan_result_fields_and_rolling_q():
    world = ToyWorld(ToyWorldCfg(obstacles=[]))
    cfg = MPPIConfig(horizon=6, num_samples=64, iters=1, seed=1, token_repeat=2)
    planner = TokenMPPI(cfg, world.prior_logits, world.decode, num_tokens=16)
    res = planner.plan(world)
    assert res.q0.shape == (16,) and abs(float(res.q0.sum()) - 1) < 1e-4
    assert res.costs.shape == (64,) and res.traj_tokens.shape == (64, 3)   # horizon 6 / repeat 2 = 3 个规划步
    assert 1.0 <= res.ess <= 64.0
    assert planner.q is not None and planner.q.shape == (3, 16)             # 平移后仍是 (T, K)
    # 第一步应该大概率朝向目标 (+x)：token 0 或相邻
    best = int(res.q0.argmax())
    assert min(best, 16 - best) <= 2


def test_top_k_restricts_sampling():
    world = ToyWorld(ToyWorldCfg(obstacles=[]))
    world.real_vel = torch.tensor([0.05, 0.0]); world._sync_real_hist()       # 上一步朝 +x，先验峰值在 token 0
    cfg = MPPIConfig(horizon=4, num_samples=128, iters=1, seed=2, top_k=3)
    planner = TokenMPPI(cfg, world.prior_logits, world.decode, num_tokens=16)
    res = planner.plan(world)
    toks = set(res.traj_tokens[:, 0].tolist())
    assert toks <= {0, 1, 15}, toks


def test_warm_start_mean_plus_noise():
    """热启动：大比例副本围绕当前最优序列做逐位小扰动。少样本下也应到达，且绝大多数执行的 token 来自 warm 副本。"""
    torch.manual_seed(0)
    world = ToyWorld(ToyWorldCfg())
    cfg = MPPIConfig(horizon=12, num_samples=64, iters=2, lam=0.2, prior_weight=0.02, seed=0,
                     warm_frac=0.75, warm_keep=0.8)
    planner = TokenMPPI(cfg, world.prior_logits, world.decode, num_tokens=world.cfg.num_tokens)
    planner.reset()
    srcs, steps = [], None
    for t in range(60):
        res = planner.plan(world)
        srcs.append(res.best_src)
        dist, hit = world.real_step(res.token)
        assert not hit
        if dist < 0.08:
            steps = t + 1; break
    assert steps is not None and steps <= 40, steps
    assert planner.mean_tokens is not None and planner.mean_valid == planner._num_plan_steps() - 1
    assert srcs.count("warm") >= len(srcs) // 2, srcs
