"""MPPI 导航 demo：在先验 token 空间上规划，让 G1 走到目标点。

    isaaclab.sh -p scripts/plan_nav.py --stage2 /data/stage2/trumans_v1 --num_envs 256 \
        --goal 3 0 --steps 400 --out /data/inspect/nav --headless

输出：<out>/<name>.npz（RobotMotion，可用 inspect_robot_motion.py 渲染）、<out>/<name>.json（每步距离/代价/ESS）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Chip-G1-Imitation-Walk-v0", help="只用它的场景/机器人/重置姿势，参考动作不参与")
parser.add_argument("--stage2", required=True, help="含 vqvae.pt 和 prior.pt 的目录")
parser.add_argument("--num_envs", type=int, default=256, help="= MPPI 采样数 S")
parser.add_argument("--goal", type=float, nargs=2, default=(3.0, 0.0))
parser.add_argument("--steps", type=int, default=400, help="真实步数（50 Hz）")
parser.add_argument("--horizon", type=int, default=20)
parser.add_argument("--iters", type=int, default=2)
parser.add_argument("--lam", type=float, default=0.3)
parser.add_argument("--prior-weight", type=float, default=0.05)
parser.add_argument("--prior-temp", type=float, default=1.0)
parser.add_argument("--top-k", type=int, default=None)
parser.add_argument("--token-repeat", type=int, default=2)
parser.add_argument("--mode", choices=["mppi", "prior"], default="mppi", help="prior = 不规划，只按先验采样（对照）")
parser.add_argument("--name", default=None)
parser.add_argument("--out", default="/data/inspect/nav")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import chip.envs.isaaclab  # noqa: E402,F401  注册任务
from chip.planner.isaac_world import IsaacNavWorld  # noqa: E402
from chip.planner.mppi import MPPIConfig, TokenMPPI  # noqa: E402
from chip.prior.context_prior import ContextPrior, PriorConfig  # noqa: E402
from chip.prior.vqvae import SkillVQVAE, VQVAEConfig  # noqa: E402
from chip.retarget.robot_motion import G1_DOF_NAMES, RobotMotion  # noqa: E402


def main():
    torch.manual_seed(args.seed)
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.reset_time_mode = "start"
    env_cfg.early_termination = False
    env = gym.make(args.task, cfg=env_cfg)
    uenv = env.unwrapped
    dev = uenv.device

    st = Path(args.stage2)
    ck = torch.load(st / "vqvae.pt", map_location=dev)
    vq = SkillVQVAE(VQVAEConfig(**ck["cfg"])).to(dev); vq.load_state_dict(ck["state_dict"]); vq.eval()
    ck = torch.load(st / "prior.pt", map_location=dev)
    prior = ContextPrior(PriorConfig(**ck["cfg"])).to(dev); prior.load_state_dict(ck["state_dict"]); prior.eval()
    K = vq.cfg.codebook_size
    print(f"[nav] 码本 {K}，先验历史 {prior.cfg.history} 帧，S={args.num_envs}，目标 {tuple(args.goal)}", flush=True)

    @torch.no_grad()
    def prior_logits(hist):
        return prior(hist, {}, {}, drop_modalities=False)

    @torch.no_grad()
    def decode(prop, tok):
        return vq.decode_token(prop, tok).clamp(-1.0, 1.0)

    world = IsaacNavWorld(uenv, goal_xy=tuple(args.goal), history=prior.cfg.history)
    cfg = MPPIConfig(horizon=args.horizon, num_samples=args.num_envs, iters=args.iters, lam=args.lam,
                     prior_weight=args.prior_weight, prior_temperature=args.prior_temp, top_k=args.top_k,
                     token_repeat=args.token_repeat, seed=args.seed)
    planner = TokenMPPI(cfg, prior_logits, decode, K, device=dev)

    venv_reset = env.reset()  # noqa: F841  让 IsaacLab 完成首帧初始化
    world.reset_real()
    to_gmr = torch.tensor([uenv.ctrl_names.index(n) for n in G1_DOF_NAMES], device=dev)
    rp, rq, dq, log = [], [], [], []
    t0 = time.time()
    tok = None
    for t in range(args.steps):
        if args.mode == "mppi":
            if t % cfg.token_repeat == 0:
                res = planner.plan(world)
                tok = res.token
                info = {"best": res.best_cost, "mean": res.mean_cost, "ess": res.ess}
        else:
            if t % cfg.token_repeat == 0:
                tok = prior.sample(world.prop_hist()[:1], temperature=args.prior_temp)[0, 0]
                info = {}
        action = decode(world.prop()[:1], tok[None])[0]
        r = world.real_step(action)
        d = uenv.robot.data
        rp.append((d.root_pos_w[0] - uenv.scene.env_origins[0]).cpu().numpy())
        q = d.root_quat_w[0]
        rq.append(torch.cat([q[1:], q[:1]]).cpu().numpy())
        dq.append(d.joint_pos[0, uenv.ctrl_ids][to_gmr].cpu().numpy())
        log.append({"t": t * world.dt, "dist": r["dist"], "height": r["height"], "token": int(tok), **info})
        if t % 25 == 0:
            print(f"[nav] t={t * world.dt:5.2f}s 距目标 {r['dist']:.2f} m 高度 {r['height']:.2f} " + (f"best {info['best']:.3f} ess {info['ess']:.0f}" if info else "") + f"  ({time.time() - t0:.0f}s)", flush=True)
        if r["fallen"]:
            print(f"[nav] 第 {t * world.dt:.2f} s 摔倒", flush=True)
            break
        if r["dist"] < 0.3:
            print(f"[nav] 第 {t * world.dt:.2f} s 到达目标", flush=True)
            break

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    name = args.name or f"{args.mode}_goal{args.goal[0]:g}_{args.goal[1]:g}_S{args.num_envs}_H{args.horizon}"
    rm = RobotMotion(clip_id=f"nav/{name}", source="nav", fps=1.0 / world.dt,
                     root_pos=np.stack(rp).astype(np.float32), root_rot=np.stack(rq).astype(np.float32), dof_pos=np.stack(dq).astype(np.float32))
    rm.save(out / f"{name}.npz")
    (out / f"{name}.json").write_text(json.dumps({"args": vars(args) | {"goal": list(args.goal)}, "log": log}, default=str))
    print(f"[nav] 完成：{len(log)} 步，最终距目标 {log[-1]['dist']:.2f} m，起点距 {log[0]['dist']:.2f} m → {out / name}.npz", flush=True)
    env.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        print(f"[nav] 异常退出: {type(e).__name__}: {e}", flush=True)
    finally:
        sys.stdout.flush()
        import threading
        threading.Timer(20.0, lambda: os._exit(0)).start()
        app.close()
        os._exit(0)
