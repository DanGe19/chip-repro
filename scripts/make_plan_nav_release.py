"""从 chip_release 的 scripts/rl_games/run.py 生成一个 MPPI 版入口 plan_nav_mppi.py（放在他们仓库里，这样 hydra / 包路径都和官方一致）。

    python scripts/make_plan_nav_release.py --release /data/chip_release
然后在 /data/chip_release 下：
    isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py --test --task Unitree-G1-SceneNavigation-Play-v0 --num_envs 256 \
        --cfg_train vq_prior_ppo_nav --checkpoint checkpoints/navigation.pth env.enable_depthmap=false --headless \
        --mppi_steps 400 --mppi_horizon 30 --mppi_repeat 3 --mppi_lam 0.5 --mppi_topk 32 --mppi_mode mppi

两个仓库的包都叫 `chip`，所以我们的 mppi.py / release_world.py 用 importlib 按文件路径加载，不走包导入。
"""
from __future__ import annotations

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

MPPI_ARGS = '''
parser.add_argument("--mppi_mode", choices=["mppi", "prior", "policy", "fidelity", "wp", "scan"], default="mppi", help="mppi=token 规划器；prior=只按先验采样；policy=他们的 PPO 高层策略（对照）；wp=航点规划（冻结 PPO 当司机）；fidelity=快照/恢复保真度测试")
parser.add_argument("--wp_n", type=int, default=3, help="航点数")
parser.add_argument("--wp_seg", type=int, default=25, help="每个航点执行步数（想象里）")
parser.add_argument("--wp_exec", type=int, default=25, help="真实执行第一个航点多少步后重规划")
parser.add_argument("--wp_iters", type=int, default=2)
parser.add_argument("--wp_lam", type=float, default=1.0)
parser.add_argument("--wp_rmin", type=float, default=0.4)
parser.add_argument("--wp_rmax", type=float, default=1.5)
parser.add_argument("--wp_theta", type=float, default=90.0)
parser.add_argument("--wp_sigma_r", type=float, default=0.35)
parser.add_argument("--wp_sigma_theta", type=float, default=35.0)
parser.add_argument("--wp_elite", type=int, default=2)
parser.add_argument("--nogo", type=float, nargs="*", default=[], help="禁区（规划时世界坐标）：x y r [x y r ...]；或 'mid r' 用 --nogo_mid")
parser.add_argument("--nogo_mid", type=float, default=0.0, help=">0：每局在起点和目标的中点放一个该半径的禁区（PPO 直走必撞）")
parser.add_argument("--nogo_weight", type=float, default=20.0)
parser.add_argument("--nogo_geodesic", action="store_true", help="距离代价改用绕禁区的最短路径")
parser.add_argument("--nogo_geo_margin", type=float, default=0.0, help="绕行路径的圆额外放大（米）")
parser.add_argument("--push_speed", type=float, default=0.0, help=">0：抗干扰测试，每隔 --push_every 秒给骨盆加一个这么大的水平速度（m/s），方向随机")
parser.add_argument("--push_every", type=float, default=1.2)
parser.add_argument("--push_start", type=float, default=0.8)
parser.add_argument("--mppi_exp", action="store_true", help="记录经验库：每次规划的本体感受、目标特征、先验 logits、执行的 token、以及 MPPI 第一步加权分布 q0 与各候选的首 token/代价（软标签，训练引导头用）")
parser.add_argument("--guide", type=str, default="", help="引导头权重路径（chip/planner/guide.py）；为空则不用")
parser.add_argument("--guide_beta", type=float, default=1.0)
parser.add_argument("--crouch_h", type=float, default=0.0, help=">0：蹲下任务，目标骨盆高度（米）；成功 = 到达且骨盆低于 h+0.05 保持 --crouch_hold 步")
parser.add_argument("--crouch_r", type=float, default=0.5)
parser.add_argument("--crouch_w", type=float, default=10.0)
parser.add_argument("--crouch_hold", type=int, default=25)
parser.add_argument("--carrot", type=float, default=0.0, help=">0：两层结合，token 规划追沿绕行路径前方这么远（米）的临时目标")
parser.add_argument("--mppi_steps", type=int, default=400)
parser.add_argument("--mppi_horizon", type=int, default=30)
parser.add_argument("--mppi_repeat", type=int, default=3)
parser.add_argument("--mppi_iters", type=int, default=1)
parser.add_argument("--mppi_lam", type=float, default=0.5)
parser.add_argument("--mppi_topk", type=int, default=32)
parser.add_argument("--mppi_progress", type=float, default=0.0)
parser.add_argument("--mppi_stab_scale", type=float, default=1.0)
parser.add_argument("--mppi_crouch", type=float, default=0.0)
parser.add_argument("--mppi_goal_scale", type=float, default=1.0)
parser.add_argument("--mppi_elite", type=int, default=0)
parser.add_argument("--mppi_policy_samples", type=int, default=0, help="候选里来自作者 PPO 高层策略的条数（0=纯零训练）")
parser.add_argument("--mppi_policy_temp", type=float, default=1.0)
parser.add_argument("--mppi_warm_frac", type=float, default=0.0, help="热启动副本比例（均值=当前最优 token 序列，逐位小概率换 token）")
parser.add_argument("--mppi_warm_keep", type=float, default=0.8, help="热启动副本每个位置保留均值 token 的概率")
parser.add_argument("--mppi_prior_temp", type=float, default=1.0, help="先验采样温度（<1 更保守）")
parser.add_argument("--mppi_record", action="store_true", help="每个真实步记录 env0 的根位姿和关节角，存成 npz（离线用 MuJoCo 渲染）")
parser.add_argument("--mppi_start_temp", type=float, default=1.0)
parser.add_argument("--mppi_start_plans", type=int, default=0)
parser.add_argument("--mppi_reach_bonus", type=float, default=0.0)
parser.add_argument("--mppi_speed_cap", type=float, default=0.0)
parser.add_argument("--mppi_speed_weight", type=float, default=5.0)
parser.add_argument("--mppi_angvel", type=float, default=0.0)
parser.add_argument("--mppi_jacc", type=float, default=0.0)
parser.add_argument("--mppi_dist_power", type=float, default=1.0)
parser.add_argument("--mppi_terminal_scale", type=float, default=10.0)
parser.add_argument("--mppi_prior_weight", type=float, default=0.05)
parser.add_argument("--mppi_out", type=str, default="/data/inspect/nav_release")
parser.add_argument("--mppi_episodes", type=int, default=1, help="评测局数；每局 env.reset() 抽新的起点/目标（种子 = mppi_seed + 局号）")
parser.add_argument("--mppi_seed", type=int, default=0)
parser.add_argument("--mppi_tag", type=str, default="", help="输出文件名后缀")
parser.add_argument("--chip_repro", type=str, default="/data/chip-repro", help="我们的仓库路径（加载 mppi.py / release_world.py）")
'''

MPPI_BLOCK = '''
    # ====================== MPPI over the released prior (chip-repro) ======================
    import importlib.util, json, sys, time
    import torch
    import numpy as np

    def _load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod                      # @dataclass 需要在 sys.modules 里找到模块
        spec.loader.exec_module(mod); return mod

    repro = Path(args_cli.chip_repro)
    mppi_mod = _load(repro / "chip/planner/mppi.py", "repro_mppi")
    world_mod = _load(repro / "chip/planner/release_world.py", "repro_release_world")
    wp_mod = _load(repro / "chip/planner/waypoint_mppi.py", "repro_waypoint_mppi")

    player = runner.create_player()
    player.restore(resume_path)
    player.has_batch_dimension = True        # 我们直接喂 (S, …) 的 obs，不让它再加一维
    player.batch_size = env.unwrapped.num_envs
    if getattr(player, "is_rnn", False):
        player.init_rnn()
    net = player.model.a2c_network                    # vq_prior_upper_level_network_builder.Network
    pi_net = net.pi_net                               # HierarchicalNet: encoder / quantizer / decoder / prior
    uenv = env.unwrapped
    dev = uenv.device
    K = pi_net.quantizer.codebook_size if hasattr(pi_net.quantizer, "codebook_size") else 1024
    print(f"[mppi] pi_net: {type(pi_net).__name__}, K={K}, S={uenv.num_envs}, mode={args_cli.mppi_mode}", flush=True)

    @torch.no_grad()
    def prior_logits(obs_dict):
        # TODO 核对：prior(obs_dict) 返回的分布对象的 logits 属性名；CFG 版用 pi_net.wrapped_prior
        dist = pi_net.prior(obs_dict)
        for path in ("logits", "distribution.logits"):
            o = dist
            for part in path.split("."):
                o = getattr(o, part, None)
                if o is None:
                    break
            if torch.is_tensor(o):
                return o
        raise TypeError(f"先验返回 {type(dist).__name__}，找不到 logits；属性: {[a for a in dir(dist) if not a.startswith('_')]}")

    @torch.no_grad()
    def decode(obs_dict, tok):
        z = pi_net._dequantize(tok)
        a = pi_net.decoder(obs_dict, z)
        return a if torch.is_tensor(a) else a[0]

    @torch.no_grad()
    def policy_action(obs_dict):
        # 他们的高层策略：返回 {"A_Z": 先验/编码器选的 z, "A_LLC": 解码后的关节目标}；环境吃 A_LLC（见 z_action_wrapper.py）
        # rl_games 的 _preproc_obs 用 type(obs) is dict 判断：OrderedDict（env._get_observations 的返回）会走错分支
        a = player.get_action(dict(obs_dict), is_deterministic=True)
        return a["A_LLC"] if isinstance(a, dict) else a

    @torch.no_grad()
    def policy_logits(obs_dict):
        # 作者的 PPO 高层策略 = pi_net.encoder（看目标指令），返回 token 上的 Categorical
        return pi_net.encoder(obs_dict).distribution.logits

    nav_cost = world_mod.NavCost(progress_weight=args_cli.mppi_progress, crouch_height=args_cli.mppi_crouch,
                                 goal_weight=args_cli.mppi_goal_scale, heading_weight=0.3 * args_cli.mppi_goal_scale,
                                 terminal_scale=args_cli.mppi_terminal_scale,
                                 reach_bonus=args_cli.mppi_reach_bonus, dist_power=args_cli.mppi_dist_power,
                                 speed_cap=args_cli.mppi_speed_cap, speed_weight=args_cli.mppi_speed_weight,
                                 angvel_weight=args_cli.mppi_angvel, jacc_weight=args_cli.mppi_jacc,
                                 height_weight=5.0 * args_cli.mppi_stab_scale, tilt_weight=2.0 * args_cli.mppi_stab_scale,
                                 nogo_xy=tuple(tuple(args_cli.nogo[i:i + 3]) for i in range(0, len(args_cli.nogo) - 2, 3)), nogo_weight=args_cli.nogo_weight, nogo_geodesic=args_cli.nogo_geodesic, nogo_geo_margin=args_cli.nogo_geo_margin, carrot_lookahead=args_cli.carrot, crouch_target_h=args_cli.crouch_h, crouch_target_r=args_cli.crouch_r, crouch_target_w=(args_cli.crouch_w if args_cli.crouch_h > 0 else 0.0))
    world = world_mod.ReleaseNavWorld(uenv, cost=nav_cost)
    wp_cfg = wp_mod.WaypointConfig(num_waypoints=args_cli.wp_n, seg_steps=args_cli.wp_seg, exec_steps=args_cli.wp_exec, num_samples=uenv.num_envs,
                                   iters=args_cli.wp_iters, lam=args_cli.wp_lam, r_min=args_cli.wp_rmin, r_max=args_cli.wp_rmax, theta_max_deg=args_cli.wp_theta,
                                   sigma_r=args_cli.wp_sigma_r, sigma_theta_deg=args_cli.wp_sigma_theta, elite_carry=args_cli.wp_elite, seed=0)
    wp_planner = wp_mod.WaypointMPPI(wp_cfg, policy_action, device=dev)
    cfg = mppi_mod.MPPIConfig(horizon=args_cli.mppi_horizon, num_samples=uenv.num_envs, iters=args_cli.mppi_iters,
                              lam=args_cli.mppi_lam, prior_weight=args_cli.mppi_prior_weight, top_k=args_cli.mppi_topk,
                              token_repeat=args_cli.mppi_repeat, seed=0, elite_carry=args_cli.mppi_elite,
                              start_temperature=args_cli.mppi_start_temp, start_plans=args_cli.mppi_start_plans,
                              prior_temperature=args_cli.mppi_prior_temp,
                              policy_samples=args_cli.mppi_policy_samples, policy_temperature=args_cli.mppi_policy_temp,
                              warm_frac=args_cli.mppi_warm_frac, warm_keep=args_cli.mppi_warm_keep)
    prior_logits_raw = prior_logits
    if args_cli.guide:
        guide_mod = _load(repro / "chip/planner/guide.py", "repro_guide")
        _head = guide_mod.GuideHead.load(args_cli.guide, device=dev)
        prior_logits = guide_mod.guided_logits(prior_logits_raw, _head, args_cli.guide_beta)
        print(f"[mppi] 引导头 {args_cli.guide} beta={args_cli.guide_beta}", flush=True)
    planner = mppi_mod.TokenMPPI(cfg, prior_logits, decode, K, device=dev,
                                 policy_logits=policy_logits if args_cli.mppi_policy_samples > 0 else None)

    env.reset()
    world.observe()
    world.take_snapshot()

    if args_cli.mppi_mode == "fidelity":
        # 从同一快照出发：A) 恢复后按先验采 30 个 token 跑 30 步；B) 恢复后同样 token 再跑；比较 env0，以及同一轮内 env0 vs env1。
        g = torch.Generator(device="cpu").manual_seed(0)
        toks = []
        def run_once(record_toks):
            world.reset_to_snapshot(uenv.num_envs)
            traj = []
            for i in range(30):
                obs = world.prop()
                if record_toks:
                    lg = prior_logits(obs)
                    tk = torch.multinomial(torch.softmax(lg[:1], -1).cpu(), 1, generator=g).squeeze(-1).to(dev).expand(uenv.num_envs)
                    toks.append(tk.clone())
                else:
                    tk = toks[i]
                world.step(decode(obs, tk))
                traj.append(uenv.robot.data.root_pos_w[:2, :3].clone())
            return torch.stack(traj)
        A = run_once(True); B = run_once(False)
        d_ab = (A - B).norm(dim=-1); d_01 = (A[:, 0] - A[:, 1]).norm(dim=-1)
        print(f"[fidelity] 恢复后重放 env0 偏差: 最大 {d_ab[:,0].max():.4f} m | 同轮 env0 vs env1: 最大 {d_01.max():.4f} m | 高度 {A[-1,0,2]:.3f}", flush=True)
        env.close()
        return

    # 录像：复用他们的 StreamingRecordVideo 包装器（--video 时 run.py 已把它套在 env 外层）。
    # 我们绕过了 gym 的 step，所以每个真实步之后手动抓一帧。128 份副本在真实步后状态完全相同，画面里只会看到一个机器人。
    rec = None
    if getattr(args_cli, "video", False):
        e = env
        while e is not None and not hasattr(e, "start_recording"):
            e = getattr(e, "env", None)
        rec = e
        if rec is not None:
            rec.episode_trigger = None   # 由我们按 episode 手动开关，避免 reset() 另起一个文件
        print(f"[mppi] 录像包装器: {type(rec).__name__ if rec else '未找到'}", flush=True)

    if args_cli.mppi_mode == "scan":
        # 技能库扫描：副本 i 从同一个站立状态连续执行 token i（num_envs 应为 1024），记录骨盆高度轨迹、倾角、是否摔倒。
        # 回答"技能库里有没有蹲姿/低姿态 token"，为 crouch-at-goal 任务做可行性判断。约 1 分钟。
        world.observe(); world.take_snapshot(); world.reset_to_snapshot(uenv.num_envs)
        toks = torch.arange(uenv.num_envs, device=dev) % K
        hs, tilts, fallen = [], [], torch.zeros(uenv.num_envs, dtype=torch.bool, device=dev)
        with torch.no_grad():
            for t in range(args_cli.mppi_steps):
                act = decode(world.prop(), toks)
                world._physics_step(act); world.observe()
                d = uenv.robot.data
                hs.append(d.root_pos_w[:, 2].clone()); tilts.append(world._tilt_deg().clone()); fallen |= world._fallen()
        H = torch.stack(hs, 1).cpu().numpy(); T = torch.stack(tilts, 1).cpu().numpy(); F = fallen.cpu().numpy()
        out = {"token": toks.cpu().tolist(), "h_min": H.min(1).tolist(), "h_end": H[:, -1].tolist(), "h_mean_last": H[:, -10:].mean(1).tolist(),
               "tilt_max": T.max(1).tolist(), "tilt_end": T[:, -1].tolist(), "fallen": F.tolist(), "steps": args_cli.mppi_steps}
        pth = f"/data/inspect/nav_release/token_scan{args_cli.mppi_tag}.json"; os.makedirs(os.path.dirname(pth), exist_ok=True)
        json.dump(out, open(pth, "w"))
        ok = ~F; he = H[:, -1]
        print(f"[scan] {uenv.num_envs} tokens × {args_cli.mppi_steps} steps: 摔倒 {int(F.sum())}；未摔倒者末段骨盆高度 "
              f"<0.45: {int(((he < 0.45) & ok).sum())}, 0.45–0.55: {int(((he >= 0.45) & (he < 0.55) & ok).sum())}, "
              f"0.55–0.65: {int(((he >= 0.55) & (he < 0.65) & ok).sum())}, ≥0.65: {int(((he >= 0.65) & ok).sum())}", flush=True)
        low = np.argsort(np.where(ok, he, 9.0))[:15]
        print("[scan] 最矮且未摔的 token:", [(int(toks[i]), round(float(he[i]), 3), round(float(T[i, -1]), 1)) for i in low], flush=True)
        print(f"[scan] → {pth}", flush=True)
        env.close(); return

    results = []
    for ep in range(args_cli.mppi_episodes):
        torch.manual_seed(args_cli.mppi_seed + ep); np.random.seed(args_cli.mppi_seed + ep)
        if ep > 0:
            env.reset()
            planner.reset(); wp_planner.reset()
            world._last_obs = None; world._dirty = True; world._true_goal_w = None
            world.observe(); world.take_snapshot()
        if args_cli.nogo_mid > 0:
            # 每局把禁区放在起点→目标连线的中点：PPO 径直走必定穿过
            _g = world.goal_xy_w()[0]; _p = world._pelvis_xy()[0]; _m = 0.5 * (_g + _p)
            world.cost.nogo_xy = ((float(_m[0]), float(_m[1]), args_cli.nogo_mid),)
            print(f"[mppi] ep{ep} 禁区 中点 ({_m[0]:.2f}, {_m[1]:.2f}) r={args_cli.nogo_mid}", flush=True)
        log, tok, t0, info = [], None, time.time(), {}
        outcome = "timeout"
        src_count = {}
        wp_cur, nogo_steps = None, 0
        rec_rp, rec_rq, rec_dq = [], [], []
        if rec is not None:
            rec.start_recording(f"{args_cli.mppi_mode}{args_cli.mppi_tag}-ep{ep}")
            rec._capture_frame()
        push_rng = np.random.RandomState(1000 + args_cli.mppi_seed + ep)   # 同一局所有方法受到相同的推
        n_push = 0
        exp_prop, exp_tgt, exp_lg, exp_tok, exp_q0, exp_stok, exp_scost = [], [], [], [], [], [], []
        crouch_cnt, crouch_ok = 0, False
        for t in range(args_cli.mppi_steps):
            if args_cli.push_speed > 0:
                _ts = t * world.dt - args_cli.push_start
                if _ts >= -1e-9 and abs(_ts / args_cli.push_every - round(_ts / args_cli.push_every)) * args_cli.push_every < world.dt / 2:
                    _a = push_rng.uniform(0, 2 * np.pi)
                    world._pending_push = (args_cli.push_speed * np.cos(_a), args_cli.push_speed * np.sin(_a))
                    n_push += 1
            obs = world.prop()
            if args_cli.mppi_mode == "mppi":
                if t % cfg.token_repeat == 0:
                    world.update_carrot()
                    if args_cli.mppi_exp:
                        _o = world.prop(); _lg = prior_logits_raw({k: v[:1] for k, v in _o.items()})[0]
                        exp_prop.append(_o["prop"][0].reshape(-1).float().cpu().numpy())
                        exp_tgt.append(_o["target_location"][0].reshape(-1).float().cpu().numpy())
                        exp_lg.append(_lg.float().cpu().numpy().astype(np.float16))
                    res = planner.plan(world); tok = res.token
                    if args_cli.mppi_exp:
                        exp_tok.append(int(tok))
                        # 软标签：规划器对第一步 token 的加权分布 q0（S 条候选按代价加权），以及每条候选的首 token 与代价
                        exp_q0.append(res.q0.float().cpu().numpy().astype(np.float16))
                        exp_stok.append(res.traj_tokens[:, 0].cpu().numpy().astype(np.int16))
                        exp_scost.append(res.costs.float().cpu().numpy().astype(np.float32))
                    info = {"best": round(res.best_cost, 3), "ess": round(res.ess, 1), "src": res.best_src}
                    if getattr(world, "_carrot", None) is not None:
                        info["carrot"] = [round(v, 2) for v in world._carrot]
                    src_count[res.best_src] = src_count.get(res.best_src, 0) + 1
                    world.reset_to_snapshot(uenv.num_envs)   # 想象结束后副本停在想象终点：解码真实动作前必须先回到真实状态
                action = decode({k: v[:1] for k, v in world.prop().items()}, tok[None])[0]
            elif args_cli.mppi_mode == "wp":
                if t % wp_cfg.exec_steps == 0:
                    res = wp_planner.plan(world, world.goal_xy_w()); wp_cur = res.waypoint_w
                    info = {"best": round(res.best_cost, 3), "ess": round(res.ess, 1), "src": res.best_src,
                            "wp": [round(float(v), 2) for v in wp_cur]}
                    src_count[res.best_src] = src_count.get(res.best_src, 0) + 1
                r = world.real_step_toward(wp_cur, policy_action)
                action = None
            elif args_cli.mppi_mode == "prior":
                if t % cfg.token_repeat == 0:
                    tok = torch.distributions.Categorical(logits=prior_logits({k: v[:1] for k, v in obs.items()})).sample()[0]
                action = decode({k: v[:1] for k, v in obs.items()}, tok[None])[0]
            else:
                action = policy_action({k: v[:1] for k, v in obs.items()})[0]
            if action is not None:
                r = world.real_step(action)
            nogo_steps += int(r.get("nogo", False))
            if args_cli.mppi_record:
                _d = uenv.robot.data
                rec_rp.append((_d.root_pos_w[0] - uenv.scene.env_origins[0]).cpu().numpy())
                rec_rq.append(_d.root_quat_w[0].cpu().numpy())          # wxyz
                rec_dq.append(_d.joint_pos[0].cpu().numpy())
            if rec is not None:
                rec._capture_frame()
            log.append({"t": t * world.dt, **r, **info})
            if t % 25 == 0:
                print(f"[mppi] ep{ep} t={t * world.dt:5.2f}s dist {r['dist']:.2f} h {r['height']:.2f} {info}  ({time.time() - t0:.0f}s)", flush=True)
            if r["fallen"]:
                outcome = "fell"; break
            if args_cli.crouch_h > 0:
                crouch_cnt = crouch_cnt + 1 if (r["dist"] < 0.3 and r["height"] < args_cli.crouch_h + 0.05) else 0
                if crouch_cnt >= args_cli.crouch_hold:
                    outcome = "success"; crouch_ok = True; break
            elif r["dist"] < 0.3:
                outcome = "success"; break
        if rec is not None:
            rec.stop_recording()
        if args_cli.mppi_exp and exp_tok:
            _eo = Path(args_cli.mppi_out) / "records"; _eo.mkdir(parents=True, exist_ok=True)
            _pk = max(float(x.get("speed", 0.0)) for x in log) if log and "speed" in log[0] else float("nan")
            np.savez_compressed(_eo / f"exp_{args_cli.mppi_mode}{args_cli.mppi_tag}_s{args_cli.mppi_seed}_ep{ep}.npz",
                                prop=np.stack(exp_prop), tgt=np.stack(exp_tgt), prior_logits=np.stack(exp_lg),
                                token=np.array(exp_tok), q0=np.stack(exp_q0), samp_tok=np.stack(exp_stok), samp_cost=np.stack(exp_scost),
                                outcome=outcome, peak_speed=_pk, seed=args_cli.mppi_seed, ep=ep)
        if args_cli.mppi_record and rec_rp:
            _out = Path(args_cli.mppi_out) / "records"; _out.mkdir(parents=True, exist_ok=True)
            np.savez(_out / f"{args_cli.mppi_mode}{args_cli.mppi_tag}_s{args_cli.mppi_seed}_ep{ep}.npz",
                     fps=1.0 / world.dt, root_pos=np.stack(rec_rp), root_quat_wxyz=np.stack(rec_rq), joint_pos=np.stack(rec_dq),
                     joint_names=np.array(list(uenv.robot.data.joint_names)), goal_xy=world.goal_xy_w()[0].cpu().numpy(),
                     nogo=np.array(list(world.cost.nogo_xy), dtype=float).reshape(-1, 3), outcome=outcome)
            print(f"[mppi] 录制 {len(rec_rp)} 帧 → {_out}", flush=True)
        sp = [e.get("speed", 0.0) for e in log]; ti = [e.get("tilt_deg", 0.0) for e in log]
        gait = {"max_speed": max(sp), "end_speed": sum(sp[-10:]) / max(1, len(sp[-10:])), "max_tilt_deg": max(ti), "mean_tilt_deg": sum(ti) / max(1, len(ti))}
        results.append({"episode": ep, "outcome": outcome, "time_s": log[-1]["t"], "start_dist": log[0]["dist"], "final_dist": log[-1]["dist"],
                        "wall_s": round(time.time() - t0, 1), **gait, "best_src": src_count, "nogo_steps": nogo_steps, "pushes": n_push,
                        "nogo": list(world.cost.nogo_xy), "log": log,
                        "min_height": min(e.get("height", 9.0) for e in log), "reached": any(e["dist"] < 0.3 for e in log), "crouch_ok": crouch_ok})
        src_str = (" 最优来源 " + "/".join(f"{k}{v}" for k, v in sorted(src_count.items()))) if src_count else ""
        if world.cost.nogo_xy:
            src_str += f" 闯禁区 {nogo_steps} 步"
        if args_cli.crouch_h > 0:
            src_str += f" 到达 {'是' if results[-1]['reached'] else '否'} 最低骨盆 {results[-1]['min_height']:.2f} m 蹲稳 {'是' if crouch_ok else '否'}"
        print(f"[mppi] ep{ep} 结果: {outcome} 用时 {log[-1]['t']:.2f}s 起点距 {log[0]['dist']:.2f} m 终点距 {log[-1]['dist']:.2f} m "
              f"| 峰速 {gait['max_speed']:.2f} 末速 {gait['end_speed']:.2f} m/s 倾角 max {gait['max_tilt_deg']:.0f}° 均 {gait['mean_tilt_deg']:.1f}°{src_str}（墙钟 {time.time() - t0:.0f}s）", flush=True)

    n = len(results); succ = [r for r in results if r["outcome"] == "success"]
    if args_cli.crouch_h > 0:
        print(f"[mppi] 蹲下任务: 到达目标 {sum(r['reached'] for r in results)}/{n}，到达且蹲稳 {sum(r['crouch_ok'] for r in results)}/{n}，"
              f"最低骨盆高度均值 {sum(r['min_height'] for r in results) / max(1, n):.2f} m", flush=True)
    summary = {"mode": args_cli.mppi_mode, "episodes": n, "success": len(succ), "fell": sum(r["outcome"] == "fell" for r in results),
               "crouch_reached": sum(r["reached"] for r in results), "crouch_ok": sum(r["crouch_ok"] for r in results),
               "timeout": sum(r["outcome"] == "timeout" for r in results),
               "mean_time_success_s": (sum(r["time_s"] for r in succ) / len(succ)) if succ else None,
               "mean_max_speed": sum(r["max_speed"] for r in results) / n, "mean_max_tilt_deg": sum(r["max_tilt_deg"] for r in results) / n,
               "mean_tilt_deg": sum(r["mean_tilt_deg"] for r in results) / n,
               "mean_start_dist": sum(r["start_dist"] for r in results) / n,
               "nogo_violations": sum(r["nogo_steps"] > 0 for r in results)}
    print(f"[mppi] 汇总 {args_cli.mppi_mode}: 成功 {len(succ)}/{n}，摔倒 {summary['fell']}，超时 {summary['timeout']}，"
          f"成功局平均用时 {summary['mean_time_success_s'] if succ else float('nan'):.2f}s，平均起点距 {summary['mean_start_dist']:.2f} m，"
          f"峰速均 {summary['mean_max_speed']:.2f} m/s，倾角 max 均 {summary['mean_max_tilt_deg']:.0f}° 全程均 {summary['mean_tilt_deg']:.1f}°"
          + (f"，闯禁区局数 {summary['nogo_violations']}" if nav_cost.nogo_xy or args_cli.nogo_mid > 0 else ""), flush=True)
    out = Path(args_cli.mppi_out); out.mkdir(parents=True, exist_ok=True)
    name = f"{args_cli.mppi_mode}_S{uenv.num_envs}_H{args_cli.mppi_horizon}_R{args_cli.mppi_repeat}_N{n}{args_cli.mppi_tag}"
    (out / f"{name}.json").write_text(json.dumps({"args": vars(args_cli), "summary": summary, "episodes": results}, default=str))
    print(f"[mppi] → {out / name}.json", flush=True)
    env.close()
    return
    # =======================================================================================
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", type=Path, default=Path("/data/chip_release"))
    a = ap.parse_args()
    src = (a.release / "scripts/rl_games/run.py").read_text()
    assert "parser.add_argument(\"--eval_episodes\"" in src or "--eval_episodes" in src
    # 1) 加参数：插在第一个 add_argument 之前
    i = src.index("parser.add_argument(")
    src = src[:i] + MPPI_ARGS.strip("\n") + "\n" + src[i:]
    # 2) 把 runner.run 那段换成 MPPI 块
    j = src.index("    try:\n        runner.run(")
    k = src.index("if __name__ == \"__main__\":")
    src = src[:j] + MPPI_BLOCK + "\n\n" + src[k:]
    if "from pathlib import Path" not in src:
        src = "from pathlib import Path\n" + src
    # 3) 他们的入口是 try: main() finally: simulation_app.close()，close() 会在异常回溯打印前退出进程，报错被吞；先打印再关
    src = src.replace("    try:\n        main()\n    finally:",
                      "    try:\n        main()\n    except BaseException:\n        import traceback, sys; traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush(); raise\n    finally:")
    dst = a.release / "scripts/rl_games/plan_nav_mppi.py"
    dst.write_text(src)
    print("写入", dst)


if __name__ == "__main__":
    main()
