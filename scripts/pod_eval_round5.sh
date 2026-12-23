#!/usr/bin/env bash
# 12/23 第五轮：蹲下任务（PPO 做不到的新技能）+ 经验库收集（训练引导头用）。
#   crouch_ppo : PPO 单独，蹲下判定（预计 0/10：它只会站着）                                  ~5 min
#   crouch_wL  : warmL + 蹲下代价（目标 0.5 m 内骨盆压到 0.50 m 并保持 0.5 s），同时记录经验库    ~45 min
#   crouch_wp  : 航点规划（冻结 PPO 当司机）+ 蹲下判定（预计 0/10）                               ~30 min
#   exp_s100/200/300 : warmL 空房间三个种子，记录经验库（状态、目标特征、先验 logits、执行 token）   ~35 min × 3
# 时间预算：开机满 3.5 h 不再启动新组（run() 里 T0 判断由启动脚本注入）。全部结束自动关机。余额需 ≥ $4。
set -u
cd /data/chip-repro && git checkout -- . 2>/dev/null; git pull -q --no-rebase --no-edit; /data/IsaacLab/isaaclab.sh -p scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
COMMON="--test --task Unitree-G1-SceneNavigation-Play-v0 --cfg_train vq_prior_ppo_nav --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless --mppi_steps 400 --mppi_episodes 10 --mppi_record"
WARML="--mppi_mode mppi --mppi_lam 1.0 --mppi_prior_weight 0.01 --mppi_elite 2 --mppi_reach_bonus 2.0 --mppi_iters 2 --mppi_topk 8 --mppi_prior_temp 0.7 --mppi_warm_frac 0.75 --mppi_warm_keep 0.8 --mppi_horizon 40 --mppi_repeat 8"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $COMMON --mppi_tag "_$tag" "$@" > /data/inspect/r5_$tag.log 2>&1; grep -a '汇总' /data/inspect/r5_$tag.log | tail -1; }
run crouch_ppo --num_envs 128 --mppi_seed 100 --mppi_mode policy --crouch_h 0.50
run crouch_wL  --num_envs 128 --mppi_seed 100 $WARML --crouch_h 0.50 --crouch_w 10 --mppi_exp
run crouch_wp  --num_envs 128 --mppi_seed 100 --mppi_mode wp --crouch_h 0.50
run exp_s100   --num_envs 128 --mppi_seed 100 $WARML --mppi_exp
run exp_s200   --num_envs 128 --mppi_seed 200 $WARML --mppi_exp
run exp_s300   --num_envs 128 --mppi_seed 300 $WARML --mppi_exp
date > /data/inspect/round5_done.txt
sleep 60; runpodctl stop pod "$RUNPOD_POD_ID" >> /data/inspect/autostop.log 2>&1
