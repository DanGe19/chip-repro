#!/usr/bin/env bash
# 12/14 token 规划 + Whole-Body MPPI 式热启动（均值 = 当前最优 token 序列，75% 副本逐位以 20% 概率换 token）。
# 都在 narrow（先验 top-8、温度 0.7；5/10、零摔倒）基础上，种子 100，各 10 局，记录状态。
#   warm   : 只加热启动（token 保持 3 步、视野 30 步 = 10 个 token）——单看"均值+扰动"的作用
#   warmL  : 热启动 + 长 token（保持 8 步、视野 40 步 = 5 个 token，0.8 s）——变量更少、看得更远
# 新容器先跑 bootstrap/chip_release/isaaclab --install none（AGENTS.md §5.6）。结束写 warm_done.txt 并自动关机。
set -u
cd /data/chip-repro && git checkout -- . 2>/dev/null; git pull -q --no-rebase --no-edit; /data/IsaacLab/isaaclab.sh -p scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
BASE="--test --task Unitree-G1-SceneNavigation-Play-v0 --num_envs 128 --cfg_train vq_prior_ppo_nav --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless --mppi_steps 400 --mppi_lam 1.0 --mppi_episodes 10 --mppi_seed 100 --mppi_mode mppi --mppi_prior_weight 0.01 --mppi_elite 2 --mppi_reach_bonus 2.0 --mppi_iters 2 --mppi_topk 8 --mppi_prior_temp 0.7 --mppi_warm_frac 0.75 --mppi_warm_keep 0.8 --mppi_record"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $BASE --mppi_tag "_$tag" "$@" > /data/inspect/warm_$tag.log 2>&1; grep -a '汇总' /data/inspect/warm_$tag.log | tail -1; }
run warm  --mppi_horizon 30 --mppi_repeat 3
run warmL --mppi_horizon 40 --mppi_repeat 8
date > /data/inspect/warm_done.txt
sleep 60; runpodctl stop pod "$RUNPOD_POD_ID" >> /data/inspect/autostop.log 2>&1
