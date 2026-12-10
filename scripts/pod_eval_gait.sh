#!/usr/bin/env bash
# 12/10 步态质量轮：视频发现规划器是"冲"到目标的（1.6 m/s、前倾）。在 combo 基础上加步态代价，种子 100，各 10 局。
#   gaitA : combo + 速度上限 1.0 m/s（超出部分二次罚 ×5）+ 角速度罚 0.5
#   gaitB : gaitA + 先验权重 0.01 → 0.1（让搜索更贴近先验认为自然的动作）
#   gaitC : gaitB + 关节加速度罚 0.5
# 结束写 /data/inspect/gait_done.txt，并自动关机
set -u
cd /data/chip-repro && git pull -q; python3 scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
BASE="--test --task Unitree-G1-SceneNavigation-Play-v0 --num_envs 128 --cfg_train vq_prior_ppo_nav --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless --mppi_steps 400 --mppi_horizon 30 --mppi_repeat 3 --mppi_lam 1.0 --mppi_topk 32 --mppi_episodes 10 --mppi_seed 100 --mppi_mode mppi --mppi_elite 2 --mppi_reach_bonus 2.0 --mppi_iters 2 --mppi_record"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $BASE --mppi_tag "_$tag" "$@" > /data/inspect/gait_$tag.log 2>&1; grep -a '汇总' /data/inspect/gait_$tag.log | tail -1; }
run gaitA --mppi_prior_weight 0.01 --mppi_speed_cap 1.0 --mppi_speed_weight 5 --mppi_angvel 0.5
run gaitB --mppi_prior_weight 0.1  --mppi_speed_cap 1.0 --mppi_speed_weight 5 --mppi_angvel 0.5
run gaitC --mppi_prior_weight 0.1  --mppi_speed_cap 1.0 --mppi_speed_weight 5 --mppi_angvel 0.5 --mppi_jacc 0.5
date > /data/inspect/gait_done.txt
sleep 60; runpodctl stop pod "$RUNPOD_POD_ID" >> /data/inspect/autostop.log 2>&1
