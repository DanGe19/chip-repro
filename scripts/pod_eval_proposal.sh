#!/usr/bin/env bash
# 12/11 采样源轮：三轮步态代价消融证明"调打分"到顶了——候选里本来就缺"稳稳朝目标走"的方案。这轮改采样源，combo 基础，种子 100，各 10 局。
#   mixP   : 128 条候选里 32 条来自作者的 PPO 高层策略（1 条 argmax + 31 条按策略分布采），其余 96 条仍按先验采。非零训练，但不训练。
#   narrow : 零训练。先验温度 0.7 + 只在先验 top-8 token 里采（候选更像先验最确信的"自然步态"），距离代价仍主导选择。
# 结束写 /data/inspect/proposal_done.txt，并自动关机
set -u
cd /data/chip-repro && git pull -q --no-rebase --no-edit; /data/IsaacLab/isaaclab.sh -p scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
BASE="--test --task Unitree-G1-SceneNavigation-Play-v0 --num_envs 128 --cfg_train vq_prior_ppo_nav --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless --mppi_steps 400 --mppi_horizon 30 --mppi_repeat 3 --mppi_lam 1.0 --mppi_episodes 10 --mppi_seed 100 --mppi_mode mppi --mppi_prior_weight 0.01 --mppi_elite 2 --mppi_reach_bonus 2.0 --mppi_iters 2 --mppi_record"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $BASE --mppi_tag "_$tag" "$@" > /data/inspect/proposal_$tag.log 2>&1; grep -a '汇总' /data/inspect/proposal_$tag.log | tail -1; }
run mixP   --mppi_topk 32 --mppi_policy_samples 32 --mppi_policy_temp 1.0
run narrow --mppi_topk 8  --mppi_prior_temp 0.7
date > /data/inspect/proposal_done.txt
sleep 60; runpodctl stop pod "$RUNPOD_POD_ID" >> /data/inspect/autostop.log 2>&1
