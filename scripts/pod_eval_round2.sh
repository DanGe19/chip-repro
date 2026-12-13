#!/usr/bin/env bash
# 12/12 第二轮采样源实验（接 pod_eval_proposal.sh 的结论）。combo 基础，种子 100，各 10 局，都记录状态。
#   narrowR : narrow（先验 top-8、温度 0.7，零摔倒、步态最好）+ 到达奖励 2.0→4.0，救回停在目标圈外 0.35–0.5 m 的那几局。零训练。
#   mixPcap : mixP（32 条 PPO 提议）+ gaitA 的速度上限 1.0 m/s / 角速度罚：候选里有稳走的，打分再罚猛冲，看能否到 PPO 水平。非零训练。
# 新容器必须先跑过 pod_bootstrap.sh + pod_setup_chip_release.sh + isaaclab.sh --install none（见 AGENTS.md §5.6）。
# 结束写 /data/inspect/round2_done.txt，并自动关机。先确认第一局跑起来再放着不管。
set -u
cd /data/chip-repro && git pull -q --no-rebase --no-edit; /data/IsaacLab/isaaclab.sh -p scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
BASE="--test --task Unitree-G1-SceneNavigation-Play-v0 --num_envs 128 --cfg_train vq_prior_ppo_nav --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless --mppi_steps 400 --mppi_horizon 30 --mppi_repeat 3 --mppi_lam 1.0 --mppi_episodes 10 --mppi_seed 100 --mppi_mode mppi --mppi_prior_weight 0.01 --mppi_elite 2 --mppi_iters 2 --mppi_record"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $BASE --mppi_tag "_$tag" "$@" > /data/inspect/round2_$tag.log 2>&1; grep -a '汇总' /data/inspect/round2_$tag.log | tail -1; }
run narrowR --mppi_topk 8  --mppi_prior_temp 0.7 --mppi_reach_bonus 4.0
run mixPcap --mppi_topk 32 --mppi_reach_bonus 2.0 --mppi_policy_samples 32 --mppi_policy_temp 1.0 --mppi_speed_cap 1.0 --mppi_speed_weight 5 --mppi_angvel 0.5
date > /data/inspect/round2_done.txt
sleep 60; runpodctl stop pod "$RUNPOD_POD_ID" >> /data/inspect/autostop.log 2>&1
