#!/usr/bin/env bash
# 补跑多种子 + 起步温度修法。新 Pod 上 bootstrap 完再跑。
#   combo_s300            : 昨晚只跑了 7 局，重跑满 10 局
#   mppi_s200/s300        : 基线的另外两个种子
#   policy_s200/s300      : PPO 的另外两个种子（每局几秒）
#   combo_start_s{100,200,300}: combo + 起步温度 2.0（前 10 次规划，约 1.8 s）
# 结束写 /data/inspect/seeds2_done.txt
set -u
cd /data/chip-repro && git pull -q; python3 scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
BASE="--test --task Unitree-G1-SceneNavigation-Play-v0 --num_envs 128 --cfg_train vq_prior_ppo_nav --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless --mppi_steps 400 --mppi_horizon 30 --mppi_repeat 3 --mppi_lam 1.0 --mppi_prior_weight 0.01 --mppi_topk 32 --mppi_episodes 10"
COMBO="--mppi_mode mppi --mppi_elite 2 --mppi_reach_bonus 2.0 --mppi_iters 2"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $BASE --mppi_tag "_$tag" "$@" > /data/inspect/seed_$tag.log 2>&1; grep -a '汇总' /data/inspect/seed_$tag.log | tail -1; }
for S in 200 300; do run policy_s$S --mppi_mode policy --mppi_seed $S; done
run combo_s300 $COMBO --mppi_seed 300
for S in 100 200 300; do run combo_start_s$S $COMBO --mppi_seed $S --mppi_start_temp 2.0 --mppi_start_plans 10; done
for S in 200 300; do run mppi_s$S --mppi_mode mppi --mppi_seed $S; done
date > /data/inspect/seeds2_done.txt
