#!/usr/bin/env bash
# 12/13 航点规划第一轮（AGENTS.md "Decision (13 Dec)"）。种子 100，各 10 局，记录状态。
#   wp0    : 空房间导航，航点规划（冻结 PPO 当司机）。验证不比 PPO 差；期望接近 10/10、步态同 PPO。
#   ppoN   : PPO 单独 + 起点/目标中点放半径 0.5 m 的禁区。PPO 看不见禁区，预期大多数局闯禁区（基线）。
#   wpN    : 航点规划 + 同样禁区 + 禁区代价。主结果：到达且不闯。
# 新容器先跑 bootstrap/chip_release/isaaclab --install none（AGENTS.md §5.6）。结束写 waypoint_done.txt 并自动关机。
set -u
cd /data/chip-repro && git checkout -- . 2>/dev/null; git pull -q --no-rebase --no-edit; /data/IsaacLab/isaaclab.sh -p scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
BASE="--test --task Unitree-G1-SceneNavigation-Play-v0 --num_envs 128 --cfg_train vq_prior_ppo_nav --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless --mppi_steps 400 --mppi_episodes 10 --mppi_seed 100 --mppi_record"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $BASE --mppi_tag "_$tag" "$@" > /data/inspect/wp_$tag.log 2>&1; grep -a '汇总' /data/inspect/wp_$tag.log | tail -1; }
run wp0  --mppi_mode wp --wp_n 3 --wp_seg 25 --wp_exec 25 --wp_iters 2
run ppoN --mppi_mode policy --nogo_mid 0.5
run wpN  --mppi_mode wp --wp_n 3 --wp_seg 25 --wp_exec 25 --wp_iters 2 --nogo_mid 0.5
date > /data/inspect/waypoint_done.txt
sleep 60; runpodctl stop pod "$RUNPOD_POD_ID" >> /data/inspect/autostop.log 2>&1
