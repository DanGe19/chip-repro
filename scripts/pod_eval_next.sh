#!/usr/bin/env bash
# 12/14：一次开机跑完两件事（按价值排序，钱不够时后面的可能跑不完）。种子 100，各 10 局，记录状态。
#   wpG    : 航点规划 + 禁区 + 绕禁区最短路径代价（--nogo_geodesic）。修 wpN 停在禁区旁的局部极小。约 30 分钟。
#   warmL  : token 规划，narrow + 热启动 + 长 token（保持 8 步、视野 40 步）。约 2.5 小时。
#   warm   : token 规划，narrow + 热启动（保持 3 步、视野 30 步）。约 2.5 小时。
# 新容器先跑 bootstrap/chip_release/isaaclab --install none（AGENTS.md §5.6）。结束写 next_done.txt 并自动关机。
set -u
cd /data/chip-repro && git checkout -- . 2>/dev/null; git pull -q --no-rebase --no-edit; /data/IsaacLab/isaaclab.sh -p scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
COMMON="--test --task Unitree-G1-SceneNavigation-Play-v0 --num_envs 128 --cfg_train vq_prior_ppo_nav --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless --mppi_steps 400 --mppi_episodes 10 --mppi_seed 100 --mppi_record"
TOKEN="--mppi_mode mppi --mppi_lam 1.0 --mppi_prior_weight 0.01 --mppi_elite 2 --mppi_reach_bonus 2.0 --mppi_iters 2 --mppi_topk 8 --mppi_prior_temp 0.7 --mppi_warm_frac 0.75 --mppi_warm_keep 0.8"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $COMMON --mppi_tag "_$tag" "$@" > /data/inspect/next_$tag.log 2>&1; grep -a '汇总' /data/inspect/next_$tag.log | tail -1; }
run wpG   --mppi_mode wp --wp_n 3 --wp_seg 25 --wp_exec 25 --wp_iters 2 --nogo_mid 0.5 --nogo_geodesic
run warmL $TOKEN --mppi_horizon 40 --mppi_repeat 8
run warm  $TOKEN --mppi_horizon 30 --mppi_repeat 3
date > /data/inspect/next_done.txt
sleep 60; runpodctl stop pod "$RUNPOD_POD_ID" >> /data/inspect/autostop.log 2>&1
