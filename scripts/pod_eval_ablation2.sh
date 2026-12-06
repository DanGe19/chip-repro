#!/usr/bin/env bash
# 消融第二轮：等第一轮（ablation_done.txt）结束后自动开跑。
#   D goal3  : 目标项 ×3（靠近目标的分量加大，稳定项不变）
#   E term30 : 终点项 10 → 30（只看终点离目标多远，鼓励整段 horizon 都朝目标走）
# 用法：nohup bash /data/chip-repro/scripts/pod_eval_ablation2.sh > /data/inspect/ablation2.log 2>&1 &
set -u
while [ ! -f /data/inspect/ablation_done.txt ]; do sleep 60; done
cd /data/chip-repro && git pull -q; python3 scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
COMMON="--test --task Unitree-G1-SceneNavigation-Play-v0 --num_envs 128 --cfg_train vq_prior_ppo_nav \
  --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless \
  --mppi_mode mppi --mppi_steps 400 --mppi_horizon 30 --mppi_repeat 3 --mppi_lam 1.0 --mppi_prior_weight 0.01 --mppi_topk 32 --mppi_episodes 10 --mppi_seed 100"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $COMMON --mppi_tag "_$tag" "$@" > /data/inspect/abl_$tag.log 2>&1; grep -a '汇总' /data/inspect/abl_$tag.log | tail -1; }
rm -f /data/inspect/ablation2_done.txt
run goal3  --mppi_goal_scale 3
run term30 --mppi_terminal_scale 30
date > /data/inspect/ablation2_done.txt
echo "ablation2 done"
