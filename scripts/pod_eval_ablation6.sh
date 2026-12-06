#!/usr/bin/env bash
# 第六轮：三合一。等第五轮（ablation5_done.txt）结束后自动开跑。
#   L combo : 精英 2 + 进圈奖励 2.0 + 两轮精炼（每局约 15 min）
# 用法：setsid nohup bash /data/chip-repro/scripts/pod_eval_ablation6.sh < /dev/null > /data/inspect/ablation6.log 2>&1 &
set -u
while [ ! -f /data/inspect/ablation5_done.txt ]; do sleep 60; done
cd /data/chip-repro && git pull -q; python3 scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
COMMON="--test --task Unitree-G1-SceneNavigation-Play-v0 --num_envs 128 --cfg_train vq_prior_ppo_nav \
  --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless \
  --mppi_mode mppi --mppi_steps 400 --mppi_horizon 30 --mppi_repeat 3 --mppi_lam 1.0 --mppi_prior_weight 0.01 --mppi_topk 32 --mppi_episodes 10 --mppi_seed 100"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $COMMON --mppi_tag "_$tag" "$@" > /data/inspect/abl_$tag.log 2>&1; grep -a '汇总' /data/inspect/abl_$tag.log | tail -1; }
rm -f /data/inspect/ablation6_done.txt
run combo --mppi_elite 2 --mppi_reach_bonus 2.0 --mppi_iters 2
date > /data/inspect/ablation6_done.txt
echo "ablation6 done"
