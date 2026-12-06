#!/usr/bin/env bash
# 第五轮：精英数量。H 组显示精英 8 条让"起步难"的局更难起步（原地方案被反复带回）。
#   J elite2_reach : 精英只留 2 条 + 进圈奖励
#   K elite1_reach : 精英只留 1 条 + 进圈奖励
# 等第四轮结束（ablation4_done.txt）后自动开跑。
# 用法：setsid nohup bash /data/chip-repro/scripts/pod_eval_ablation5.sh < /dev/null > /data/inspect/ablation5.log 2>&1 &
set -u
while [ ! -f /data/inspect/ablation4_done.txt ]; do sleep 60; done
cd /data/chip-repro && git pull -q; python3 scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
COMMON="--test --task Unitree-G1-SceneNavigation-Play-v0 --num_envs 128 --cfg_train vq_prior_ppo_nav \
  --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless \
  --mppi_mode mppi --mppi_steps 400 --mppi_horizon 30 --mppi_repeat 3 --mppi_lam 1.0 --mppi_prior_weight 0.01 --mppi_topk 32 --mppi_episodes 10 --mppi_seed 100"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $COMMON --mppi_tag "_$tag" "$@" > /data/inspect/abl_$tag.log 2>&1; grep -a '汇总' /data/inspect/abl_$tag.log | tail -1; }
rm -f /data/inspect/ablation5_done.txt
run elite2_reach --mppi_elite 2 --mppi_reach_bonus 2.0
run elite1_reach --mppi_elite 1 --mppi_reach_bonus 2.0
date > /data/inspect/ablation5_done.txt
echo "ablation5 done"
