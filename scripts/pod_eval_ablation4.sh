#!/usr/bin/env bash
# 第四轮（12/06）：最后半米 + 精英继承。
#   H reach    : elite8 + 进圈奖励 2.0（每步 dist<0.3 给 -2）
#   I sqrt     : elite8 + 距离项用 sqrt（近处梯度更大）
#   G it2      : elite8 + 两轮精炼（昨晚没跑完的上限实验，每局约 15 min）
# 用法：nohup bash /data/chip-repro/scripts/pod_eval_ablation4.sh > /data/inspect/ablation4.log 2>&1 &
set -u
cd /data/chip-repro && python3 scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
COMMON="--test --task Unitree-G1-SceneNavigation-Play-v0 --num_envs 128 --cfg_train vq_prior_ppo_nav \
  --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless \
  --mppi_mode mppi --mppi_steps 400 --mppi_horizon 30 --mppi_repeat 3 --mppi_lam 1.0 --mppi_prior_weight 0.01 --mppi_topk 32 --mppi_episodes 10 --mppi_seed 100"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $COMMON --mppi_tag "_$tag" "$@" > /data/inspect/abl_$tag.log 2>&1; grep -a '汇总' /data/inspect/abl_$tag.log | tail -1; }
rm -f /data/inspect/ablation4_done.txt
run reach      --mppi_elite 8 --mppi_reach_bonus 2.0
run sqrt       --mppi_elite 8 --mppi_dist_power 0.5
run elite8_it2 --mppi_elite 8 --mppi_iters 2
date > /data/inspect/ablation4_done.txt
echo "ablation4 done"
