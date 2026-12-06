#!/usr/bin/env bash
# 第三轮：改采样而不是改权重。
#   F elite8      : 精英继承 8 条（上次最好的方案平移后原样放回候选池）
#   G elite8_it2  : 精英继承 + 2 轮精炼（第 2 轮按第 1 轮加权直方图重采）——每局约 2 倍时间
# 用法：nohup bash /data/chip-repro/scripts/pod_eval_ablation3.sh > /data/inspect/ablation3.log 2>&1 &
set -u
cd /data/chip-repro && python3 scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
COMMON="--test --task Unitree-G1-SceneNavigation-Play-v0 --num_envs 128 --cfg_train vq_prior_ppo_nav \
  --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless \
  --mppi_mode mppi --mppi_steps 400 --mppi_horizon 30 --mppi_repeat 3 --mppi_lam 1.0 --mppi_prior_weight 0.01 --mppi_topk 32 --mppi_episodes 10 --mppi_seed 100"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $COMMON --mppi_tag "_$tag" "$@" > /data/inspect/abl_$tag.log 2>&1; grep -a '汇总' /data/inspect/abl_$tag.log | tail -1; }
rm -f /data/inspect/ablation3_done.txt
run elite8     --mppi_elite 8
run elite8_it2 --mppi_elite 8 --mppi_iters 2
date > /data/inspect/ablation3_done.txt
echo "ablation3 done"
