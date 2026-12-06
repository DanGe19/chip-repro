#!/usr/bin/env bash
# 打分设计消融：三组各 10 局，和基线 mppi_S128_H30_R3_N10.json 对比。
#   A fast   : 前进速度奖励 + top-k 8
#   B stable : 稳定项 ×3 + 骨盆 <0.65 m 硬罚
#   C both   : A + B
# 用法（Pod 上）：bash /data/chip-repro/scripts/pod_eval_ablation.sh
# 约 3 × 10 × 5 min ≈ 2.5 h；每组写一个 JSON 到 /data/inspect/nav_release/，全部结束写 /data/inspect/ablation_done.txt
set -u
cd /data/chip-repro && python3 scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
COMMON="--test --task Unitree-G1-SceneNavigation-Play-v0 --num_envs 128 --cfg_train vq_prior_ppo_nav \
  --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless \
  --mppi_mode mppi --mppi_steps 400 --mppi_horizon 30 --mppi_repeat 3 --mppi_lam 1.0 --mppi_prior_weight 0.01 --mppi_episodes 10 --mppi_seed 100"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $COMMON --mppi_tag "_$tag" "$@" > /data/inspect/abl_$tag.log 2>&1; grep -a '汇总' /data/inspect/abl_$tag.log | tail -1; }
rm -f /data/inspect/ablation_done.txt
run fast   --mppi_topk 8  --mppi_progress 0.5
run stable --mppi_topk 32 --mppi_stab_scale 3 --mppi_crouch 0.65
run both   --mppi_topk 8  --mppi_progress 0.5 --mppi_stab_scale 3 --mppi_crouch 0.65
date > /data/inspect/ablation_done.txt
echo "ablation done"
