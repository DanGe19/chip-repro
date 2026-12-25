#!/usr/bin/env bash
# 12/26 第七轮：训引导头 + 验证。先在本机（GPU Pod，内存够）用第六轮经验库训引导头，再用它跑：
#   g_s100/200/300 : 引导头 + warmL，空房间三个种子（对比 27/30、峰速 1.6、倾角）                 ~35 min × 3
#   g_push         : 引导头 + warmL + 推力（对比 warmL 7/10 2 摔、PPO 9/10 1 摔）                   ~35 min
#   g_S32          : 引导头 + warmL，32 副本（对比 9/10）                                            ~20 min
# 预算 3 h；全部结束自动关机。余额需 >= $3。
set -u
cd /data/chip-repro && git checkout -- . 2>/dev/null; git pull -q --no-rebase --no-edit; /data/IsaacLab/isaaclab.sh -p scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
COMMON="--test --task Unitree-G1-SceneNavigation-Play-v0 --cfg_train vq_prior_ppo_nav --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless --mppi_steps 400 --mppi_episodes 10 --mppi_record"
WARML="--mppi_mode mppi --mppi_lam 1.0 --mppi_prior_weight 0.01 --mppi_elite 2 --mppi_reach_bonus 2.0 --mppi_iters 2 --mppi_topk 8 --mppi_prior_temp 0.7 --mppi_warm_frac 0.75 --mppi_warm_keep 0.8 --mppi_horizon 40 --mppi_repeat 8"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $COMMON --mppi_tag "_$tag" "$@" > /data/inspect/r7_$tag.log 2>&1; grep -a '汇总' /data/inspect/r7_$tag.log | tail -1; }
GUIDE=/data/inspect/guide/guide_r6.pt
mkdir -p /data/inspect/guide
if [ ! -f "$GUIDE" ]; then
  echo "== train_guide $(date)"
  /data/IsaacLab/isaaclab.sh -p /data/chip-repro/scripts/train_guide.py --records /data/inspect/nav_release/records --out "$GUIDE" --max_speed 1.6 --epochs 40 --pattern 'exp_mppi_exp_*.npz' > /data/inspect/r7_train_guide.log 2>&1
  grep -v '^\[INFO\]' /data/inspect/r7_train_guide.log | tail -6
fi
[ -f "$GUIDE" ] || { echo "引导头训练失败，停止"; runpodctl stop pod "$RUNPOD_POD_ID"; exit 1; }
G="--guide $GUIDE --guide_beta 1.0"
run g_s100 --num_envs 128 --mppi_seed 100 $WARML $G
run g_push --num_envs 128 --mppi_seed 100 $WARML $G --push_speed 0.8
run g_s200 --num_envs 128 --mppi_seed 200 $WARML $G
run g_s300 --num_envs 128 --mppi_seed 300 $WARML $G
run g_S32  --num_envs 32  --mppi_seed 100 $WARML $G
date > /data/inspect/round7_done.txt
sleep 60; runpodctl stop pod "$RUNPOD_POD_ID" >> /data/inspect/autostop.log 2>&1
