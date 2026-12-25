#!/usr/bin/env bash
# 第八轮：软标签经验库 → 引导头 → 验证，一次开机完成。
#   1) exp2_s100/200/300：warmL 空房间 3 种子，记录 q0 软标签（新格式）                ~35 min × 3
#   2) 训引导头（soft 目标，早停）；若没有一轮比纯先验好 → 跳过验证直接关机
#   3) g_s100 / g_push / g_S32：引导头 + warmL 验证                                    ~35+35+20 min
# 预算 4 h；全部结束自动关机。余额需 >= $4。
set -u
# 新 Pod 的容器是全新的：Isaac Lab 的 CHIP 任务注册、依赖都要重做（否则实验会在启动时静默退出）
if [ ! -f /tmp/.pod_setup_done ]; then
  cd /data/chip-repro && bash scripts/pod_setup_chip_release.sh > /data/inspect/setup_$(date +%s).log 2>&1
  (cd /data/IsaacLab && ./isaaclab.sh --install none >> /data/inspect/setup_last.log 2>&1)
  touch /tmp/.pod_setup_done
fi
cd /data/chip-repro && git checkout -- . 2>/dev/null; git pull -q --no-rebase --no-edit; /data/IsaacLab/isaaclab.sh -p scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
COMMON="--test --task Unitree-G1-SceneNavigation-Play-v0 --cfg_train vq_prior_ppo_nav --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless --mppi_steps 400 --mppi_episodes 10 --mppi_record"
WARML="--mppi_mode mppi --mppi_lam 1.0 --mppi_prior_weight 0.01 --mppi_elite 2 --mppi_reach_bonus 2.0 --mppi_iters 2 --mppi_topk 8 --mppi_prior_temp 0.7 --mppi_warm_frac 0.75 --mppi_warm_keep 0.8 --mppi_horizon 40 --mppi_repeat 8"
T0=$(date +%s); BUDGET=$((4*3600))
run() { tag=$1; shift; if [ $(( $(date +%s) - T0 )) -gt $BUDGET ]; then echo "超预算，跳过 $tag"; return; fi; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $COMMON --mppi_tag "_$tag" "$@" > /data/inspect/r8_$tag.log 2>&1; grep -a '汇总' /data/inspect/r8_$tag.log | tail -1; }
G_SEEDS="100 200 300"
for s in $G_SEEDS; do run exp2_s$s --num_envs 128 --mppi_seed $s $WARML --mppi_exp; done
GUIDE=/data/inspect/guide/guide_r8.pt
mkdir -p /data/inspect/guide
echo "== train_guide $(date)"
/data/IsaacLab/isaaclab.sh -p /data/chip-repro/scripts/train_guide.py --records /data/inspect/nav_release/records --out "$GUIDE" \
  --max_speed 1.6 --epochs 60 --target soft --pattern 'exp_mppi_exp2_*.npz' > /data/inspect/r8_train_guide.log 2>&1
grep -v '^\[INFO\]' /data/inspect/r8_train_guide.log | tail -8
if [ ! -f "$GUIDE" ] || grep -q '警告：没有任何一轮比纯先验好' /data/inspect/r8_train_guide.log; then
  echo "引导头没有超过先验，跳过验证"; date > /data/inspect/round8_done.txt
  sleep 30; runpodctl stop pod "$RUNPOD_POD_ID" >> /data/inspect/autostop.log 2>&1; exit 0
fi
G="--guide $GUIDE --guide_beta 1.0"
run g_s100 --num_envs 128 --mppi_seed 100 $WARML $G
run g_push --num_envs 128 --mppi_seed 100 $WARML $G --push_speed 0.8
run g_S32  --num_envs 32  --mppi_seed 100 $WARML $G
date > /data/inspect/round8_done.txt
sleep 60; runpodctl stop pod "$RUNPOD_POD_ID" >> /data/inspect/autostop.log 2>&1
