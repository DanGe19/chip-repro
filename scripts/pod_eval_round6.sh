#!/usr/bin/env bash
# 12/25 第六轮：只收经验库（训练引导头用），走路任务、空房间、warmL、三个种子各 10 局。
# 之后在本地用 scripts/train_guide.py 训引导头（只用成功、不摔、峰速 <= 1.6 m/s 的局），第七轮验证。
# 预计 1.8 h、$1.1。时间预算 2.5 h（T0 判断由启动脚本注入）。全部结束自动关机。
set -u
cd /data/chip-repro && git checkout -- . 2>/dev/null; git pull -q --no-rebase --no-edit; /data/IsaacLab/isaaclab.sh -p scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
COMMON="--test --task Unitree-G1-SceneNavigation-Play-v0 --cfg_train vq_prior_ppo_nav --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless --mppi_steps 400 --mppi_episodes 10 --mppi_record"
WARML="--mppi_mode mppi --mppi_lam 1.0 --mppi_prior_weight 0.01 --mppi_elite 2 --mppi_reach_bonus 2.0 --mppi_iters 2 --mppi_topk 8 --mppi_prior_temp 0.7 --mppi_warm_frac 0.75 --mppi_warm_keep 0.8 --mppi_horizon 40 --mppi_repeat 8"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $COMMON --mppi_tag "_$tag" "$@" > /data/inspect/r6_$tag.log 2>&1; grep -a '汇总' /data/inspect/r6_$tag.log | tail -1; }
run exp_s100   --num_envs 128 --mppi_seed 100 $WARML --mppi_exp
run exp_s200   --num_envs 128 --mppi_seed 200 $WARML --mppi_exp
run exp_s300   --num_envs 128 --mppi_seed 300 $WARML --mppi_exp
date > /data/inspect/round6_done.txt
sleep 60; runpodctl stop pod "$RUNPOD_POD_ID" >> /data/inspect/autostop.log 2>&1
