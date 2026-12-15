#!/usr/bin/env bash
# 12/15 第三轮：验证 warmL（零训练 token 规划 + 热启动 + 长 token；种子 100 上 10/10、零摔倒）。各 10 局，记录状态。按重要性排序。
#   wL_s200 / wL_s300 : 换种子（新的起点/目标）——之前 combo 种子 100 是 8/10、种子 200 只有 5/10，这次要排除运气
#   wL_nogo           : warmL + 同样的禁区 + 绕行代价——和航点规划 wpG（6/10、0 闯）正面比："在哪一层搜索更好"
#   wL_S64 / wL_S32   : 只用 64 / 32 个副本——热启动能否少样本也找到好方案（规划快 2–4 倍）；和 S=128 连成一条曲线
# 每局墙钟约 2–8 分钟（warmL 比旧设置快）。新容器先跑 bootstrap/chip_release/isaaclab --install none（AGENTS.md §5.6）。
# 结束写 round3_done.txt 并自动关机。
set -u
cd /data/chip-repro && git checkout -- . 2>/dev/null; git pull -q --no-rebase --no-edit; /data/IsaacLab/isaaclab.sh -p scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
COMMON="--test --task Unitree-G1-SceneNavigation-Play-v0 --cfg_train vq_prior_ppo_nav --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless --mppi_steps 400 --mppi_episodes 10 --mppi_record"
WARML="--mppi_mode mppi --mppi_lam 1.0 --mppi_prior_weight 0.01 --mppi_elite 2 --mppi_reach_bonus 2.0 --mppi_iters 2 --mppi_topk 8 --mppi_prior_temp 0.7 --mppi_warm_frac 0.75 --mppi_warm_keep 0.8 --mppi_horizon 40 --mppi_repeat 8"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $COMMON --mppi_tag "_$tag" "$@" > /data/inspect/r3_$tag.log 2>&1; grep -a '汇总' /data/inspect/r3_$tag.log | tail -1; }
run wL_s200  --num_envs 128 --mppi_seed 200 $WARML
run wL_s300  --num_envs 128 --mppi_seed 300 $WARML
run wL_nogo  --num_envs 128 --mppi_seed 100 $WARML --nogo_mid 0.5 --nogo_geodesic
run wL_S64   --num_envs 64  --mppi_seed 100 $WARML
run wL_S32   --num_envs 32  --mppi_seed 100 $WARML
date > /data/inspect/round3_done.txt
sleep 60; runpodctl stop pod "$RUNPOD_POD_ID" >> /data/inspect/autostop.log 2>&1
