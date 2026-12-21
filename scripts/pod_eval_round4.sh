#!/usr/bin/env bash
# 12/16 第四轮：token 规划（warmL）+ 禁区。第三轮 warmL+禁区+绕行代价 = 0/10（不进禁区，但贴着禁区边停住；航点 wpG 同设置 6/10）。
#   wL_carrot : 两层结合——上层几何：沿绕禁区最短路径（圆放大 0.2 m 离开罚分带）取前方 1.0 m 作临时目标；下层 warmL 追它。全程零训练、不用 PPO
#   wL_H80    : 视野加长——计划 1.6 s（10 个 token，每个 8 步）+ 原绕行代价：看得到绕路的好处吗
#   wL_margin : 只把绕行路径的圆放大 0.3 m（离开罚分带），其余同第三轮——检验"怕罚分带"这一假设
#   scan      : 技能库扫描（1024 个副本各执行一个 token 1 s）——技能库里有没有蹲姿 token？为 crouch-at-goal 做准备，约 1 分钟
#   wL_gait   : 稳定性——warmL + 限速 1.2 m/s + 角速度惩罚（第二节的步态约束在弱搜索上会停住；热启动后搜索强了，再试一次），空房间
#   push_ppo / push_wL : 抗干扰——从 0.8 s 起每 1.2 s 给骨盆一个 0.8 m/s 的随机方向推力（同一局两种方法受到完全相同的推），比谁摔
# 各 10 局，种子 100，记录状态。结束写 round4_done.txt 并自动关机。
set -u
cd /data/chip-repro && git checkout -- . 2>/dev/null; git pull -q --no-rebase --no-edit; /data/IsaacLab/isaaclab.sh -p scripts/make_plan_nav_release.py --release /data/chip_release
cd /data/chip_release
COMMON="--test --task Unitree-G1-SceneNavigation-Play-v0 --cfg_train vq_prior_ppo_nav --checkpoint checkpoints/navigation.pth env.enable_depthmap=false env.scene.env_spacing=0.0 --headless --mppi_steps 400 --mppi_episodes 10 --mppi_record"
WARML="--mppi_mode mppi --mppi_lam 1.0 --mppi_prior_weight 0.01 --mppi_elite 2 --mppi_reach_bonus 2.0 --mppi_iters 2 --mppi_topk 8 --mppi_prior_temp 0.7 --mppi_warm_frac 0.75 --mppi_warm_keep 0.8 --mppi_horizon 40 --mppi_repeat 8"
run() { tag=$1; shift; echo "== $tag $(date)"; /data/IsaacLab/isaaclab.sh -p scripts/rl_games/plan_nav_mppi.py $COMMON --mppi_tag "_$tag" "$@" > /data/inspect/r4_$tag.log 2>&1; grep -a '汇总' /data/inspect/r4_$tag.log | tail -1; }
run scan      --num_envs 1024 --mppi_seed 100 --mppi_mode scan --mppi_steps 50
run push_ppo  --num_envs 128 --mppi_seed 100 --mppi_mode policy --push_speed 0.8
run wL_carrot --num_envs 128 --mppi_seed 100 $WARML --nogo_mid 0.5 --carrot 1.0 --nogo_geo_margin 0.2
run wL_gait   --num_envs 128 --mppi_seed 100 $WARML --mppi_speed_cap 1.2 --mppi_speed_weight 5 --mppi_angvel 0.5
run push_wL   --num_envs 128 --mppi_seed 100 $WARML --push_speed 0.8
run wL_H80    --num_envs 128 --mppi_seed 100 ${WARML/--mppi_horizon 40/--mppi_horizon 80} --nogo_mid 0.5 --nogo_geodesic
run wL_margin --num_envs 128 --mppi_seed 100 $WARML --nogo_mid 0.5 --nogo_geodesic --nogo_geo_margin 0.3
date > /data/inspect/round4_done.txt
sleep 60; runpodctl stop pod "$RUNPOD_POD_ID" >> /data/inspect/autostop.log 2>&1
