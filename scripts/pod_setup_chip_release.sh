#!/usr/bin/env bash
# 在 Pod 上把作者的开源代码 chip_release 装进现有的 IsaacLab 环境（不用 Docker）。
#   bash scripts/pod_setup_chip_release.sh            # 安装 + 冒烟导入
#   bash scripts/pod_setup_chip_release.sh --lfs      # 另外拉 240 MB 的 checkpoints（需要 git-lfs）
# 之后：
#   cd /data/chip_release && /workspace/isaaclab/isaaclab.sh -p scripts/rl_games/run.py --test \
#     --task Unitree-G1-SceneNavigation-Play-v0 --num_envs 1 --cfg_train vq_prior_ppo_nav \
#     --checkpoint checkpoints/navigation.pth agent.params.network.temperature=0.05 env.enable_depthmap=false --headless
set -euo pipefail
P=/workspace/isaaclab/isaaclab.sh
DST=/data/chip_release

if [ ! -d "$DST/.git" ]; then
  echo "== 克隆 chip_release 到 $DST（跳过 LFS 大文件）"
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/jiann-li/chip_release "$DST"
else
  echo "== $DST 已存在，git pull"
  (cd "$DST" && GIT_LFS_SKIP_SMUDGE=1 git pull -q || true)
fi

if [ "${1:-}" = "--lfs" ]; then
  if ! command -v git-lfs >/dev/null 2>&1; then
    echo "== 安装 git-lfs"; apt-get update -qq && apt-get install -y -qq git-lfs >/dev/null
  fi
  (cd "$DST" && git lfs install --local && git lfs pull)
  ls -la "$DST/checkpoints"
fi

echo "== pip 依赖（和他们 Dockerfile 一致：vector-quantize-pytorch / scikit-image / open-clip-torch；rl-games 1.6.1 IsaacLab 自带）"
$P -p -m pip install --no-cache-dir -q "vector-quantize-pytorch" "scikit-image>=0.25.2" "open-clip-torch>=3.3.0" termcolor pandas gym tqdm
$P -p -m pip install --no-cache-dir -q -e "$DST" --no-deps

echo "== 冒烟导入"
$P -p -c "
import rl_games, hydra, vector_quantize_pytorch, open_clip, skimage
import isaaclab; print('isaaclab', isaaclab.__version__ if hasattr(isaaclab,'__version__') else '?')
import chip.learning.nn.vae as v; print('chip_release import ok:', v.HierarchicalNet.__name__)
"
echo "== 完成。注意：他们要求 Isaac Lab 2.3.2，我们镜像是 2.3.0；跑不起来时先看 import 报错的 API 差异。"
