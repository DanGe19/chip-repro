# 作者开源代码 `chip_release` 对接笔记（2026-12-04）

仓库：https://github.com/jiann-li/chip_release （2026-12-02 发布，MIT；checkpoints 另有条款）。
Isaac Sim 5.1 / Isaac Lab 2.3.2 / Python 3.11 / RL-Games 1.6.1，官方用 Docker 跑。

## 放出来了什么
| 内容 | 状态 |
|---|---|
| Stage I 跟踪专家训练（`tracking_multi_mlp`, `_hoi`） | 有 |
| Stage II 蒸馏（`distill_vq` → `distill_vq_prior`） | 有 |
| Stage III PPO 后训练（`vq_prior_ppo_nav`, `vq_prior_ppo_locomanip`） | 有 |
| checkpoints：`navigation.pth`（240 MB）、`locomanipulation.pth` | 有（Git LFS） |
| 训练用的重定向动作数据 | **没有**（TODO 未勾）；文档 `trumans_data_workflow.md` 描述的流程 = TRUMANS + GMR，和我们一样 |
| 场景：3 个示例 + TRUMANS `Scene/*.npy` 体素占据图 | 示例有 |

`navigation.pth` 里**包含**冻结的 `decoder / quantizer / prior`（`freezed_params`），即论文在全部数据上训好的码本 + 解码器 + 上下文先验。
→ 不用自己训 Stage I/II 就能在作者的先验上跑 MPPI。

## 和我们实现的对应关系
| 我们 | 他们 |
|---|---|
| `SkillVQVAE.decode_token(prop, tok)` | `pi_net._dequantize(idx)` → `pi_net.decoder(obs_dict, z)`；解码器 MLP 1024-1024-768-512，输入 `prop`（内部做归一化）+ `z`(64) |
| `ContextPrior(prop_hist, contexts)` | `pi_net.prior(obs_dict)`：4 层 Transformer d=512，token = `prop` + `prop_keyframes`（历史关键帧 [10,20,50,100] 步）+ `target_location` + `local_heightmap` … |
| `guided_logits()` (CFG) | `pi_net.wrapped_prior`（`CFGModelWrapper`，mask_configs × coefs [1, 1, −1]） |
| `token_repeat` | "strided execution"（`decode_only`，见 `docs/stride_features.md`） |
| 码本 1024×64 EMA | `QuantizeEMAReset(1024, 64)`，也支持 ResidualVQ |
| 本体观测 98 维 | `num_prop_state = 3 + 3 + 3·num_joints`（基座线速/角速 + 关节角/速/动作？待核对）×历史帧数 |

## 他们怎么避免抖动（我们 12-04 卡住的点）
- 奖励只有 `action_rate_l2 = -0.1`，**没有**加速度/力矩惩罚（和论文 Table 8 一致）。
- 关键在执行器 `chip/data/assets/unitree_g1.py`：`DelayedPDActuatorCfg`，延迟 0–4 步；
  刚度 = armature·ω²，阻尼 = 2ζ·armature·ω，ω = 2π·10 Hz，ζ = 2.0（过阻尼，来自 BeyondMimic）；
  动作尺度 = 0.25·effort_limit/stiffness（逐关节）。关节本身就是 10 Hz 低通。
- 域随机化：摩擦、默认姿态 ±0.01、增益 ±20%、关节摩擦/armature、每 3–6 s 随机推力。
- 终止：`safe_time_after_reset = 0.5 s` 内不终止；anchor_pos 0.5 m、anchor_ori 0.8 rad、末端 0.5 m。
- `reset_with_default_pose_ratio = 0.1`、`hybrid_start_ratio = 0.2`。

## 在 RunPod 上跑的注意点
- 容器里没有 Docker，也没有 Vulkan：用 `scripts/pod_setup_chip_release.sh` 装进现有 IsaacLab 2.3.0；`--video`（Isaac 相机渲染）跑不了，
  要像以前一样把状态 dump 出来用 MuJoCo 渲染。他们的 `--eval_episodes N` 给 CSV/JSON 指标，可用。
- 2.3.0 vs 2.3.2 可能有 API 小差异，第一次 import/运行时修。

## 计划
1. Pod：安装 + `git lfs pull` → headless 跑 `test_navigation`（`--eval_episodes 20`）拿到成功率基线 → dump 状态渲染一段视频。
2. 从 `navigation.pth` 取 `pi_net`（prior/quantizer/decoder），把 `chip/planner/isaac_world.py` 改成驱动他们的 `Unitree-G1-SceneNavigation-Play-v0`
   （快照/恢复逻辑不变；观测由他们的 env 产出，代价用同一 goal）。MPPI 核心 `mppi.py` 不改。
3. 同一先验、同一场景、同一目标下比较：论文 PPO 高层策略 vs 我们的 MPPI（成功率、到达时间、无需训练）。这是 RSS 摘要的主实验。
4. 我们的 1625 条清洗片段转成他们的 motion JSON（`docs/motion_data_format.md`），补上他们没放的训练数据；需要时用他们的执行器配置重训专家。
