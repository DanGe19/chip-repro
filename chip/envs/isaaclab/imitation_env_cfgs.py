"""环境配置的几个变体。"""

from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from chip.envs.isaaclab import WALK_CLIP
from chip.envs.isaaclab.imitation_env import G1ImitationEnvCfg


@configclass
class G1ImitationWalkEnvCfg(G1ImitationEnvCfg):
    """调试/冒烟：只用一条走路片段，1024 个环境。"""
    motion_clip_ids = (WALK_CLIP,)
    # configclass 的字段要整个重新声明，不能 .replace() 父类的
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=3.0, replicate_physics=True)
    # 第 2 轮（2026-11-24）：第 1 轮 500 iter×1024 env 局长只到 2.4 s、从头回放 1 s 内扑倒。
    # 抖动惩罚占了总分的 ~15%，先降到 1/10；终止阈值放宽到 1 m，给前期更多试错空间。
    action_rate_scale = 0.1
    termination_pos_thr = 1.0


@configclass
class G1ImitationOmomoEnvCfg(G1ImitationEnvCfg):
    motion_sources = ("omomo",)


@configclass
class G1ImitationTrumansEnvCfg(G1ImitationEnvCfg):
    """论文附录 A.2 的 "TRUMANS (idle)" 专家：整个 TRUMANS 子集（我们 1856 条 / 8.71 h）一个策略。
    沿用 Walk 任务在第 3 轮验证过的设置。"""
    motion_sources = ("trumans",)
    action_rate_scale = 0.1
    termination_pos_thr = 1.0


@configclass
class G1ImitationTrumansSmoothEnvCfg(G1ImitationTrumansEnvCfg):
    """平滑版（2026-12-04）：11/29 的专家手臂/腰加速度是参考的 30 倍、速度谱 94% 在 4 Hz 以上。
    动作变化率惩罚恢复到 1×，加关节加速度 + 力矩惩罚和观测噪声；从 chip_stage1_trumans 的 model_5999 续训。"""
    # 12-04 第 1 次尝试 (2.5e-7 / 1e-5 / 噪声 1.0)：27 轮内惩罚每步 -5、跟踪奖励 0.46→0.16、回合长度减半，策略弃疗。
    # 缩小 10 倍：起步时惩罚合计约 -0.5/步，占总奖励 1/4 以内。
    # 第 2 次 (2.5e-8 / 1e-6 / 噪声 0.5 / action_rate 1.0)：action_rate 单项 -1.36/步，旧策略对噪声过敏→更抖→更罚，41 轮回合长度 58。
    # 第 3 次：先不加噪声，action_rate 0.3，PPO 学习率降到 3e-4（见 PPORunnerCfg）。
    # 第 3 次 (0.3 / 2.5e-8 / 1e-6) 1500 轮：跟踪 0.46 没掉，但抖动只降 15%（手臂加速度 31×→26×），剂量不够。
    # 第 4 次：×5，并开 300 轮课程式爬升防弃疗；从第 3 次的 model_1499 继续。
    action_rate_scale = 1.0
    joint_acc_penalty = 1.25e-7
    torque_penalty = 5.0e-6
    obs_noise_scale = 0.0
    penalty_warmup_steps = 24 * 300


@configclass
class G1ImitationTrumansSmoothScratchEnvCfg(G1ImitationTrumansSmoothEnvCfg):
    """从头训的平滑专家（备选）：全量专家 500 轮就不摔，所以 2000 轮够。
    惩罚前 500 轮为 0（先学会走），500→1000 轮线性升到目标值。"""
    penalty_warmup_steps = 24 * 1000
    penalty_warmup_delay_steps = 24 * 500
