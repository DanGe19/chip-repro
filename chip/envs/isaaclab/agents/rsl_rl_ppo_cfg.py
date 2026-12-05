"""Stage I 的 PPO 超参（论文表 5：AdamW 1e-3 adaptive，γ 0.99，λ 0.95，clip 0.2，entropy 0.005，
horizon 24，5 epochs，minibatch 24576 ≈ 4096 envs × 24 steps / 4）。网络 [512,256,128] ELU。"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class G1ImitationPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 3000
    save_interval = 100
    experiment_name = "chip_stage1_g1"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.5,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class G1ImitationTrumansPPORunnerCfg(G1ImitationPPORunnerCfg):
    """全量 TRUMANS 专家：单独的实验名，训得更久。"""
    experiment_name = "chip_stage1_trumans"
    max_iterations = 6000
    save_interval = 200


@configclass
class G1ImitationTrumansSmoothPPORunnerCfg(G1ImitationTrumansPPORunnerCfg):
    """平滑版专家：从 chip_stage1_trumans 的检查点续训（train_stage1.py --init_from），1500 轮够收敛。"""
    experiment_name = "chip_stage1_trumans_smooth"
    max_iterations = 1500
    save_interval = 250

    # 微调：学习率降到 3e-4，减小新奖励尺度下 critic 失准对策略的破坏（configclass 字段要整个重声明）
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class G1ImitationTrumansSmoothScratchPPORunnerCfg(G1ImitationTrumansPPORunnerCfg):
    """从头训的平滑专家：原学习率 1e-3，2000 轮。"""
    experiment_name = "chip_stage1_trumans_smooth_scratch"
    max_iterations = 2000
    save_interval = 250
