"""MPPI / CEM 在离散 token 空间上的实现。

思路（信息论 MPPI 的离散版）：
- 先验 p(token | 本体历史) 是提议分布：采出来的每个 token 解码后都是"像人、能站稳"的动作。
- S 个并行副本从同一状态出发，每步按 q_t ∝ p_prior^(1) · q_t^{prev} 的混合分布采 token，解码 → 动作 → 世界前进一步，累计代价。
- 走完 H 步后 w_s = softmax(-J_s / λ)，用加权 token 直方图更新每一步的分布 q_t，重复 iters 轮（CEM 风格的精炼）。
- 执行 q_0 的 argmax（或按 q_0 采样），下一控制周期重来（滚动时域）。

和世界解耦：World 协议只要求
    reset_to_snapshot(S)      -> None               # S 个副本回到当前真实状态
    prop_hist()               -> (S, Hh, P) float   # 各副本最近 Hh 帧本体状态（先验的输入）
    prop()                    -> (S, P) float       # 当前本体状态（VQ 解码器的输入）
    step(actions)             -> (cost (S,), done (S,) bool)
    terminal_cost()           -> (S,)
Prior 协议：logits(prop_hist, contexts) -> (S, K)
Decoder 协议：decode(prop, token) -> (S, A)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

import torch
import torch.nn.functional as F


class World(Protocol):
    def reset_to_snapshot(self, num_copies: int) -> None: ...
    def prop_hist(self) -> torch.Tensor: ...
    def prop(self) -> torch.Tensor: ...
    def step(self, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...
    def terminal_cost(self) -> torch.Tensor: ...


@dataclass
class MPPIConfig:
    horizon: int = 20            # 规划多少个控制步（50 Hz → 0.4 s）
    num_samples: int = 512       # 并行副本数 S
    iters: int = 2               # 精炼轮数（1 = 纯 MPPI 一次加权）
    lam: float = 0.3             # 温度 λ：越小越贪心
    prior_temperature: float = 1.0
    prior_weight: float = 0.05   # 代价里加 prior_weight · (−log p_prior(token))，防止走到先验没见过的 token 上
    mix: float = 0.5             # 第 2 轮起：q_t = (1-mix)·prior + mix·上一轮加权直方图
    token_repeat: int = 1        # 每个 token 连续执行几步（降低规划维度）
    top_k: Optional[int] = None  # 只在先验 top-k 的 token 里采（None = 全部 K）
    done_cost: float = 10.0      # 副本中途 done（摔倒）后每步追加的代价
    normalize_costs: bool = True # 权重用 (J - min) / std(J) 再除以 λ：λ 不再依赖代价的绝对尺度，ESS 更可控
    start_temperature: float = 1.0  # 起步阶段（reset 后前 start_plans 次规划）用的先验温度：>1 让候选更分散，帮助迈出第一步
    start_plans: int = 0
    elite_carry: int = 0         # 把上一次规划最好的 N 条 token 序列（平移一步）原样塞进本轮前 N 个副本：永远不会比上次更差
    policy_samples: int = 0      # 候选里有多少条来自"提议策略"（例如作者的 PPO 高层策略）：第 1 条取 argmax，其余按策略分布采样
    policy_temperature: float = 1.0  # 策略提议的采样温度
    # 热启动均值 + 离散小扰动（借 Whole-Body MPPI "上次的解 + 噪声"的思路）：
    # warm_frac 比例的副本以"当前最优 token 序列"为均值，每个位置以 warm_keep 概率保留原 token，否则从先验重采。
    # 第一个热启动副本原样保留（等价 elite）。0 = 关。
    warm_frac: float = 0.0
    warm_keep: float = 0.8
    seed: Optional[int] = None


@dataclass
class PlanResult:
    token: torch.Tensor                  # (,) 要执行的第一个 token
    q0: torch.Tensor                     # (K,) 第一步的最终分布
    costs: torch.Tensor                  # (S,) 最后一轮各副本总代价
    weights: torch.Tensor                # (S,)
    best_cost: float
    mean_cost: float
    ess: float                           # 有效样本数 1/Σw²
    traj_tokens: torch.Tensor = field(default=None)   # (S, T) 最后一轮采到的 token 序列
    best_src: str = "prior"              # 被执行的最优副本来自哪：prior / elite / policy


class TokenMPPI:
    def __init__(self, cfg: MPPIConfig, prior_logits: Callable[[torch.Tensor], torch.Tensor],
                 decode: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], num_tokens: int, device="cpu",
                 policy_logits: Optional[Callable[[torch.Tensor], torch.Tensor]] = None):
        self.cfg = cfg
        self.prior_logits = prior_logits
        self.policy_logits = policy_logits      # 可选：提议策略 logits(obs) -> (S, K)
        self.decode = decode
        self.K = num_tokens
        self.device = torch.device(device)
        self.gen = torch.Generator(device="cpu")
        if cfg.seed is not None:
            self.gen.manual_seed(cfg.seed)
        self.q: Optional[torch.Tensor] = None     # (T, K) 上一次规划得到的每步分布（滚动时域时可平移复用）
        self.elites: Optional[torch.Tensor] = None  # (N, T) 上一次最好的 N 条 token 序列，已平移一步
        self.mean_tokens: Optional[torch.Tensor] = None  # (T,) 热启动均值：当前最优 token 序列
        self.mean_valid: int = 0                    # mean_tokens 前多少位有效（跨规划平移后最后一位无效）
        self.n_plans = 0

    # ------------------------------------------------------------------ 内部
    def _num_plan_steps(self) -> int:
        return -(-self.cfg.horizon // self.cfg.token_repeat)

    def _proposal(self, logits: torch.Tensor, t: int) -> torch.Tensor:
        """返回采样分布 (S, K)。"""
        temp = self.cfg.start_temperature if self.n_plans < self.cfg.start_plans else self.cfg.prior_temperature
        p = (logits / max(temp, 1e-6)).softmax(-1)
        if self.cfg.top_k is not None and self.cfg.top_k < self.K:
            thr = p.topk(self.cfg.top_k, dim=-1).values[:, -1:]
            p = torch.where(p >= thr, p, torch.zeros_like(p))
            p = p / p.sum(-1, keepdim=True)
        if self.q is not None and t < self.q.shape[0]:
            p = (1.0 - self.cfg.mix) * p + self.cfg.mix * self.q[t][None, :]
        return p

    def _sample(self, p: torch.Tensor) -> torch.Tensor:
        # multinomial 的 generator 必须和张量同设备；为了可复现，在 CPU 上采
        return torch.multinomial(p.cpu(), 1, generator=self.gen).squeeze(-1).to(p.device)

    # ------------------------------------------------------------------ 主循环
    @torch.no_grad()
    def rollout_round(self, world: World) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """一轮：S 个副本从快照出发走完 horizon。返回 (总代价 (S,), token 序列 (S, T), 先验 logp 之和 (S,))。"""
        S, T, R = self.cfg.num_samples, self._num_plan_steps(), self.cfg.token_repeat
        world.reset_to_snapshot(S)
        cost = torch.zeros(S, device=self.device)
        logp_sum = torch.zeros(S, device=self.device)
        alive = torch.ones(S, dtype=torch.bool, device=self.device)
        tokens = torch.zeros(S, T, dtype=torch.long, device=self.device)
        step = 0
        for t in range(T):
            logits = self.prior_logits(world.prop_hist())               # (S, K)
            p = self._proposal(logits, t)
            tok = self._sample(p)
            n_el = 0
            if self.elites is not None and t < self.elites.shape[1] - 1:
                n_el = min(self.elites.shape[0], S)
                tok[:n_el] = self.elites[:n_el, t]    # 精英副本：重放上次方案的后续（最后一步仍按先验采）
            n_po = min(self.cfg.policy_samples, S - n_el) if self.policy_logits is not None else 0
            if n_po > 0:
                # 策略提议副本：紧跟在精英之后。第 1 条执行策略的 argmax（= 确定性 PPO），其余按策略分布加温度采样
                pl = self.policy_logits(world.prop_hist())[n_el:n_el + n_po]
                ptok = self._sample((pl / max(self.cfg.policy_temperature, 1e-6)).softmax(-1))
                ptok[0] = pl[0].argmax()
                tok[n_el:n_el + n_po] = ptok
            n_w = int(round(self.cfg.warm_frac * S)) if (self.mean_tokens is not None and t < self.mean_valid) else 0
            n_w = min(n_w, S - n_el - n_po)
            if n_w > 0:
                a, b = n_el + n_po, n_el + n_po + n_w
                keep = torch.rand(n_w, generator=self.gen).to(tok.device) < self.cfg.warm_keep
                keep[0] = True                                   # 第一个热启动副本 = 均值本身
                tok[a:b] = torch.where(keep, self.mean_tokens[t].expand(n_w), tok[a:b])
            tokens[:, t] = tok
            logp_sum += F.log_softmax(logits, -1).gather(1, tok[:, None]).squeeze(1) * alive
            for _ in range(R):
                if step >= self.cfg.horizon:
                    break
                action = self.decode(world.prop(), tok)
                c, done = world.step(action)
                cost += torch.where(alive, c, torch.full_like(c, self.cfg.done_cost))
                alive &= ~done
                step += 1
        cost += world.terminal_cost() * alive + (~alive).float() * self.cfg.done_cost
        cost += -self.cfg.prior_weight * logp_sum
        return cost, tokens, logp_sum

    @torch.no_grad()
    def plan(self, world: World) -> PlanResult:
        T = self._num_plan_steps()
        last = None
        for _ in range(self.cfg.iters):
            cost, tokens, _ = self.rollout_round(world)
            if self.cfg.warm_frac > 0:
                # 同一次规划的下一轮：均值换成这一轮的最优（全部 T 位有效）
                self.mean_tokens = tokens[int(cost.argmin())].clone(); self.mean_valid = T
            c = cost - cost.min()
            if self.cfg.normalize_costs:
                c = c / cost.std().clamp(min=1e-6)
            w = torch.softmax(-c / self.cfg.lam, dim=0)                          # (S,)
            # 加权 token 直方图 → 每步分布
            onehot = F.one_hot(tokens, self.K).float()                          # (S, T, K)
            q = (w[:, None, None] * onehot).sum(0)                              # (T, K)
            q = q + 1e-6
            self.q = q / q.sum(-1, keepdim=True)
            last = (cost, tokens, w)
        cost, tokens, w = last
        q0 = self.q[0]
        best = int(cost.argmin())
        n_el = self.elites.shape[0] if self.elites is not None else 0
        n_po = self.cfg.policy_samples if self.policy_logits is not None else 0
        n_w = int(round(self.cfg.warm_frac * self.cfg.num_samples)) if self.cfg.warm_frac > 0 else 0
        src = "elite" if best < n_el else ("policy" if best < n_el + n_po else ("warm" if best < n_el + n_po + n_w else "prior"))
        res = PlanResult(token=tokens[best, 0], q0=q0, costs=cost, weights=w,
                         best_cost=float(cost.min()), mean_cost=float(cost.mean()),
                         ess=float(1.0 / (w * w).sum()), traj_tokens=tokens, best_src=src)
        # 滚动时域：把分布向前平移一步，最后一步回到先验（None → 由 _proposal 处理）
        self.q = torch.cat([self.q[1:], torch.full((1, self.K), 1.0 / self.K, device=self.q.device)], 0) if T > 1 else None
        self.n_plans += 1
        if self.cfg.warm_frac > 0 and T > 1:
            # 跨规划：均值平移一步（已执行第一个 token），最后一位无效
            self.mean_tokens = torch.roll(tokens[best], -1, 0); self.mean_valid = T - 1
        if self.cfg.elite_carry > 0 and T > 1:
            idx = cost.topk(min(self.cfg.elite_carry, cost.numel()), largest=False).indices
            self.elites = torch.roll(tokens[idx], -1, dims=1)   # 平移一步；最后一列会被先验采样覆盖
        return res

    def reset(self):
        self.q = None
        self.elites = None
        self.mean_tokens = None; self.mean_valid = 0
        self.n_plans = 0
