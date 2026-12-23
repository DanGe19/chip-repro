"""引导头（guide head）：贴在冻结的 CHIP 上下文先验上的一层"便签"。

先验 p(token | 本体感受历史) 不知道目标在哪。引导头输入本体感受 + 目标（机体坐标系）, 输出对 K 个 token 的
logit 修正；采样时用 logits_prior + beta * logits_guide。训练数据来自规划器自己的成功局（scripts/train_guide.py）。
很小（几万参数），先验本身不动。
"""
from __future__ import annotations

import torch
import torch.nn as nn


class GuideHead(nn.Module):
    def __init__(self, prop_dim: int, tgt_dim: int, num_tokens: int = 1024, hidden: int = 256,
                 prop_mean=None, prop_std=None, tgt_mean=None, tgt_std=None):
        super().__init__()
        self.prop_dim, self.tgt_dim, self.num_tokens = prop_dim, tgt_dim, num_tokens
        self.register_buffer("prop_mean", torch.zeros(prop_dim) if prop_mean is None else torch.as_tensor(prop_mean).float())
        self.register_buffer("prop_std", torch.ones(prop_dim) if prop_std is None else torch.as_tensor(prop_std).float())
        self.register_buffer("tgt_mean", torch.zeros(tgt_dim) if tgt_mean is None else torch.as_tensor(tgt_mean).float())
        self.register_buffer("tgt_std", torch.ones(tgt_dim) if tgt_std is None else torch.as_tensor(tgt_std).float())
        self.net = nn.Sequential(nn.Linear(prop_dim + tgt_dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, num_tokens))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)   # 初始为 0：不改变先验

    def forward(self, prop: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        x = torch.cat([(prop - self.prop_mean) / (self.prop_std + 1e-6), (tgt - self.tgt_mean) / (self.tgt_std + 1e-6)], -1)
        return self.net(x)

    @staticmethod
    def from_obs(obs: dict):
        """从他们的 obs dict 取 (prop, target_location)，都展平成 (S, d)。"""
        prop = obs["prop"]; tgt = obs["target_location"]
        return prop.reshape(prop.shape[0], -1).float(), tgt.reshape(tgt.shape[0], -1).float()

    def save(self, path: str):
        torch.save({"state_dict": self.state_dict(), "prop_dim": self.prop_dim, "tgt_dim": self.tgt_dim,
                    "num_tokens": self.num_tokens, "hidden": self.net[0].out_features}, path)

    @staticmethod
    def load(path: str, device="cpu") -> "GuideHead":
        ck = torch.load(path, map_location=device, weights_only=False)
        m = GuideHead(ck["prop_dim"], ck["tgt_dim"], ck["num_tokens"], ck["hidden"])
        m.load_state_dict(ck["state_dict"]); return m.to(device).eval()


def guided_logits(prior_logits_fn, head: GuideHead, beta: float):
    """把先验 logits 回调包一层：logits_prior + beta * head(obs)。"""
    @torch.no_grad()
    def fn(obs: dict) -> torch.Tensor:
        lg = prior_logits_fn(obs)
        prop, tgt = GuideHead.from_obs(obs)
        return lg + beta * head(prop.to(lg.device), tgt.to(lg.device))
    return fn
