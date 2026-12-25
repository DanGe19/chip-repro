"""用规划器自己的经验库训练引导头。

经验库：make_plan_nav_release.py 加 --mppi_exp 后，每局写 records/exp_*.npz，字段：
  prop (T, Dp)  规划时刻的本体感受（副本 0）    tgt (T, Dt)  目标在机体系的特征（他们的 target_location）
  token (T,)    规划器最终执行的 token            prior_logits (T, K) float16  当时先验的 logits
  q0 (T, K)     MPPI 对第一步 token 的加权分布（软标签；第 7 轮之后才有）
  samp_tok (T, S) / samp_cost (T, S)  各候选的首 token 与代价（可按别的温度重算软标签）
  outcome       'success' / 'timeout' / 'fell'   peak_speed   该局峰值速度 (m/s)

训练目标（--target）：
  soft  KL(q0 || softmax(prior + beta*head))：学"规划器评估了 S 条候选后认为哪些 token 好"的整个分布（默认，有 q0 时）
  hard  对执行 token 的交叉熵：只学那 1 个被执行的 token（第 6 轮的旧格式只能用这个；样本太少会过拟合）
筛选：--outcomes 指定哪些结局的局可用（默认 success），--max_speed 排除猛冲的局。
评估：按局划分 10% 留出；报告先验 vs 先验+头 对执行 token 的 top-1/top-5，以及软标签 KL。
早停：保留验证集最好的一轮。

用法: python scripts/train_guide.py --records DIR --out guide.pt [--target soft] [--max_speed 1.6] [--epochs 40]
"""
from __future__ import annotations

import argparse, copy, glob, os, sys
import numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chip.planner.guide import GuideHead


def load(records: str, max_speed: float, allow_outcomes=("success",), pattern="exp_*.npz"):
    eps = []
    for f in sorted(glob.glob(os.path.join(records, pattern))):
        d = np.load(f, allow_pickle=True)
        if str(d["outcome"]) not in allow_outcomes or float(d["peak_speed"]) > max_speed or len(d["token"]) == 0:
            continue
        e = {k: d[k] for k in ("prop", "tgt", "token", "prior_logits")} | {"file": f}
        if "q0" in d.files:
            e["q0"] = d["q0"]
        eps.append(e)
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True); ap.add_argument("--out", default="guide.pt")
    ap.add_argument("--max_speed", type=float, default=1.6); ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beta", type=float, default=1.0, help="训练时 logits = prior + beta * head；部署时用同样的 beta")
    ap.add_argument("--pattern", type=str, default="exp_*.npz", help="经验库文件匹配模式（默认全部；用 'exp_mppi_exp_*.npz' 只取走路局）")
    ap.add_argument("--target", choices=["soft", "hard"], default="soft")
    ap.add_argument("--outcomes", type=str, default="success", help="逗号分隔，如 success,timeout")
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed)
    eps = load(a.records, a.max_speed, tuple(a.outcomes.split(",")), a.pattern)
    if len(eps) < 3:
        print(f"经验库太小：{len(eps)} 局可用"); return
    if a.target == "soft" and not all("q0" in e for e in eps):
        print("有的局没有 q0（旧格式），改用 --target hard"); a.target = "hard"
    rng.shuffle(eps); n_val = max(1, len(eps) // 10)
    val, tr = eps[:n_val], eps[n_val:]
    cat = lambda es, k: torch.as_tensor(np.concatenate([e[k] for e in es]).astype(np.float32 if k != "token" else np.int64))
    Xp, Xt, Y, L = cat(tr, "prop"), cat(tr, "tgt"), cat(tr, "token"), cat(tr, "prior_logits")
    Vp, Vt, VY, VL = cat(val, "prop"), cat(val, "tgt"), cat(val, "token"), cat(val, "prior_logits")
    Q = cat(tr, "q0") if a.target == "soft" else None
    VQ = cat(val, "q0") if a.target == "soft" else None
    if Q is not None:
        Q = Q / Q.sum(-1, keepdim=True); VQ = VQ / VQ.sum(-1, keepdim=True)
        ess = (1.0 / (Q * Q).sum(-1)).mean().item()
        print(f"软标签：每步 q0 的平均有效 token 数 {ess:.1f}")
    print(f"目标 {a.target}；局数 train {len(tr)} / val {len(val)}；样本 train {len(Y)} / val {len(VY)}；prop {Xp.shape[1]} tgt {Xt.shape[1]} K {L.shape[1]}")
    head = GuideHead(Xp.shape[1], Xt.shape[1], L.shape[1], a.hidden, Xp.mean(0), Xp.std(0), Xt.mean(0), Xt.std(0))
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)

    def soft_ce(lg, q):   # 交叉熵 H(q, p)；减去 H(q) 就是 KL
        return -(q * F.log_softmax(lg, -1)).sum(-1).mean()

    def evaluate(P, T_, Y_, L_, Q_):
        head.eval()
        with torch.no_grad():
            g = L_ + a.beta * head(P, T_)
            def acc(lg, k): return (lg.topk(k, -1).indices == Y_[:, None]).any(-1).float().mean().item()
            m = {"prior@1": acc(L_, 1), "prior@5": acc(L_, 5), "guided@1": acc(g, 1), "guided@5": acc(g, 5),
                 "nll_prior": F.cross_entropy(L_, Y_).item(), "nll_guided": F.cross_entropy(g, Y_).item()}
            if Q_ is not None:
                hq = -(Q_ * (Q_ + 1e-12).log()).sum(-1).mean()
                m["kl_prior"] = (soft_ce(L_, Q_) - hq).item(); m["kl_guided"] = (soft_ce(g, Q_) - hq).item()
            return m
    key = "kl_guided" if a.target == "soft" else "nll_guided"
    m0 = evaluate(Vp, Vt, VY, VL, VQ); print("before:", {k: round(v, 3) for k, v in m0.items()})
    best, best_state, best_ep = m0[key], copy.deepcopy(head.state_dict()), 0
    bs = 256
    for ep in range(a.epochs):
        head.train(); perm = torch.randperm(len(Y)); tot = 0.0
        for i in range(0, len(Y), bs):
            idx = perm[i:i + bs]
            lg = L[idx] + a.beta * head(Xp[idx], Xt[idx])
            loss = soft_ce(lg, Q[idx]) if Q is not None else F.cross_entropy(lg, Y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        m = evaluate(Vp, Vt, VY, VL, VQ)
        if m[key] < best:
            best, best_state, best_ep = m[key], copy.deepcopy(head.state_dict()), ep + 1
        if ep % 5 == 4 or ep == a.epochs - 1:
            print(f"epoch {ep + 1}: train {tot / len(Y):.3f}  val", {k: round(v, 3) for k, v in m.items()})
    head.load_state_dict(best_state)
    print(f"早停：取第 {best_ep} 轮（val {key} {best:.3f}；第 0 轮 = 纯先验 {m0[key]:.3f}）")
    if best_ep == 0:
        print("警告：没有任何一轮比纯先验好，保存的头等价于零（部署后与 warmL 相同）")
    head.save(a.out); print("saved", a.out)


if __name__ == "__main__":
    main()
