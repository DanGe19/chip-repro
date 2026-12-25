"""用规划器自己的经验库训练引导头。

经验库：make_plan_nav_release.py 加 --mppi_exp 后，每局写 records/exp_*.npz，字段：
  prop (T, Dp)  规划时刻的本体感受（副本 0）    tgt (T, Dt)  目标在机体系的特征（他们的 target_location）
  token (T,)    规划器最终执行的 token            prior_logits (T, K) float16  当时先验的 logits
  outcome       'success' / 'timeout' / 'fell'   peak_speed   该局峰值速度 (m/s)

筛选：只用成功、没摔、峰值速度 <= --max_speed 的局（避免把"猛冲"学进去）。
训练目标：softmax(prior + head) 对执行 token 的交叉熵，即学"先验之上还差什么"。
评估：按局划分 10% 留出，报告先验单独 vs 先验+头 的 top-1/top-5。

用法: python scripts/train_guide.py --records DIR --out guide.pt [--max_speed 1.6] [--epochs 30]
"""
from __future__ import annotations

import argparse, glob, os, sys
import numpy as np, torch, torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chip.planner.guide import GuideHead


def load(records: str, max_speed: float, allow_outcomes=("success",), pattern="exp_*.npz"):
    eps = []
    for f in sorted(glob.glob(os.path.join(records, pattern))):
        d = np.load(f, allow_pickle=True)
        if str(d["outcome"]) not in allow_outcomes or float(d["peak_speed"]) > max_speed or len(d["token"]) == 0:
            continue
        eps.append({k: d[k] for k in ("prop", "tgt", "token", "prior_logits")} | {"file": f})
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True); ap.add_argument("--out", default="guide.pt")
    ap.add_argument("--max_speed", type=float, default=1.6); ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--hidden", type=int, default=256); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beta", type=float, default=1.0, help="训练时 logits = prior + beta * head；部署时用同样的 beta")
    ap.add_argument("--pattern", type=str, default="exp_*.npz", help="经验库文件匹配模式（默认全部；用 'exp_mppi_exp_*.npz' 只取走路局）")
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.RandomState(a.seed)
    eps = load(a.records, a.max_speed, pattern=a.pattern)
    if len(eps) < 3:
        print(f"经验库太小：{len(eps)} 局可用"); return
    rng.shuffle(eps); n_val = max(1, len(eps) // 10)
    val, tr = eps[:n_val], eps[n_val:]
    cat = lambda es, k: torch.as_tensor(np.concatenate([e[k] for e in es]).astype(np.float32 if k != "token" else np.int64))
    Xp, Xt, Y, L = cat(tr, "prop"), cat(tr, "tgt"), cat(tr, "token"), cat(tr, "prior_logits")
    Vp, Vt, VY, VL = cat(val, "prop"), cat(val, "tgt"), cat(val, "token"), cat(val, "prior_logits")
    print(f"局数 train {len(tr)} / val {len(val)}；样本 train {len(Y)} / val {len(VY)}；prop {Xp.shape[1]} tgt {Xt.shape[1]} K {L.shape[1]}")
    head = GuideHead(Xp.shape[1], Xt.shape[1], L.shape[1], a.hidden, Xp.mean(0), Xp.std(0), Xt.mean(0), Xt.std(0))
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)

    def evaluate(P, T_, Y_, L_):
        head.eval()
        with torch.no_grad():
            g = L_ + a.beta * head(P, T_)
            def acc(lg, k): return (lg.topk(k, -1).indices == Y_[:, None]).any(-1).float().mean().item()
            return {"prior@1": acc(L_, 1), "prior@5": acc(L_, 5), "guided@1": acc(g, 1), "guided@5": acc(g, 5),
                    "nll_prior": F.cross_entropy(L_, Y_).item(), "nll_guided": F.cross_entropy(g, Y_).item()}
    print("before:", {k: round(v, 3) for k, v in evaluate(Vp, Vt, VY, VL).items()})
    bs = 256
    for ep in range(a.epochs):
        head.train(); perm = torch.randperm(len(Y)); tot = 0.0
        for i in range(0, len(Y), bs):
            idx = perm[i:i + bs]
            lg = L[idx] + a.beta * head(Xp[idx], Xt[idx])
            loss = F.cross_entropy(lg, Y[idx])
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(idx)
        if ep % 5 == 4 or ep == a.epochs - 1:
            print(f"epoch {ep + 1}: train nll {tot / len(Y):.3f}  val", {k: round(v, 3) for k, v in evaluate(Vp, Vt, VY, VL).items()})
    head.save(a.out); print("saved", a.out)


if __name__ == "__main__":
    main()
