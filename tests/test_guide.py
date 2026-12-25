import os, subprocess, sys, tempfile
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chip.planner.guide import GuideHead, guided_logits


def test_head_zero_init_keeps_prior():
    head = GuideHead(prop_dim=6, tgt_dim=3, num_tokens=16)
    prior = lambda obs: torch.randn(4, 16)
    obs = {"prop": torch.randn(4, 2, 3), "target_location": torch.randn(4, 3)}
    torch.manual_seed(0); a = prior(obs)
    torch.manual_seed(0); b = guided_logits(prior, head, 1.0)(obs)
    assert torch.allclose(a, b)                       # 零初始化：不改变先验


def test_train_guide_learns_synthetic():
    K, Dp, Dt = 16, 6, 3
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.RandomState(0)
        for ep in range(30):
            T = 20
            tgt = rng.randn(T, Dt).astype(np.float32)
            prop = rng.randn(T, Dp).astype(np.float32)
            tok = (tgt[:, 0] > 0).astype(np.int64) * 5 + 3          # 规则：目标在前 → token 8，否则 3
            lg = np.zeros((T, K), np.float16)                        # 平坦先验
            np.savez_compressed(os.path.join(d, f"exp_mppi_s1_ep{ep}.npz"), prop=prop, tgt=tgt, token=tok, prior_logits=lg,
                                outcome="success" if ep % 5 else "fell", peak_speed=1.0)
        out = os.path.join(d, "g.pt")
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "..", "scripts", "train_guide.py"),
                            "--records", d, "--out", out, "--epochs", "30"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert "guided@1" in r.stdout and os.path.exists(out)
        head = GuideHead.load(out)
        tgt = torch.tensor([[1.0, 0, 0], [-1.0, 0, 0]]); prop = torch.zeros(2, Dp)
        pred = head(prop, tgt).argmax(-1).tolist()
        assert pred == [8, 3]


def test_train_guide_soft_target():
    """软标签：q0 对两个 token 各一半权重；学到的头应把这两个都抬高（top-2 命中）。"""
    K, Dp, Dt = 16, 6, 3
    with tempfile.TemporaryDirectory() as d:
        rng = np.random.RandomState(0)
        for ep in range(30):
            T = 20
            tgt = rng.randn(T, Dt).astype(np.float32); prop = rng.randn(T, Dp).astype(np.float32)
            front = tgt[:, 0] > 0
            q0 = np.full((T, K), 1e-3, np.float32)
            q0[front, 8] = 0.5; q0[front, 9] = 0.5; q0[~front, 3] = 0.5; q0[~front, 2] = 0.5
            q0 /= q0.sum(-1, keepdims=True)
            tok = np.where(front, 8, 3).astype(np.int64)
            np.savez_compressed(os.path.join(d, f"exp_mppi_s1_ep{ep}.npz"), prop=prop, tgt=tgt, token=tok,
                                prior_logits=np.zeros((T, K), np.float16), q0=q0.astype(np.float16),
                                samp_tok=np.zeros((T, 4), np.int16), samp_cost=np.zeros((T, 4), np.float32),
                                outcome="success", peak_speed=1.0)
        out = os.path.join(d, "g.pt")
        r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "..", "scripts", "train_guide.py"),
                            "--records", d, "--out", out, "--epochs", "30", "--target", "soft"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert "kl_guided" in r.stdout and "早停" in r.stdout
        head = GuideHead.load(out)
        tgt = torch.tensor([[1.0, 0, 0], [-1.0, 0, 0]]); prop = torch.zeros(2, Dp)
        top2 = head(prop, tgt).topk(2, -1).indices.tolist()
        assert sorted(top2[0]) == [8, 9] and sorted(top2[1]) == [2, 3]


def test_navcost_crouch_fields():
    import importlib.util
    spec = importlib.util.spec_from_file_location("rw", os.path.join(os.path.dirname(__file__), "..", "chip", "planner", "release_world.py"))
    src = open(spec.origin).read()
    assert "crouch_target_h" in src and "crouch_target_w" in src
