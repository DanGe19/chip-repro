"""导出训练曲线图（给网站用）。

    isaaclab.sh -p scripts/export_curves.py --stage1 logs/rsl_rl/chip_stage1_trumans/<ts> \
        --stage2-log /data/inspect/stage2_walk_v1.log --out /data/inspect/curves

输出 ``stage1_trumans_curves.png``（回合长度 + 锚点位置/速度奖励 vs 迭代）和
``stage2_walk_curves.png``（VQ 重建 mse、码本困惑度；先验 acc/top5 vs 步数）。
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, MUTED, GRID = "#1f2328", "#59636e", "#e6e8eb"
C1, C2, C3 = "#2f6fdd", "#d9480f", "#2b8a3e"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=8)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)


def smooth(y, k=25):
    import numpy as np
    y = np.asarray(y, dtype=float)
    if len(y) < k:
        return y
    c = np.cumsum(np.insert(y, 0, 0.0))
    out = (c[k:] - c[:-k]) / k
    return np.concatenate([y[: k - 1], out])


def stage1(run_dir: Path, out: Path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()
    tags = ea.Tags()["scalars"]
    print("[stage1] 标签:", *tags, sep="\n  ")

    def pick(*cands):
        for c in cands:
            for t in tags:
                if t.endswith(c):
                    return t
        return None

    series = {
        "episode length": pick("Train/mean_episode_length"),
        "anchor_pos": pick("rew/anchor_pos"),
        "anchor_lin_vel": pick("rew/anchor_lin_vel"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=150)
    t = series["episode length"]
    if t:
        ev = ea.Scalars(t)
        x, y = [e.step for e in ev], [e.value for e in ev]
        axes[0].plot(x, y, color=C1, linewidth=0.6, alpha=0.3)
        axes[0].plot(x, smooth(y), color=C1, linewidth=2, label="mean episode length")
        axes[0].text(x[-1], smooth(y)[-1], f" {smooth(y)[-1]:.0f} steps ≈ {smooth(y)[-1]/50:.1f} s", color=C1, fontsize=8, va="center")
        axes[0].set_xlim(0, x[-1] * 1.18)
    style(axes[0], "Mean episode length (before drift termination or clip end)", "PPO iteration", "env steps @ 50 Hz")
    for name, col in (("anchor_pos", C2), ("anchor_lin_vel", C3)):
        t = series[name]
        if not t:
            continue
        ev = ea.Scalars(t)
        x, y = [e.step for e in ev], [e.value for e in ev]
        axes[1].plot(x, y, color=col, linewidth=0.6, alpha=0.3)
        axes[1].plot(x, smooth(y), color=col, linewidth=2, label=name)
    axes[1].set_ylim(0, 1)
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    style(axes[1], "Pelvis tracking reward terms (per-step mean, max 1)", "PPO iteration", "reward")
    fig.tight_layout()
    p = out / "stage1_trumans_curves.png"
    fig.savefig(p)
    print("[stage1] →", p)


def stage2(log: Path, out: Path):
    txt = log.read_text(errors="ignore")
    vq = [(int(a), float(b), float(c)) for a, b, c in re.findall(r"\[vq (\d+)/\d+\] nll \S+ mse (\S+) commit \S+ perp (\S+)", txt)]
    pr = [(int(a), float(b), float(c)) for a, b, c in re.findall(r"\[prior (\d+)/\d+\] ce \S+ acc (\S+) top5 (\S+)", txt)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4), dpi=150)
    if vq:
        x = [v[0] for v in vq]
        axes[0].plot(x, [v[1] for v in vq], color=C1, linewidth=2)
        axes[0].set_yscale("log")
        style(axes[0], "VQ-VAE reconstruction error", "step", "mse (log)")
        axes[1].plot(x, [v[2] for v in vq], color=C2, linewidth=2)
        axes[1].axhline(1024, color=MUTED, linewidth=0.8, linestyle="--")
        axes[1].text(x[-1], 1024, " 1024 codes", color=MUTED, fontsize=8, va="bottom", ha="right")
        style(axes[1], "Codebook perplexity (effective codes in use)", "step", "perplexity")
    if pr:
        x = [p[0] for p in pr]
        axes[2].plot(x, [p[1] for p in pr], color=C3, linewidth=2, label="top-1")
        axes[2].plot(x, [p[2] for p in pr], color=C1, linewidth=2, label="top-5")
        axes[2].set_ylim(0, 1.02)
        axes[2].legend(frameon=False, fontsize=8, loc="lower right")
        style(axes[2], "Context prior: next-token accuracy (held-in)", "step", "accuracy")
    fig.tight_layout()
    p = out / "stage2_walk_curves.png"
    fig.savefig(p)
    print("[stage2] →", p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", type=Path)
    ap.add_argument("--stage2-log", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage1:
        stage1(a.stage1, a.out)
    if a.stage2_log:
        stage2(a.stage2_log, a.out)


if __name__ == "__main__":
    main()
