"""量化策略回放的"抖动"：和参考动作比关节速度 / 加速度 / 高频能量占比。

    python scripts/jitter_report.py --rollouts /data/inspect/rollouts_trumans --clips-root /data/robot_clips [--ema 0.5]

对每个 rollout npz（``<run>__<clip>_env<i>.npz``）找同名参考片段，重采样到同一帧率后算：
  - vel_rms  关节角速度 RMS（rad/s）
  - acc_rms  关节角加速度 RMS（rad/s²）
  - hf_ratio 高频能量占比：速度信号功率谱中 >4 Hz 的能量 / 总能量（人走路主要 <3 Hz）
分腿（12 个腿关节）、腰（3）、手臂（14）三组报告，并给出"策略 / 参考"的倍数。
``--ema a`` 额外报告对策略关节角做一阶低通 q_t = a·q_{t-1} + (1-a)·q_t 之后的数字（估计滤波能减多少抖）。
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chip.retarget.robot_motion import G1_DOF_NAMES  # noqa: E402

GROUPS = {
    "legs": [i for i, n in enumerate(G1_DOF_NAMES) if any(k in n for k in ("hip", "knee", "ankle"))],
    "waist": [i for i, n in enumerate(G1_DOF_NAMES) if "waist" in n],
    "arms": [i for i, n in enumerate(G1_DOF_NAMES) if any(k in n for k in ("shoulder", "elbow", "wrist"))],
}


def fps_of(d) -> float:
    if "fps" in d.files:
        return float(d["fps"])
    return float(d["meta"].item()["fps"])


def resample(x: np.ndarray, fps_in: float, fps_out: float) -> np.ndarray:
    if abs(fps_in - fps_out) < 1e-6:
        return x
    t_in = np.arange(len(x)) / fps_in
    t_out = np.arange(0, t_in[-1], 1.0 / fps_out)
    return np.stack([np.interp(t_out, t_in, x[:, j]) for j in range(x.shape[1])], 1)


def stats(q: np.ndarray, fps: float, hf_hz: float = 4.0) -> dict:
    v = np.diff(q, axis=0) * fps
    a = np.diff(v, axis=0) * fps
    # 功率谱（每个关节），>hf_hz 的能量占比
    V = np.fft.rfft(v - v.mean(0), axis=0)
    f = np.fft.rfftfreq(len(v), 1.0 / fps)
    P = np.abs(V) ** 2
    hf = P[f > hf_hz].sum(0) / np.maximum(P.sum(0), 1e-12)
    out = {}
    for g, idx in GROUPS.items():
        out[g] = {"vel_rms": float(np.sqrt((v[:, idx] ** 2).mean())),
                  "acc_rms": float(np.sqrt((a[:, idx] ** 2).mean())),
                  "hf_ratio": float(hf[idx].mean())}
    return out


def ema(q: np.ndarray, a: float) -> np.ndarray:
    y = q.copy()
    for t in range(1, len(q)):
        y[t] = a * y[t - 1] + (1 - a) * q[t]
    return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--clips-root", type=Path, default=Path("/data/robot_clips"))
    ap.add_argument("--ema", type=float, default=None)
    ap.add_argument("--fps", type=float, default=50.0)
    a = ap.parse_args()

    index = {r["clip_id"].replace("/", "__"): a.clips_root / r["path"] for r in csv.DictReader(open(a.clips_root / "index.csv", newline=""))}
    acc = {"policy": [], "reference": [], "policy_ema": []}
    for npz in sorted(a.rollouts.glob("*.npz")):
        m = re.match(r"(?P<run>.+?)__(?P<clip>.+)_env(?P<i>\d+)$", npz.stem)
        if not m or m["clip"] not in index:
            continue
        pol = np.load(npz, allow_pickle=True)
        ref = np.load(index[m["clip"]], allow_pickle=True)
        qp = resample(np.asarray(pol["dof_pos"], dtype=np.float64), fps_of(pol), a.fps)
        qr = resample(np.asarray(ref["dof_pos"], dtype=np.float64), fps_of(ref), a.fps)
        T = min(len(qp), len(qr))
        if T < 50:
            continue
        sp, sr = stats(qp[:T], a.fps), stats(qr[:T], a.fps)
        acc["policy"].append(sp); acc["reference"].append(sr)
        if a.ema is not None:
            acc["policy_ema"].append(stats(ema(qp[:T], a.ema), a.fps))
        print(f"{m['clip']} env{m['i']}: legs acc {sp['legs']['acc_rms']:.0f} vs ref {sr['legs']['acc_rms']:.0f} rad/s² | "
              f"arms acc {sp['arms']['acc_rms']:.0f} vs ref {sr['arms']['acc_rms']:.0f} | arms hf {sp['arms']['hf_ratio']:.2f} vs {sr['arms']['hf_ratio']:.2f}")

    def mean(lst, g, k):
        return float(np.mean([s[g][k] for s in lst])) if lst else float("nan")

    print(f"\n{'':8s}{'metric':10s}{'reference':>11s}{'policy':>10s}{'ratio':>7s}" + (f"{'policy+EMA':>12s}{'ratio':>7s}" if a.ema is not None else ""))
    for g in GROUPS:
        for k in ("vel_rms", "acc_rms", "hf_ratio"):
            r, p = mean(acc["reference"], g, k), mean(acc["policy"], g, k)
            line = f"{g:8s}{k:10s}{r:11.3f}{p:10.3f}{min(p / max(r, 1e-9), 999):7.2f}"
            if a.ema is not None:
                e = mean(acc["policy_ema"], g, k)
                line += f"{e:12.3f}{min(e / max(r, 1e-9), 999):7.2f}"
            print(line)
    print("\n说明：acc_rms 单位 rad/s²；hf_ratio 是速度谱中 >4 Hz 的能量占比（0–1），人走路通常 <0.1。ratio = 策略/参考。")


if __name__ == "__main__":
    main()
