"""筛掉"骨盆后仰/前倾过大"的参考片段（典型：人半坐在 TRUMANS 没追踪的家具上）。

    python scripts/screen_clips.py --root /data/robot_clips [--tilt-p95 25] [--tilt-mean 15]

对 index.csv 里每条片段算骨盆倾角（骨盆 z 轴与世界竖直方向的夹角）：
  - 打印倾角分布直方图；
  - 把 p95 倾角 > --tilt-p95 或 平均倾角 > --tilt-mean 的片段写进 ``<root>/exclude.txt``（一行一个 clip_id）；
  - 把每条片段的统计写进 ``<root>/clip_stats.csv``。
G1ImitationEnv 读取 motion_dir/exclude.txt 自动跳过这些片段。
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def pelvis_tilt_deg(root_rot_xyzw: np.ndarray) -> np.ndarray:
    """骨盆局部 z 轴在世界系里与竖直方向的夹角（度）。"""
    x, y, z, w = root_rot_xyzw.T
    # R @ [0,0,1] 的 z 分量 = 1 - 2(x² + y²)
    up_z = 1.0 - 2.0 * (x * x + y * y)
    return np.degrees(np.arccos(np.clip(up_z, -1.0, 1.0)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/data/robot_clips"))
    ap.add_argument("--tilt-p95", type=float, default=25.0)
    ap.add_argument("--tilt-mean", type=float, default=15.0)
    ap.add_argument("--sources", nargs="*", default=None, help="只看这些来源（默认全部）")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.root / "index.csv", newline="")))
    if a.sources:
        rows = [r for r in rows if r["source"] in a.sources]
    stats, excluded = [], []
    for r in rows:
        d = np.load(a.root / r["path"], allow_pickle=True)
        tilt = pelvis_tilt_deg(np.asarray(d["root_rot"], dtype=np.float64))
        h = np.asarray(d["root_pos"])[:, 2]
        s = {"clip_id": r["clip_id"], "source": r["source"], "frames": int(len(tilt)),
             "tilt_mean": float(tilt.mean()), "tilt_p95": float(np.percentile(tilt, 95)), "tilt_max": float(tilt.max()),
             "pelvis_min": float(h.min()), "pelvis_mean": float(h.mean())}
        bad = s["tilt_p95"] > a.tilt_p95 or s["tilt_mean"] > a.tilt_mean
        s["excluded"] = int(bad)
        stats.append(s)
        if bad:
            excluded.append(r["clip_id"])

    with open(a.root / "clip_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
        w.writeheader()
        w.writerows(stats)
    (a.root / "exclude.txt").write_text("\n".join(excluded) + ("\n" if excluded else ""))

    p95 = np.array([s["tilt_p95"] for s in stats])
    print("骨盆倾角 p95 分布（度）：")
    edges = [0, 5, 10, 15, 20, 25, 30, 40, 60, 90, 180]
    hist, _ = np.histogram(p95, bins=edges)
    for lo, hi, n in zip(edges[:-1], edges[1:], hist):
        print(f"  {lo:3d}–{hi:3d}: {n:5d} {'#' * int(60 * n / max(1, hist.max()))}")
    secs = sum(s["frames"] for s in stats if s["excluded"]) / 50.0
    print(f"\n排除 {len(excluded)}/{len(stats)} 条（约 {secs / 3600:.2f} h）→ {a.root / 'exclude.txt'}")
    worst = sorted(stats, key=lambda s: -s["tilt_p95"])[:8]
    print("最歪的 8 条：")
    for s in worst:
        print(f"  {s['clip_id']}: mean {s['tilt_mean']:.0f}° p95 {s['tilt_p95']:.0f}° pelvis_min {s['pelvis_min']:.2f} m")


if __name__ == "__main__":
    main()
