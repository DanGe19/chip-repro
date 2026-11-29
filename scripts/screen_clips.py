"""筛掉"半坐/靠着隐形家具"的参考片段（TRUMANS 不追踪家具，人坐在凳子上时骨盆高度不低、但脚伸在身体前面）。

    python scripts/screen_clips.py --root /data/robot_clips --sources trumans [--offset-p95 0.35] [--offset-mean 0.25] [--sole-median 0.08] [--dry-run]

判据：骨盆在地面上的投影到两脚中点的水平距离 d（米）。走路/站立时脚在骨盆正下方（d 小），
半坐时脚在前方很远（d 大）。对每条片段算 d 的均值和 p95：
  - 打印分布直方图；
  - 把 p95 > --offset-p95 或 均值 > --offset-mean 的片段写进 ``<root>/exclude.txt``（一行一个 clip_id）；
  - 每条片段的统计写进 ``<root>/clip_stats.csv``（也顺带记录骨盆倾角，仅供参考：G1 骨盆系本身不竖直，倾角不能当判据）。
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


def quat_rotate_xyzw(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """q (T,4) xyzw, v (T,B,3) → (T,B,3)。"""
    u, w = q[:, None, :3], q[:, None, 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


FOOT_SOLE_OFFSET = 0.035   # 与 inspect_robot_motion.py 一致：ankle_roll_link 原点到脚底


def feet_offset_m(d, root_pos: np.ndarray, root_rot: np.ndarray):
    """返回 (骨盆水平投影到两脚中点的距离 (T,), 两脚脚底高度 (T,2))。没有 body_pos 时返回 (None, None)。"""
    if "body_pos" not in d.files or d["body_pos"].ndim != 3:
        return None, None
    if "body_names" in d.files:
        names = [str(n) for n in d["body_names"]]
    elif "meta" in d.files and d["meta"].item().get("body_names"):
        names = [str(n) for n in d["meta"].item()["body_names"]]
    else:
        return None, None
    feet = [i for i, n in enumerate(names) if "ankle_roll" in n] or [i for i, n in enumerate(names) if "ankle" in n or "foot" in n]
    if len(feet) < 2:
        return None, None
    local = np.asarray(d["body_pos"], dtype=np.float64)[:, feet[:2]]
    world = root_pos[:, None, :] + quat_rotate_xyzw(root_rot, local)
    mid = world.mean(1)
    return np.linalg.norm(mid[:, :2] - root_pos[:, :2], axis=1), world[:, :, 2] - FOOT_SOLE_OFFSET


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/data/robot_clips"))
    ap.add_argument("--offset-p95", type=float, default=0.35)
    ap.add_argument("--offset-mean", type=float, default=0.25)
    ap.add_argument("--sole-median", type=float, default=0.08, help="任一脚脚底中位高度超过它 → 悬空/站在未追踪的台面上，剔除")
    ap.add_argument("--sources", nargs="*", default=None, help="只看这些来源（默认全部）")
    ap.add_argument("--dry-run", action="store_true", help="只打印分布，不写 exclude.txt")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.root / "index.csv", newline="")))
    if a.sources:
        rows = [r for r in rows if r["source"] in a.sources]
    stats, excluded = [], []
    for r in rows:
        d = np.load(a.root / r["path"], allow_pickle=True)
        root_pos = np.asarray(d["root_pos"], dtype=np.float64)
        root_rot = np.asarray(d["root_rot"], dtype=np.float64)
        tilt = pelvis_tilt_deg(root_rot)
        off, sole = feet_offset_m(d, root_pos, root_rot)
        if off is None:
            off, sole = np.zeros(len(tilt)), np.zeros((len(tilt), 2))
        sole_med = float(np.median(sole, axis=0).max())
        h = root_pos[:, 2]
        s = {"clip_id": r["clip_id"], "source": r["source"], "frames": int(len(tilt)),
             "offset_mean": float(off.mean()), "offset_p95": float(np.percentile(off, 95)), "offset_max": float(off.max()),
             "sole_median": sole_med, "sole_min": float(sole.min()),
             "tilt_mean": float(tilt.mean()), "tilt_p95": float(np.percentile(tilt, 95)),
             "pelvis_min": float(h.min()), "pelvis_mean": float(h.mean())}
        reasons = []
        if s["offset_p95"] > a.offset_p95 or s["offset_mean"] > a.offset_mean:
            reasons.append("sit")
        if sole_med > a.sole_median:
            reasons.append("float")
        s["reason"] = "+".join(reasons)
        bad = bool(reasons)
        s["excluded"] = int(bad)
        stats.append(s)
        if bad:
            excluded.append(r["clip_id"])

    with open(a.root / "clip_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
        w.writeheader()
        w.writerows(stats)
    if not a.dry_run:
        (a.root / "exclude.txt").write_text("\n".join(excluded) + ("\n" if excluded else ""))

    p95 = np.array([s["offset_p95"] for s in stats])
    print("骨盆→两脚中点 水平距离 p95 分布（米）：")
    edges = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.7, 1.0, 9.0]
    hist, _ = np.histogram(p95, bins=edges)
    for lo, hi, n in zip(edges[:-1], edges[1:], hist):
        print(f"  {lo:4.2f}–{hi:4.2f}: {n:5d} {'#' * int(60 * n / max(1, hist.max()))}")
    sm = np.array([s["sole_median"] for s in stats])
    print("脚底中位高度分布（米）：")
    edges2 = [-1, 0.0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.15, 0.2, 9.0]
    hist2, _ = np.histogram(sm, bins=edges2)
    for lo, hi, n in zip(edges2[:-1], edges2[1:], hist2):
        print(f"  {lo:5.2f}–{hi:4.2f}: {n:5d} {'#' * int(60 * n / max(1, hist2.max()))}")
    means = np.array([s["offset_mean"] for s in stats])
    print("均值分位数 50/90/99:", np.percentile(means, [50, 90, 99]).round(3), " p95 分位数 50/90/99:", np.percentile(p95, [50, 90, 99]).round(3))
    secs = sum(s["frames"] for s in stats if s["excluded"]) / 50.0
    n_sit = sum("sit" in s["reason"] for s in stats); n_float = sum("float" in s["reason"] for s in stats)
    print(f"\n{'（dry-run，未写文件）' if a.dry_run else ''}排除 {len(excluded)}/{len(stats)} 条（约 {secs / 3600:.2f} h；坐姿 {n_sit}，悬空 {n_float}）→ {a.root / 'exclude.txt'}")
    worst = sorted(stats, key=lambda s: -s["offset_p95"])[:8]
    print("脚离骨盆最远的 8 条：")
    for s in worst:
        print(f"  {s['clip_id']}: mean {s['offset_mean']:.2f} m p95 {s['offset_p95']:.2f} m pelvis_min {s['pelvis_min']:.2f} m")
    worst = sorted(stats, key=lambda s: -s["sole_median"])[:8]
    print("脚悬得最高的 8 条：")
    for s in worst:
        print(f"  {s['clip_id']}: 脚底中位 {s['sole_median']:+.3f} m 最低 {s['sole_min']:+.3f} m pelvis_mean {s['pelvis_mean']:.2f} m")


if __name__ == "__main__":
    main()
