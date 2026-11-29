"""把 rollout_stage1.py 的输出渲染成「参考（左）vs 策略（右）」对比视频。

用法（Pod 上）：
    isaaclab.sh -p scripts/render_rollouts.py --rollouts /data/inspect/rollouts_trumans --out /data/inspect/videos_trumans

对每个 ``<run>__<source>__<clip>_env<i>.npz``：
  1. 在 ``--clips-root/index.csv`` 里找同名参考片段，渲染（有缓存就跳过）；
  2. 渲染 rollout；
  3. ffmpeg 左右拼接 → ``<out>/<clip>_env<i>_side_by_side.mp4``，并把 rollout 的 ``_report.txt`` 摘要汇总到 ``summary.txt``。
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
INSPECT = HERE.parent / "chip" / "retarget" / "inspect_robot_motion.py"


def run(cmd: list[str]) -> None:
    print("$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def render(npz: Path, out_stem: Path, extra: list[str]) -> Path:
    mp4 = out_stem.with_suffix(".mp4")
    if mp4.exists():
        print("  已有，跳过:", mp4)
        return mp4
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    run([sys.executable, INSPECT, "--motion", npz, "--out", out_stem, *extra])
    if not mp4.exists():
        raise RuntimeError(f"没有生成 {mp4}（ffmpeg 装了吗？）")
    return mp4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clips-root", type=Path, default=Path("/data/robot_clips"))
    ap.add_argument("--scene", action="store_true", help="参考侧把 TRUMANS 场景画进去")
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=360)
    args = ap.parse_args()

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            sys.exit("找不到 ffmpeg（pip install imageio-ffmpeg）")
    index = {r["clip_id"]: args.clips_root / r["path"] for r in csv.DictReader(open(args.clips_root / "index.csv", newline=""))}
    by_name = {k.replace("/", "__"): v for k, v in index.items()}

    args.out.mkdir(parents=True, exist_ok=True)
    extra = ["--width", args.width, "--height", args.height]
    summary = []
    for npz in sorted(args.rollouts.glob("*.npz")):
        m = re.match(r"(?P<run>.+?)__(?P<clip>.+)_env(?P<i>\d+)$", npz.stem)
        if not m or m["clip"] not in by_name:
            print("跳过（认不出片段名）:", npz.name)
            continue
        clip, i = m["clip"], m["i"]
        print(f"\n=== {clip} env{i} ===", flush=True)
        ref_mp4 = render(by_name[clip], args.out / "_ref" / clip, extra + (["--scene"] if args.scene else []))
        pol_stem = args.out / "_policy" / f"{clip}_env{i}"
        pol_mp4 = render(npz, pol_stem, extra)
        sbs = args.out / f"{clip}_env{i}_side_by_side.mp4"
        run([ffmpeg, "-y", "-loglevel", "error", "-i", ref_mp4, "-i", pol_mp4,
             "-filter_complex", "[0:v][1:v]hstack=inputs=2:shortest=1", "-crf", "28", "-an", sbs])
        rep = pol_stem.with_name(pol_stem.name + "_report.txt")
        if rep.exists():
            lines = [l.strip() for l in rep.read_text().splitlines() if re.search(r"帧|路径|最低|高度|frames|path", l)]
            summary.append(f"{clip} env{i}: " + " | ".join(lines[:4]))
    (args.out / "summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))
    print("[render_rollouts] 完成 →", args.out)


if __name__ == "__main__":
    main()
