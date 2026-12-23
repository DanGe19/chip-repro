"""把 plan_nav_mppi.py --mppi_record 存的 npz 用 MuJoCo 离屏渲染成视频（RunPod 上 Isaac 不能渲染）。

用法：
    python scripts/render_nav_records.py --records results/records --out site/videos/nav --xml <g1_mocap_29dof.xml>
    # 同一局 PPO 和规划器并排：
    python scripts/render_nav_records.py ... --pair policy_rec mppi_rec_combo
每个 npz：fps, root_pos (T,3), root_quat_wxyz (T,4), joint_pos (T,29, Isaac 顺序), joint_names, goal_xy, outcome。
关节按名字对到 MJCF 的关节；目标点画成地上的绿色圆盘，机器人走过的路线画成细线。
"""
from __future__ import annotations
import argparse, os, re, subprocess
from pathlib import Path
import numpy as np
os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco


def ffmpeg_bin():
    import shutil
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


FFMPEG = None


def load_model(xml: Path):
    m = mujoco.MjModel.from_xml_path(str(xml))
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    return m, names


def render_one(m, jnames, npz: Path, out_mp4: Path, label: str, w=640, h=480, stride=1):
    d = np.load(npz, allow_pickle=True)
    fps = float(d["fps"]) / stride; rp = d["root_pos"]; rq = d["root_quat_wxyz"]; jp = d["joint_pos"]
    src = [str(x) for x in d["joint_names"]]; goal = d["goal_xy"]; outcome = str(d["outcome"])
    data = mujoco.MjData(m)
    qadr = {n: m.jnt_qposadr[j] for j, n in enumerate(jnames) if n}
    cols = [(i, qadr[n]) for i, n in enumerate(src) if n in qadr]
    missing = [n for n in src if n not in qadr]
    if missing:
        print("  MJCF 里找不到的关节:", missing)
    r = mujoco.Renderer(m, height=h, width=w)
    cam = mujoco.MjvCamera(); cam.distance = 3.2; cam.elevation = -25; cam.azimuth = 135
    path = []
    tmp = out_mp4.with_suffix(".raw")
    ff = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                           "-r", f"{fps:g}", "-i", "-", "-vf", f"drawtext=text='{label}  {outcome}':x=10:y=10:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.5",
                           "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "veryfast", str(out_mp4)], stdin=subprocess.PIPE)
    for t in range(0, rp.shape[0], stride):
        data.qpos[:3] = rp[t]; data.qpos[3:7] = rq[t]
        for i, a in cols:
            data.qpos[a] = jp[t, i]
        mujoco.mj_forward(m, data)
        path.append(rp[t, :2].copy())
        mid = 0.5 * (rp[t, :2] + goal)
        cam.lookat[:] = [mid[0], mid[1], 0.5]
        r.update_scene(data, camera=cam)
        sc = r.scene
        def add(gtype, size, pos, rgba, mat=np.eye(3)):
            if sc.ngeom >= sc.maxgeom: return
            mujoco.mjv_initGeom(sc.geoms[sc.ngeom], gtype, np.asarray(size, float), np.asarray(pos, float), mat.flatten(), np.asarray(rgba, np.float32))
            sc.ngeom += 1
        add(mujoco.mjtGeom.mjGEOM_CYLINDER, [0.3, 0.003, 0], [goal[0], goal[1], 0.003], [0.1, 0.8, 0.2, 0.5])
        for (ox, oy, orr) in (d["nogo"] if "nogo" in d.files else []):
            add(mujoco.mjtGeom.mjGEOM_CYLINDER, [orr, 0.4, 0], [ox, oy, 0.4], [0.9, 0.15, 0.1, 0.35])
        for p in path[::5]:
            add(mujoco.mjtGeom.mjGEOM_SPHERE, [0.02, 0, 0], [p[0], p[1], 0.02], [0.2, 0.4, 1.0, 0.8])
        ff.stdin.write(r.render().tobytes())
    ff.stdin.close(); ff.wait()
    return out_mp4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--xml", type=Path, required=True)
    ap.add_argument("--pair", nargs=2, default=None, help="两个前缀（如 policy_rec mppi_rec_combo），同一局左右拼接")
    ap.add_argument("--grid", nargs="+", default=None, help="2–4 个前缀，同一局拼成 2x2 网格（grid_s<seed>_ep<k>.mp4）")
    ap.add_argument("--eps", nargs="*", type=int, default=None, help="只处理这些局号")
    ap.add_argument("--seed", type=int, default=None, help="只处理这个种子")
    ap.add_argument("--stride", type=int, default=1, help="隔几帧取一帧（CPU 渲染加速）")
    a = ap.parse_args()
    global FFMPEG
    FFMPEG = ffmpeg_bin()
    a.out.mkdir(parents=True, exist_ok=True)
    m, jn = load_model(a.xml)
    labels = {"mppi_warmL": "Token MPPI + warm start (warmL, no training)", "wp_wpG": "Waypoint MPPI + detour cost (wpG)", "mppi_rec_combo": "Token MPPI combo (no training)", "mppi_narrow": "Token MPPI narrow (no training)", "policy_ppoN": "PPO (no-go zone not seen)", "wp_wpN": "Waypoint MPPI + no-go cost", "wp_wp0": "Waypoint MPPI over frozen PPO", "policy_rec": "PPO (trained)", "mppi_rec_combo": "Token MPPI combo (no training)",
              "mppi_gaitA": "combo + speed cap (gaitA)", "mppi_gaitB": "gaitA + prior w0.1 (gaitB)", "mppi_gaitC": "gaitB + joint-accel (gaitC)",
              "mppi_mixP": "PPO-mixed proposals (mixP)", "mppi_narrow": "narrowed prior (narrow)",
              "mppi_wL_nogo": "Token MPPI warmL + detour cost", "mppi_wL_S64": "warmL, 64 copies", "mppi_wL_S32": "warmL, 32 copies",
              "policy_push_ppo": "PPO + pushes", "mppi_push_wL": "warmL + pushes", "mppi_wL_gait": "warmL + gait costs", "mppi_wL_carrot": "geometric path + token MPPI"}
    want = set(a.grid or []) | set(a.pair or [])
    done = {}
    for npz in sorted(a.records.glob("*.npz")):
        stem = npz.stem
        pre = re.sub(r"_s\d+_ep\d+$", "", stem)
        mm = re.search(r"_s(\d+)_ep(\d+)$", stem)
        if want and pre not in want: continue
        if a.seed is not None and (not mm or int(mm.group(1)) != a.seed): continue
        if a.eps is not None and (not mm or int(mm.group(2)) not in a.eps): continue
        mp4 = a.out / f"{stem}.mp4"
        if not mp4.exists():
            render_one(m, jn, npz, mp4, labels.get(pre, pre), stride=a.stride)
            print("渲染:", mp4)
        done[stem] = mp4
    if a.pair:
        L, R = a.pair
        for stem, mp4 in done.items():
            if not stem.startswith(L + "_"): continue
            other = done.get(R + stem[len(L):])
            if other is None: continue
            sbs = a.out / f"side_by_side{stem[len(L):]}.mp4"
            subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-i", str(mp4), "-i", str(other), "-filter_complex",
                            "[0:v]tpad=stop_mode=clone:stop_duration=10[a];[1:v]tpad=stop_mode=clone:stop_duration=10[b];[a][b]hstack=inputs=2:shortest=0[v]",
                            "-map", "[v]", "-t", "8.2", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(sbs)], check=True)
            print("并排:", sbs)
    if a.grid:
        pres = a.grid
        suffixes = sorted({stem[len(pres[0]):] for stem in done if stem.startswith(pres[0] + "_")})
        for suf in suffixes:
            vids = [done.get(p + suf) for p in pres]
            if any(v is None for v in vids): continue
            n = len(vids)
            ins = sum([["-i", str(v)] for v in vids], [])
            pads = "".join(f"[{i}:v]tpad=stop_mode=clone:stop_duration=10[v{i}];" for i in range(n))
            if n == 2:
                lay = "[v0][v1]hstack=inputs=2[v]"
            elif n == 3:
                lay = "[v0][v1][v2]hstack=inputs=3[v]"
            else:
                lay = "[v0][v1]hstack=inputs=2[t];[v2][v3]hstack=inputs=2[b];[t][b]vstack=inputs=2[v]"
            out = a.out / f"grid{suf}.mp4"
            subprocess.run([FFMPEG, "-y", "-loglevel", "error", *ins, "-filter_complex", pads + lay, "-map", "[v]", "-t", "8.2",
                            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p", str(out)], check=True)
            print("网格:", out)


if __name__ == "__main__":
    main()
