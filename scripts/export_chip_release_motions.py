"""把我们的 RobotMotion npz（GMR 重定向 + 清洗后的 TRUMANS 片段）导出成作者开源代码 chip_release 的 motion JSON。

    python scripts/export_chip_release_motions.py --root /data/robot_clips --out /data/chip_release/chip/data/motions/trumans_ours \
        [--sources trumans] [--limit 20] [--robot-xml /data/GMR/assets/unitree_g1/g1_mocap_29dof.xml]

格式见 chip_release/docs/motion_data_format.md：每帧 = root_pos(3) + root_quat(4, xyzw) + joint_pos(N_j) + body_pos(N_b·3) + body_quat(N_b·4)。
连杆世界位姿用 MuJoCo 正向运动学从关节角算出来；关节/连杆顺序写进文件，他们的加载器按名字重排。
自动跳过 ``<root>/exclude.txt`` 里的片段（screen_clips.py 生成）。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from chip.retarget.robot_motion import G1_DOF_NAMES  # noqa: E402

# chip_release 的跟踪环境用到的 14 个连杆（unitree_g1_base_cfg.ROBOT_BODY_NAMES），全部导出以防万一
BODY_ORDER = [
    "pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link", "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link",
    "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link",
]


def fk_frames(model, data, root_pos, root_rot_xyzw, dof_pos, dof_names, body_ids, jnt_qpos_adr):
    """返回 (T, 3+4+Nj+Nb*7) 的帧矩阵。"""
    import mujoco as mj
    T = len(root_pos)
    Nb = len(body_ids)
    out = np.zeros((T, 3 + 4 + len(dof_names) + Nb * 7), dtype=np.float32)
    for t in range(T):
        q = data.qpos
        q[:3] = root_pos[t]
        x, y, z, w = root_rot_xyzw[t]
        q[3:7] = (w, x, y, z)                                  # MuJoCo 自由关节用 wxyz
        for j, adr in enumerate(jnt_qpos_adr):
            q[adr] = dof_pos[t, j]
        mj.mj_kinematics(model, data)
        bp = data.xpos[body_ids]                               # (Nb, 3)
        bq = data.xquat[body_ids]                              # (Nb, 4) wxyz
        bq_xyzw = np.concatenate([bq[:, 1:], bq[:, :1]], axis=1)
        out[t, :3] = root_pos[t]
        out[t, 3:7] = root_rot_xyzw[t]
        out[t, 7:7 + len(dof_names)] = dof_pos[t]
        o = 7 + len(dof_names)
        out[t, o:o + Nb * 3] = bp.reshape(-1)
        out[t, o + Nb * 3:] = bq_xyzw.reshape(-1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("/data/robot_clips"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sources", nargs="*", default=["trumans"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--robot-xml", type=Path, default=Path("/data/GMR/assets/unitree_g1/g1_mocap_29dof.xml"))
    ap.add_argument("--min-seconds", type=float, default=2.0)
    a = ap.parse_args()

    import mujoco as mj
    model = mj.MjModel.from_xml_path(str(a.robot_xml))
    data = mj.MjData(model)
    body_ids = [mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, n) for n in BODY_ORDER]
    assert all(i >= 0 for i in body_ids), "MJCF 里缺少某个连杆名"
    jnt_qpos_adr = []
    for n in G1_DOF_NAMES:
        jid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, n)
        assert jid >= 0, f"MJCF 里没有关节 {n}"
        jnt_qpos_adr.append(int(model.jnt_qposadr[jid]))

    rows = list(csv.DictReader(open(a.root / "index.csv", newline="")))
    rows = [r for r in rows if r["source"] in a.sources]
    bad = set()
    if (a.root / "exclude.txt").exists():
        bad = {l.strip() for l in (a.root / "exclude.txt").read_text().splitlines() if l.strip()}
    rows = [r for r in rows if r["clip_id"] not in bad]
    if a.limit:
        rows = rows[: a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"[export] {len(rows)} 条片段（排除 {len(bad)} 条）→ {a.out}", flush=True)

    n_ok, secs = 0, 0.0
    for i, r in enumerate(rows):
        d = np.load(a.root / r["path"], allow_pickle=True)
        meta = d["meta"].item()
        fps = float(meta["fps"])
        root_pos = np.asarray(d["root_pos"], dtype=np.float64)
        root_rot = np.asarray(d["root_rot"], dtype=np.float64)
        dof_pos = np.asarray(d["dof_pos"], dtype=np.float64)
        if len(root_pos) / fps < a.min_seconds:
            continue
        frames = fk_frames(model, data, root_pos, root_rot, dof_pos, G1_DOF_NAMES, body_ids, jnt_qpos_adr)
        doc = {"robot": {"fps": fps, "quat_order": "xyzw", "joint_order": list(G1_DOF_NAMES), "body_order": BODY_ORDER,
                         "frames": frames.round(5).tolist(),
                         "source": r["source"], "clip_id": r["clip_id"]}}
        name = r["clip_id"].replace("/", "__") + ".json"
        (a.out / name).write_text(json.dumps(doc, separators=(",", ":")))
        n_ok += 1
        secs += len(root_pos) / fps
        if i % 100 == 0:
            print(f"[export] {i}/{len(rows)} 已写 {n_ok} 条，{secs / 3600:.2f} h", flush=True)
    print(f"[export] 完成：{n_ok} 条，{secs / 3600:.2f} h，示例帧维度 {frames.shape[1]}（应为 {3 + 4 + 29 + len(BODY_ORDER) * 7}）")


if __name__ == "__main__":
    main()
