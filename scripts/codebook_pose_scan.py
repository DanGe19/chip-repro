"""离线（CPU、不用 Isaac）扫描 CHIP 技能库：从站立状态解码全部 1024 个 token，
看每个 token 想把机器人摆成什么姿势（运动学估计骨盆高度、膝盖角度）。
目的：回答"技能库里有没有蹲姿 token"，为 crouch-at-goal 任务做可行性判断。
用法: python scripts/codebook_pose_scan.py --ckpt /path/navigation.pth --xml /path/g1_mocap_29dof.xml
"""
import argparse, json
import numpy as np, torch

ISAAC_JOINTS = ["left_hip_pitch_joint","right_hip_pitch_joint","waist_yaw_joint","left_hip_roll_joint","right_hip_roll_joint",
    "waist_roll_joint","left_hip_yaw_joint","right_hip_yaw_joint","waist_pitch_joint","left_knee_joint","right_knee_joint",
    "left_shoulder_pitch_joint","right_shoulder_pitch_joint","left_ankle_pitch_joint","right_ankle_pitch_joint",
    "left_shoulder_roll_joint","right_shoulder_roll_joint","left_ankle_roll_joint","right_ankle_roll_joint",
    "left_shoulder_yaw_joint","right_shoulder_yaw_joint","left_elbow_joint","right_elbow_joint","left_wrist_roll_joint",
    "right_wrist_roll_joint","left_wrist_pitch_joint","right_wrist_pitch_joint","left_wrist_yaw_joint","right_wrist_yaw_joint"]
# 默认关节角（作者 G1_29DOF_REV_1_0_CFG init_state）
DEFAULT = {"hip_pitch": -0.312, "knee": 0.669, "ankle_pitch": -0.363, "elbow": 0.6,
           "left_shoulder_roll": 0.2, "left_shoulder_pitch": 0.2, "right_shoulder_roll": -0.2, "right_shoulder_pitch": 0.2}
# 动作缩放 = 0.25 * effort / stiffness（作者 G1_ACTION_SCALE 的计算方式）
W = 10 * 2 * np.pi
ST = {"5020": 0.003609725 * W**2, "7520_14": 0.010177520 * W**2, "7520_22": 0.025101925 * W**2, "4010": 0.00425 * W**2}
def scale_of(n):
    if "hip_pitch" in n or "hip_yaw" in n: return 0.25 * 88 / ST["7520_14"]
    if "hip_roll" in n: return 0.25 * 139 / ST["7520_22"]
    if "knee" in n: return 0.25 * 139 / ST["7520_22"]
    if "ankle" in n: return 0.25 * 50 / (2 * ST["5020"])
    if n in ("waist_roll_joint", "waist_pitch_joint"): return 0.25 * 50 / (2 * ST["5020"])
    if n == "waist_yaw_joint": return 0.25 * 88 / ST["7520_14"]
    if "wrist_pitch" in n or "wrist_yaw" in n: return 0.25 * 5 / ST["4010"]
    return 0.25 * 25 / ST["5020"]
def default_of(n):
    for k in ("hip_pitch", "knee", "ankle_pitch", "elbow"):
        if k in n: return DEFAULT[k]
    for k in ("left_shoulder_roll", "left_shoulder_pitch", "right_shoulder_roll", "right_shoulder_pitch"):
        if n.startswith(k): return DEFAULT[k]
    return 0.0


class Decoder(torch.nn.Module):
    def __init__(self, sd):
        super().__init__()
        p = "a2c_network.pi_net.decoder.backbone."
        self.mean = sd[p + "input_models.prop.running_obs_norm.mean"].float()
        self.var = sd[p + "input_models.prop.running_obs_norm.var"].float()
        self.ws = [(sd[p + f"trunk.mlp.{i}.weight"].float(), sd[p + f"trunk.mlp.{i}.bias"].float()) for i in (0, 2, 4, 6, 8)]
        self.codebook = sd["a2c_network.pi_net.quantizer.codebook"].float()
    def forward(self, prop, tok):
        x = (prop - self.mean) / torch.sqrt(self.var + 1e-5)
        x = torch.cat([x, self.codebook[tok]], -1)
        for i, (w, b) in enumerate(self.ws):
            x = x @ w.T + b
            if i < 4: x = torch.relu(x)
        return x


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--xml", required=True)
    ap.add_argument("--out", default="codebook_pose_scan.json"); ap.add_argument("--steps", type=int, default=25); a = ap.parse_args()
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"]
    dec = Decoder(sd)
    defaults = torch.tensor([default_of(n) for n in ISAAC_JOINTS]); scales = torch.tensor([scale_of(n) for n in ISAAC_JOINTS])
    # 站立、静止的本体感受：角速度 0，重力 (0,0,-1)，关节角=默认（差为 0），速度 0，上一动作 0；3 帧历史相同
    # 一个 token 只是一步的动作；蹲下是一串动作。这里把同一个 token 连续执行 N 步、假设关节完美跟踪目标
    # （不考虑平衡），看它把姿势推到哪里。prop = [角速度 3, 重力 3, 关节角-默认 29, 关节速度 29, 上一动作 29]，3 帧历史（新在前）
    N, dt = a.steps, 0.02
    import mujoco
    m0 = mujoco.MjModel.from_xml_path(a.xml)
    rng = {mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_JOINT, j): m0.jnt_range[j] for j in range(m0.njnt)}
    lo = torch.tensor([rng[n][0] for n in ISAAC_JOINTS]); hi = torch.tensor([rng[n][1] for n in ISAAC_JOINTS])
    q = defaults.clone()[None].expand(1024, -1).clone(); qv = torch.zeros(1024, 29); prev_a = torch.zeros(1024, 29)
    hist = []
    def frame_of(q, qv, prev_a):
        f = torch.zeros(1024, 93); f[:, 5] = -1.0; f[:, 6:35] = q - defaults; f[:, 35:64] = qv; f[:, 64:93] = prev_a
        return f
    for _ in range(3): hist.append(frame_of(q, qv, prev_a))
    with torch.no_grad():
        for _ in range(N):
            prop = torch.cat(hist[-1:] + hist[-2:-1] + hist[-3:-2], -1)
            act = dec(prop, torch.arange(1024))
            tgt = act * scales + defaults
            q_new = torch.minimum(torch.maximum(q + 0.5 * (tgt - q), lo), hi)   # 近似 PD 跟踪 + 关节限位
            qv = ((q_new - q) / dt).clamp(-20, 20); q = q_new; prev_a = act
            hist.append(frame_of(q, qv, prev_a))
    target = q
    import mujoco
    m = mujoco.MjModel.from_xml_path(a.xml); d = mujoco.MjData(m)
    qadr = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j): m.jnt_qposadr[j] for j in range(m.njnt)}
    feet = [i for i in range(m.nbody) if "ankle_roll" in mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i)]
    pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    def kin_height(q29):
        d.qpos[:] = 0; d.qpos[3] = 1.0
        for n, v in zip(ISAAC_JOINTS, q29): d.qpos[qadr[n]] = float(v)
        mujoco.mj_kinematics(m, d)
        foot_z = min(d.xpos[i, 2] for i in feet) - 0.03        # 脚底约在踝关节下 3 cm
        return float(d.xpos[pelvis, 2] - foot_z)
    h0 = kin_height(defaults)
    hs = np.array([kin_height(t) for t in target])
    knee = target[:, [9, 10]].mean(1).numpy(); hipp = target[:, [0, 1]].mean(1).numpy()
    res = {"standing_height": h0, "height": hs.tolist(), "knee": knee.tolist(), "hip_pitch": hipp.tolist()}
    json.dump(res, open(a.out, "w"))
    print(f"站立姿势运动学骨盆高度 {h0:.3f} m")
    for lo, hi in [(0, 0.45), (0.45, 0.55), (0.55, 0.62), (0.62, 0.68), (0.68, 2)]:
        n = int(((hs >= lo) & (hs < hi)).sum()); print(f"  高度 [{lo:.2f},{hi:.2f}) : {n:4d} 个 token")
    order = np.argsort(hs)
    print("最矮的 10 个 token:", [(int(i), round(float(hs[i]), 3), round(float(knee[i]), 2)) for i in order[:10]])
    print("最高的 5 个 token:", [(int(i), round(float(hs[i]), 3)) for i in order[-5:]])


if __name__ == "__main__":
    main()
