"""由 SolidWorks 匯出的元件位姿 + 零件質量性質, 產生
    ../biped_wheel_v1.urdf             (Isaac Lab / 通用)
    ../../sim/mujoco/biped_wheel_v1.xml (MuJoCo MJCF: 含膝馬達 tendon、IMU、站姿 keyframe)

用法:
    python sw_extract.py      (base 環境, 需 SolidWorks 開著組合件; 改 CAD 後重跑)
    python gen_robot.py       (任何有 numpy 的環境)

座標:
    SolidWorks 組合件: X = 後, Y = 上, Z = 左, mm, 原點 = 兩髖軸中點
    URDF base_link:    x = 前, y = 左, z = 上, m,  原點同上
關節 (與 cad/v1/kin.py 相同定義: 從「朝下」開始繞 +y 轉, 正 = 往後擺):
    hip_*   = 大腿絕對角 th_t                     (髖 RS04 直接驅動)
    knee_*  = 小腿相對大腿 = th_s - th_t           (樹狀結構用的相對角)
    wheel_* = 輪子轉角 (連續)
    膝 RS04 經平行四連桿驅動「小腿絕對角」th_s = hip + knee:
        膝馬達力矩 tau_c → 廣義力 Q_hip += tau_c, Q_knee = tau_c
        MJCF 用 fixed tendon (hip + knee) 上的馬達實作; URDF 端要在環境程式裡做這個映射。
    機構限制: 曲柄-大腿夾角 phi = knee + 187.8 ∈ [30, 150] deg → knee ∈ [-157.8, -37.8] deg
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))           # urdf/
PROJ = os.path.normpath(os.path.join(ROOT, ".."))           # 雙足輪式_v1/
MJ_DIR = os.path.join(PROJ, "sim", "mujoco")

PSI0 = 187.8
HIP_LIM = (5.0, 120.0)                 # deg, th_t (README §3, 限制角度1/3)
KNEE_LIM = (30.0 - PSI0, 150.0 - PSI0)  # deg
STAND = dict(hip=58.54, knee=-117.08, hip_height=0.588)   # d = 334 mm 標準站姿 (kin.solve)

# RobStride 規格 (官方手冊): 峰值 / 額定 N.m, 空載轉速 rad/s
RS04 = dict(peak=120.0, rated=40.0, vel=200 * 2 * math.pi / 60, armature=0.04)
RS03 = dict(peak=60.0, rated=20.0, vel=195 * 2 * math.pi / 60, armature=0.02)
# armature = 轉子反射慣量估計值 (kg m^2), 實機量測後更新

M_A2U = np.array([[-1.0, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])   # 組合件 → URDF base


def Ry(deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rpy_from_R(R):
    """URDF rpy (固定軸 X→Y→Z): R = Rz(yaw) Ry(pitch) Rx(roll)"""
    sy = -R[2, 0]
    pitch = math.asin(max(-1.0, min(1.0, sy)))
    if abs(sy) < 0.999999:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        yaw = 0.0
    return roll, pitch, yaw


def quat_from_R(R):
    """MuJoCo quat (w x y z)"""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s
    return w, x, y, z


def f(v, n=6):
    return " ".join(f"{x:.{n}f}".rstrip("0").rstrip(".") if abs(x) > 1e-12 else "0" for x in v)


# ---------------------------------------------------------------- 讀資料
data = json.load(open(os.path.join(HERE, "sw_extract.json"), encoding="utf-8"))
parts = data["parts"]
comps = []
for c in data["components"]:
    T = c["T"]
    R = np.array([[T[0], T[3], T[6]], [T[1], T[4], T[7]], [T[2], T[5], T[8]]])
    t = np.array(T[9:12])
    comps.append(dict(name=c["name"], path=c["path"],
                      part=os.path.splitext(os.path.basename(c["path"]))[0],
                      R=M_A2U @ R, t=M_A2U @ t, z_asm=T[11]))


def link_of(c):
    n, p, z = c["name"], c["part"], c["z_asm"]
    side = "L" if z > 0 else "R"
    if p in ("RS04_MAIN",) or p.startswith(("body_", "extrusion", "env_", "knee_yoke", "knee_shroud",
                                             "tube_al_12x2", "crank", "bracket_", "handle_")):
        return "base_link"
    if p == "RS04_HORN":
        return f"thigh_{side}" if abs(z) < 0.218 else "base_link"   # 髖馬達轉子 (|z| 0.194) 跟大腿; 膝馬達轉子 (|z| 0.243, 帶曲柄) 留在機身
    if p.startswith(("thigh", "knee_shaft", "knee_sleeve", "coupler", "pin_", "bearing_6800", "shim")):
        return f"thigh_{side}"
    if p.startswith(("shank", "bearing_6804", "tube_al_8x1", "rs03_mount_ring", "rs03_shroud")) or p == "RS03_MAIN":
        return f"shank_{side}"
    if p == "RS03_HORN" or p.startswith(("wheel_", "disc_rotor", "hub_disc")):
        return f"wheel_{side}"
    raise ValueError(n)


for c in comps:
    c["link"] = link_of(c)


def first(part_prefix, side):
    for c in comps:
        if c["part"].startswith(part_prefix) and ((c["z_asm"] > 0) == (side == "L")):
            return c
    raise KeyError(part_prefix)


# ---------------------------------------------------------------- 由目前 SolidWorks 姿勢求連桿座標系
frames = {"base_link": (np.eye(3), np.zeros(3))}
joint_now = {}
geo = {}
for s in "LR":
    shank = first("shank", s)
    K = shank["t"].copy()                          # 小腿原點 = 膝軸
    W = first("RS03_MAIN", s)["t"].copy()          # 輪軸
    y_thigh = first("thigh", s)["t"][1]
    y_wheel = first("wheel_rim_406", s)["t"][1] + (1 if s == "L" else -1) * 0.0394
    qh = math.degrees(math.atan2(-K[0], -K[2]))
    qs = math.degrees(math.atan2(-(W[0] - K[0]), -(W[2] - K[2])))
    joint_now[f"hip_{s}"], joint_now[f"knee_{s}"] = qh, qs - qh
    frames[f"thigh_{s}"] = (Ry(qh), np.array([0.0, y_thigh, 0.0]))
    frames[f"shank_{s}"] = (Ry(qs), np.array([K[0], K[1], K[2]]))
    frames[f"wheel_{s}"] = (Ry(qs), np.array([W[0], y_wheel, W[2]]))
    geo[s] = dict(L_thigh=float(np.hypot(K[0], K[2])), L_shank=float(np.hypot(W[0] - K[0], W[2] - K[2])))

# 關節原點 (子座標系在父座標系中, q = 0 時)
def rel(parent, child):
    Rp, op = frames[parent]
    Rc, oc = frames[child]
    return Rp.T @ (oc - op), Rp.T @ Rc


joints = []
for s in "LR":
    jt = rel("base_link", f"thigh_{s}")
    # thigh 座標系 = base 繞 y 轉 qh → q=0 時旋轉為單位矩陣
    joints.append(dict(name=f"hip_{s}", parent="base_link", child=f"thigh_{s}", xyz=jt[0], type="revolute",
                       lim=HIP_LIM, act=RS04))
    xyz = frames[f"thigh_{s}"][0].T @ (frames[f"shank_{s}"][1] - frames[f"thigh_{s}"][1])
    joints.append(dict(name=f"knee_{s}", parent=f"thigh_{s}", child=f"shank_{s}", xyz=xyz, type="revolute",
                       lim=KNEE_LIM, act=RS04))
    xyz = frames[f"shank_{s}"][0].T @ (frames[f"wheel_{s}"][1] - frames[f"shank_{s}"][1])
    joints.append(dict(name=f"wheel_{s}", parent=f"shank_{s}", child=f"wheel_{s}", xyz=xyz, type="continuous",
                       lim=None, act=RS03))

# ---------------------------------------------------------------- 每個連桿的質量性質與 visual
links = {}
for name in frames:
    Rl, ol = frames[name]
    m_tot, mc, items = 0.0, np.zeros(3), []
    for c in comps:
        if c["link"] != name:
            continue
        p = parts[c["path"]]
        m = p["mass"]
        Rlc = Rl.T @ c["R"]
        tlc = Rl.T @ (c["t"] - ol)
        com = Rlc @ np.array(p["com"]) + tlc
        I = np.array(p["I"]).reshape(3, 3)
        items.append((m, com, Rlc @ I @ Rlc.T))
        m_tot += m
        mc += m * com
        c["Rl"], c["tl"] = Rlc, tlc
    com = mc / m_tot
    Itot = np.zeros((3, 3))
    for m, cc, Ic in items:
        d = cc - com
        Itot += Ic + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    links[name] = dict(mass=m_tot, com=com, I=Itot)

# 碰撞幾何 (簡化): 機身盒、腿圓柱、輪圓柱
COLL = {"base_link": [("box", (0.0, 0.0, 0.168), (0.24, 0.40, 0.508), None),    # 3030 直立箱 240x400x508, z -0.086..0.422 (頂板頂)
                      ("box", (0.0, 0.0, 0.447), (0.14, 0.02, 0.05), None)]}       # 頂部提把 120, z 0.422..0.472
for s in "LR":
    lt, ls = geo[s]["L_thigh"], geo[s]["L_shank"]
    COLL[f"thigh_{s}"] = [("cylinder", (0.0, 0.0, -lt / 2), (0.035, lt), None)]
    COLL[f"shank_{s}"] = [("cylinder", (0.0, 0.0, -ls / 2), (0.03, ls), None)]
    COLL[f"wheel_{s}"] = [("cylinder", (0.0, 0.0, 0.0), (0.254, 0.05), "wheel")]

# ---------------------------------------------------------------- URDF
def urdf_inertial(L):
    I = L["I"]
    return (f'    <inertial>\n      <origin xyz="{f(L["com"])}" rpy="0 0 0"/>\n'
            f'      <mass value="{L["mass"]:.5f}"/>\n'
            f'      <inertia ixx="{I[0,0]:.6e}" ixy="{I[0,1]:.6e}" ixz="{I[0,2]:.6e}" '
            f'iyy="{I[1,1]:.6e}" iyz="{I[1,2]:.6e}" izz="{I[2,2]:.6e}"/>\n    </inertial>\n')


def urdf_collision(kind, xyz, size, tag):
    rpy = "1.570796 0 0" if kind == "cylinder" and tag == "wheel" else "0 0 0"
    g = (f'<box size="{f(size)}"/>' if kind == "box" else f'<cylinder radius="{size[0]:.4f}" length="{size[1]:.4f}"/>')
    return f'    <collision>\n      <origin xyz="{f(xyz)}" rpy="{rpy}"/>\n      <geometry>{g}</geometry>\n    </collision>\n'


out = ['<?xml version="1.0"?>',
       '<!-- 由 urdf/tools/gen_robot.py 自動產生, 不要手改. 來源: cad/v1/biped_wheel_v1.SLDASM -->',
       '<!-- 膝關節: 實機膝 RS04 經平行四連桿驅動小腿絕對角 (hip+knee), 見 gen_robot.py 說明 -->',
       '<robot name="biped_wheel_v1">']
for name, L in links.items():
    out.append(f'  <link name="{name}">')
    out.append(urdf_inertial(L).rstrip("\n"))
    for c in comps:
        if c["link"] != name:
            continue
        r, p_, y = rpy_from_R(c["Rl"])
        out.append(f'    <visual>\n      <origin xyz="{f(c["tl"])}" rpy="{f((r, p_, y))}"/>\n'
                   f'      <geometry><mesh filename="meshes/{c["part"]}.stl" scale="0.001 0.001 0.001"/></geometry>\n    </visual>')
    for kind, xyz, size, tag in COLL[name]:
        out.append(urdf_collision(kind, xyz, size, tag).rstrip("\n"))
    out.append("  </link>")
for j in joints:
    out.append(f'  <joint name="{j["name"]}" type="{j["type"]}">')
    out.append(f'    <parent link="{j["parent"]}"/>\n    <child link="{j["child"]}"/>')
    out.append(f'    <origin xyz="{f(j["xyz"])}" rpy="0 0 0"/>\n    <axis xyz="0 1 0"/>')
    a = j["act"]
    if j["lim"]:
        out.append(f'    <limit lower="{math.radians(j["lim"][0]):.5f}" upper="{math.radians(j["lim"][1]):.5f}" '
                   f'effort="{a["peak"]}" velocity="{a["vel"]:.3f}"/>')
    else:
        out.append(f'    <limit effort="{a["peak"]}" velocity="{a["vel"]:.3f}"/>')
    out.append('    <dynamics damping="0.0" friction="0.0"/>')
    out.append("  </joint>")
out.append("</robot>")
open(os.path.join(ROOT, "biped_wheel_v1.urdf"), "w", encoding="utf-8").write("\n".join(out) + "\n")

# ---------------------------------------------------------------- MJCF
os.makedirs(MJ_DIR, exist_ok=True)
mesh_rel = os.path.relpath(os.path.join(ROOT, "meshes"), MJ_DIR).replace("\\", "/")
used_parts = sorted({c["part"] for c in comps})
children = {}
for j in joints:
    children.setdefault(j["parent"], []).append(j)


def mj_body(name, ind):
    L = links[name]
    sp = "  " * ind
    I = L["I"]
    s = [f'{sp}<inertial pos="{f(L["com"])}" mass="{L["mass"]:.5f}" '
         f'fullinertia="{I[0,0]:.6e} {I[1,1]:.6e} {I[2,2]:.6e} {I[0,1]:.6e} {I[0,2]:.6e} {I[1,2]:.6e}"/>']
    for c in comps:
        if c["link"] != name:
            continue
        q = quat_from_R(c["Rl"])
        s.append(f'{sp}<geom class="visual" mesh="{c["part"]}" pos="{f(c["tl"])}" quat="{f(q)}"/>')
    for kind, xyz, size, tag in COLL[name]:
        if kind == "box":
            s.append(f'{sp}<geom class="collision" type="box" pos="{f(xyz)}" size="{f(np.array(size) / 2)}"/>')
        elif tag == "wheel":
            s.append(f'{sp}<geom class="wheel" type="cylinder" pos="{f(xyz)}" euler="90 0 0" size="{size[0]} {size[1] / 2}"/>')
        else:
            s.append(f'{sp}<geom class="collision" type="cylinder" pos="{f(xyz)}" size="{size[0]} {size[1] / 2}"/>')
    if name == "base_link":
        s.append(f'{sp}<site name="imu" pos="0.067 0 0.256" size="0.01"/>')   # env_imu 位置 (中層板上, 組合件 (-67, 250..262, 0) → URDF 前方 +0.067)
    for j in children.get(name, []):
        s.append(f'{sp}<body name="{j["child"]}" pos="{f(j["xyz"])}">')
        if j["type"] == "revolute":
            lo, hi = j["lim"]
            s.append(f'{sp}  <joint name="{j["name"]}" class="{j["name"].split("_")[0]}" range="{lo:.3f} {hi:.3f}"/>')
        else:
            s.append(f'{sp}  <joint name="{j["name"]}" class="wheel"/>')
        s += mj_body(j["child"], ind + 1)
        s.append(f"{sp}</body>")
    return s


qh, qk = math.radians(STAND["hip"]), math.radians(STAND["knee"])
mj = f'''<!-- 由 urdf/tools/gen_robot.py 自動產生, 不要手改 -->
<mujoco model="biped_wheel_v1">
  <compiler angle="degree" meshdir="{mesh_rel}" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast"/>
  <default>
    <joint axis="0 1 0" damping="0.1" frictionloss="0.2"/>
    <default class="hip"><joint armature="{RS04["armature"]}"/></default>
    <default class="knee"><joint armature="{RS04["armature"]}"/></default>
    <default class="wheel"><joint armature="{RS03["armature"]}" damping="0.02" frictionloss="0.05"/>
      <geom friction="1.0 0.02 0.002" condim="4" rgba="0.15 0.15 0.15 0.0" group="3"/></default>
    <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="2" rgba="0.7 0.72 0.75 1"/></default>
    <default class="collision"><geom group="3" rgba="0.8 0.2 0.2 0.3"/></default>
  </default>
  <asset>
{chr(10).join(f'    <mesh name="{p}" file="{p}.stl" scale="0.001 0.001 0.001"/>' for p in used_parts)}
  </asset>
  <worldbody>
    <body name="base_link" pos="0 0 {STAND["hip_height"]}">
      <freejoint name="root"/>
{chr(10).join(mj_body("base_link", 3))}
    </body>
  </worldbody>
  <contact>
    <exclude body1="base_link" body2="shank_L"/><exclude body1="base_link" body2="shank_R"/>
    <exclude body1="thigh_L" body2="wheel_L"/><exclude body1="thigh_R" body2="wheel_R"/>
  </contact>
  <tendon>
    <!-- 膝 RS04 驅動小腿絕對角 = hip + knee (平行四連桿) -->
    <fixed name="knee_motor_L"><joint joint="hip_L" coef="1"/><joint joint="knee_L" coef="1"/></fixed>
    <fixed name="knee_motor_R"><joint joint="hip_R" coef="1"/><joint joint="knee_R" coef="1"/></fixed>
  </tendon>
  <actuator>
    <motor name="hip_L"   joint="hip_L"   ctrlrange="-{RS04["peak"]} {RS04["peak"]}"/>
    <motor name="knee_L"  tendon="knee_motor_L" ctrlrange="-{RS04["peak"]} {RS04["peak"]}"/>
    <motor name="wheel_L" joint="wheel_L" ctrlrange="-{RS03["peak"]} {RS03["peak"]}"/>
    <motor name="hip_R"   joint="hip_R"   ctrlrange="-{RS04["peak"]} {RS04["peak"]}"/>
    <motor name="knee_R"  tendon="knee_motor_R" ctrlrange="-{RS04["peak"]} {RS04["peak"]}"/>
    <motor name="wheel_R" joint="wheel_R" ctrlrange="-{RS03["peak"]} {RS03["peak"]}"/>
  </actuator>
  <sensor>
    <framequat name="imu_quat" objtype="site" objname="imu"/>
    <gyro name="imu_gyro" site="imu"/>
    <accelerometer name="imu_acc" site="imu"/>
  </sensor>
  <keyframe>
    <!-- 標準站姿 d=334 mm: 輪在髖正下方, 機身水平 (尚未平衡, 給控制器/訓練當初始) -->
    <key name="stand" qpos="0 0 {STAND["hip_height"]} 1 0 0 0  {qh:.5f} {qk:.5f} 0  {qh:.5f} {qk:.5f} 0"/>
  </keyframe>
</mujoco>
'''
open(os.path.join(MJ_DIR, "biped_wheel_v1.xml"), "w", encoding="utf-8").write(mj)

scene = f'''<mujoco model="biped_wheel_v1 scene">
  <include file="biped_wheel_v1.xml"/>
  <visual><headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3"/><global azimuth="135" elevation="-15"/></visual>
  <asset>
    <texture type="2d" name="grid" builtin="checker" rgb1="0.25 0.28 0.32" rgb2="0.32 0.35 0.4" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.1"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <geom name="floor" type="plane" size="0 0 0.05" material="grid" friction="1.0 0.02 0.002"/>
  </worldbody>
</mujoco>
'''
open(os.path.join(MJ_DIR, "scene.xml"), "w", encoding="utf-8").write(scene)

# ---------------------------------------------------------------- 摘要
summary = {"links": {k: {"mass_kg": round(v["mass"], 4), "com_m": [round(x, 4) for x in v["com"]]} for k, v in links.items()},
           "total_mass_kg": round(sum(v["mass"] for v in links.values()), 3),
           "joint_angles_in_cad_pose_deg": {k: round(v, 2) for k, v in joint_now.items()},
           "leg_lengths_m": geo, "stand_keyframe_deg": STAND}
json.dump(summary, open(os.path.join(ROOT, "robot_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(summary, ensure_ascii=False, indent=1))
