# 零件 → 剛體（質量／重心／慣量／外觀網格）→ MJCF（無手臂、有手臂）＋URDF＋robot_summary.json。（MuJoCo 環境） 執行
import os, sys, json, math
import numpy as np, trimesh, fast_simplification
sys.stdout.reconfigure(encoding="utf-8")
H = os.path.dirname(os.path.abspath(__file__)); K = os.environ.get("K1_CAD", "."); MD = os.path.join(H, "meshes"); os.makedirs(MD, exist_ok=True)
R = json.load(open(os.path.join(H, "parts", "parts.json"), encoding="utf-8"))
P = json.load(open(os.path.join(K, "電控配置_20261223", "place_elec.json"), encoding="utf-8")); S = json.load(open(os.path.join(K, "電控配置_20261223", "screws_elec.json"), encoding="utf-8"))
import glob
for _f in [f for f, r in R.items() if r is None]:      # 沒有 STEP 的接口件：用動畫輸出的 STL
    g = glob.glob(os.path.join(K, "單臂版", "動畫", "mesh", _f + "~*.stl"))
    if not g: continue
    m_ = trimesh.load(g[0]); h_ = m_.convex_hull; np.savez_compressed(os.path.join(H, "parts", _f + ".npz"), v=m_.vertices.astype(np.float32), f=m_.faces.astype(np.int32))
    R[_f] = dict(vol=float(h_.volume), com=h_.center_mass.tolist(), I=(h_.moment_inertia).tolist(), tris=len(m_.faces))
HIP0, KNEE0 = math.radians(30), math.radians(-60); LEG = 0.320; YT, YS, YW = 0.1260, 0.1808, 0.2764; RW = 0.254; WW = 0.024      # WW＝胎面接地寬（圓胎，輪胎斷面約 48 mm）
C2R = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], float)          # CAD(前−X 上+Y 左+Z) → 機器人(x 前 y 左 z 上)
Ry = lambda a: np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])

# ---- 已知質量 (kg)；來源：RobStride 規格、使用者（電池 4 kg）、單車輪組估計。其餘用密度
FIX = {"v7_ENV_battery_90x100x300_b": 4.0, "v7_wheel_406_HA": 1.6, "EL_jetson_nano_devkit_waveshare": .25, "ENV_AGM610_49x42x13_未確認": .02, "ball_RS03": .88, "ball_RS02": .405, "ball_cam_示意": .38,
       "v7_IO_estop_22mm": .08, "v7_IO_switch3_22mm": .06, "v7_IO_meter_BC6T": .04, "v7_IO_antenna_SMA": .02, "v7_IO_AC_inlet_C14": .04, "v7_IO_aviation_M20_2P": .05}
MOT = {"v7_RS04": 1.42, "v7_RS03": .88}
CABLE = 0.6      # 線材、分電板、接頭（估計，放箱內）
STEEL = ("SCR_", "NUT_", "WSH_", "PIN_", "v7_08", "v7_12", "v7_13", "v7_16", "v7_17", "v7_18", "v7_STD_6005", "HA_ref")
def rho(f):
    if f.startswith(STEEL): return 7.85e-6
    if f.startswith("v7_STD_bush"): return 8.0e-6
    if "PA6CF" in f or "PETG" in f or f.startswith(("v7_IO", "v7_20")): return 1.17e-6
    return 2.70e-6                                                 # 6061
def mass(f):
    if f in FIX: return FIX[f]
    for k, m in MOT.items():
        if f.startswith(k): return m * R[f]["vol"] / (R[k + "_MAIN"]["vol"] + R[k + "_HORN"]["vol"])
    return R[f]["vol"] * rho(f)
COL = dict(white=(.93, .94, .95), graphite=(.16, .17, .19), accent=(1., .45, .08), alu=(.74, .77, .81), motor=(.10, .10, .11), steel=(.45, .47, .5), rubber=(.06, .06, .06), green=(.10, .36, .22), tube=(.09, .09, .1))
def color(f):
    if "K1_box" in f: return "white"
    if f.startswith(("v7_RS", "ball_RS")): return "motor"
    if "wheel_406" in f: return "rubber"
    if f.startswith(("v7_01", "v7_09", "v7_11", "v7_26", "EL_0", "ball_seat", "A2_12", "A2_13", "A2_14")): return "accent"
    if "tube" in f: return "tube"
    if "jetson" in f: return "green"
    if f.startswith(STEEL): return "steel"
    if "PA6CF" in f or f.startswith(("v7_IO", "v7_20", "v7_ENV", "ball_cam")): return "graphite"
    return "alu"

ARM_K = ("J1", "相機架", "轉座", "J2", "肩座", "J3", "上臂", "肘", "J4", "前臂", "腕", "J5", "末端")
THIGH_F = ("v7_01", "v7_02", "v7_05", "v7_08", "v7_09", "v7_10", "v7_11", "v7_12", "v7_16", "v7_18", "v7_STD_bush"); SHANK_F = ("v7_06", "v7_13", "v7_17", "v7_STD_6005", "v7_23", "v7_24")
def body_part(e):
    f, g, z = e["file"], e["grp"], abs(e["t"][2]); s = "L" if (g.endswith("_L")) else "R" if g.endswith("_R") else ""
    if g in ("傳接球臂", "手臂v2"): return "arm"
    if not s or g.startswith("髖座"): return "base"
    if g.startswith("馬達"):
        if "RS03" in f: return ("shank_" if "MAIN" in f else "wheel_") + s
        return "base" if ("MAIN" in f and z < 100) else "thigh_" + s
    if g.startswith("輪"): return "wheel_" + s
    if "square_tube" in f: return ("thigh_" if e["t"][1] > -300 else "shank_") + s
    if f.startswith(THIGH_F): return "thigh_" + s
    assert f.startswith(SHANK_F), f
    return "shank_" + s
def body_screw(e):
    g = e["grp"]; s = "L" if e["T"][2][3] > 0 else "R"
    if g.startswith("輪轂"): return "wheel_" + s
    if g.startswith(ARM_K): return "arm"
    if g.startswith(("07", "小腿管", "銷 B")): return "shank_" + s
    if g.startswith(("轉盤", "馬達罩", "膝軸", "大腿管", "曲柄", "銷 A")): return "thigh_" + s
    return "base"

def frame(b):      # 剛體座標在 CAD 姿勢下的（旋轉, 原點）
    if b in ("base", "arm"): return np.eye(3), np.zeros(3)
    k, s = b.split("_"); sg = 1 if s == "L" else -1; kn = Ry(HIP0) @ np.array([0, 0, -LEG]); wh = kn + Ry(HIP0 + KNEE0) @ np.array([0, 0, -LEG])
    if k == "thigh": return Ry(HIP0), np.array([0, sg * YT, 0])
    if k == "shank": return Ry(HIP0 + KNEE0), kn + [0, sg * YS, 0]
    return Ry(HIP0 + KNEE0), wh + [0, sg * YW, 0]
BD = ["base", "thigh_L", "shank_L", "wheel_L", "thigh_R", "shank_R", "wheel_R", "arm"]
acc = {b: [] for b in BD}; vis = {b: {} for b in BD}; miss = []
def add(b, f, M):      # M: CAD 4×4 (mm)
    if R.get(f) is None: miss.append(f); return
    Rf, o = frame(b); A = Rf.T @ C2R @ M[:3, :3]; t = Rf.T @ (C2R @ M[:3, 3] / 1000 - o); m = mass(f); r = R[f]
    c = A @ (np.array(r["com"]) / 1000) + t; I = A @ (np.array(r["I"]) * (m / r["vol"]) * 1e-6) @ A.T; acc[b].append((m, c, I, f))
    p = os.path.join(H, "parts", f + ".npz")
    if r["tris"]: q = np.load(p); vis[b].setdefault(color(f), []).append((q["v"] @ A.T / 1000 + t, q["f"], f))
for e in P:
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = e["ex"], e["ey"], e["ez"], e["t"]; add(body_part(e), e["file"], M)
for e in S: add(body_screw(e), e["file"], np.array(e["T"]))
acc["base"].append((CABLE, np.array([0, 0, .20]), np.eye(3) * CABLE * .1 ** 2 / 6, "線材估計"))
print("沒有模型的件：", sorted(set(miss)))
def lump(L):
    m = sum(q[0] for q in L); c = sum(q[0] * q[1] for q in L) / m; I = np.zeros((3, 3))
    for a, p, i, _ in L: d = p - c; I += i + a * (d @ d * np.eye(3) - np.outer(d, d))
    return m, c, (I + I.T) / 2
IN = {b: lump(acc[b]) for b in BD}; INA = lump(acc["base"] + acc["arm"])

# ---- 外觀網格：每剛體每顏色一個 STL
MESH = {b: [] for b in BD}
for b in BD:
    for c, L in vis[b].items():
        vs, fs, n = [], [], 0
        for v, f, nm in L:
            w_ = trimesh.Trimesh(v, f, process=False); w_.merge_vertices(digits_vertex=6); v, f = np.asarray(w_.vertices), np.asarray(w_.faces)
            if len(f) > 12000: v, f = fast_simplification.simplify(np.asarray(v, np.float32), f, target_count=12000, agg=3)
            vs.append(v); fs.append(f + n); n += len(v)
        v, f = np.vstack(vs), np.vstack(fs); f = f[np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) > 1e-12]; nm = "%s_%s" % (b, c)
        trimesh.Trimesh(v, f, process=False).export(os.path.join(MD, nm + ".stl")); MESH[b].append((nm, c, len(f)))
bb = lambda b, cs: np.array([np.vstack([v for c in cs for v, _, _ in vis[b].get(c, [])]).min(0), np.vstack([v for c in cs for v, _, _ in vis[b].get(c, [])]).max(0)])
bx = bb("base", ["white"]); print("箱體範圍 (m)：", bx.round(3).tolist()); allb = bb("base", list(vis["base"])); print("機身全部：", allb.round(3).tolist())

# ---- 站姿：輪在髖正下方，重心在輪軸上方由控制器處理
STAND_D = 0.44      # 髖到輪軸垂直距離；比舊版 0.334 高一點以降低膝扭力，保留 ±0.12 行程
hip = math.acos(STAND_D / 2 / LEG); knee = -2 * hip
LIM = dict(hip=(5, 100), knee=(-140, -38)); EFF = dict(hip=96., knee=96., wheel=48.); ARMT = dict(hip=.04, knee=.04, wheel=.02)
# 曲柄組（曲柄、墊塊、輸出盤）隨膝角轉動：慣量加到膝馬達反射慣量
Jc = sum(i[1, 1] + m * (p[0] ** 2 + p[2] ** 2) for m, p, i, f in acc["thigh_L"] if f in ("v7_09_crank", "v7_10_crank_spacer") or (f == "v7_RS04_HORN" and p[1] > .0)); ARMT["knee"] += Jc; print("曲柄組慣量 %.5f kg·m²" % Jc)
F = lambda a: " ".join("%.6g" % x for x in np.ravel(a))
def inertial(q): m, c, I = q; return '<inertial pos="%s" mass="%.5f" fullinertia="%s"/>' % (F(c), m, F([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]))
def geoms(b): return "\n".join('<geom class="visual" mesh="%s" rgba="%s 1"/>' % (n, F(COL[c])) for n, c, _ in MESH[b])
HX, HZ0, HZ1, HY = max(abs(bx[0][0]), abs(bx[1][0])), bx[0][2], bx[1][2] + .004, bx[1][1]
def mjcf(arm):
    bs = ["base"] + (["arm"] if arm else []); used = [b for b in BD if b != "arm" or arm]; o = []
    o.append('<!-- 由 step2_build.py 自動產生（來源 place_elec.json, 2026-12-23 版 CAD），不要手改 -->\n<mujoco model="k1_v7%s">\n<compiler angle="radian" meshdir="meshes" autolimits="true"/>\n<option timestep="0.0025" integrator="implicitfast" cone="elliptic" impratio="10"/>' % ("_arm" if arm else ""))
    o.append('<default><joint axis="0 1 0" damping="0.1" frictionloss="0.2"/><geom solref="0.01 1"/><default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="2" mass="0"/></default><default class="col"><geom group="3" rgba="0.8 0.2 0.2 0.3" contype="1" conaffinity="2" friction="0.6 0.005 0.0001"/></default><default class="tire"><geom group="3" rgba="0.2 0.2 0.8 0.3" contype="1" conaffinity="2" condim="4" friction="0.9 0.01 0.001" solref="0.012 0.8"/></default></default>\n<asset>')
    o += ['<mesh name="%s" file="%s.stl"/>' % (n, n) for b in used for n, _, _ in MESH[b]]
    o.append('</asset>\n<worldbody>\n<body name="base_link" pos="0 0 %.5f"><freejoint name="root"/>%s' % (STAND_D + RW, inertial(INA if arm else IN["base"])))
    o += [geoms(b) for b in bs]
    o.append('<geom name="col_box" class="col" type="box" pos="%s" size="%s"/>' % (F([(bx[0][0] + bx[1][0]) / 2, 0, (HZ0 + HZ1) / 2]), F([(bx[1][0] - bx[0][0]) / 2, HY, (HZ1 - HZ0) / 2])))
    o.append('<geom name="col_hip" class="col" type="cylinder" fromto="0 -0.095 0 0 0.095 0" size="0.066"/>')
    if arm: a = bb("arm", list(vis["arm"])); o.append('<geom name="col_arm" class="col" type="box" pos="%s" size="%s"/>' % (F(a.mean(0)), F((a[1] - a[0]) / 2)))
    o.append('<site name="imu" pos="0 -0.037 0.205" size="0.01"/><site name="lidar" pos="%s" size="0.02" rgba="0 1 0 1"/>' % F([.09, 0, HZ1 + .06]))
    for s, g in (("L", 1), ("R", -1)):
        j = lambda k, l, a, fr: '<joint name="%s_%s" range="%s" armature="%.5f" frictionloss="%s"/>' % (k, s, F(np.radians(l)), a, fr)
        o.append('<body name="thigh_%s" pos="0 %.5f 0">%s%s\n%s' % (s, g * YT, j("hip", LIM["hip"], ARMT["hip"], .2), inertial(IN["thigh_" + s]), geoms("thigh_" + s)))
        o.append('<geom name="col_km_%s" class="col" type="cylinder" fromto="0 %.4f 0 0 %.4f 0" size="0.066"/><geom name="col_th_%s" class="col" type="capsule" fromto="0 0 -0.07 0 0 -0.30" size="0.027"/>' % (s, -g * .025, g * .045, s))
        o.append('<body name="shank_%s" pos="0 %.5f %.5f">%s%s\n%s' % (s, g * (YS - YT), -LEG, j("knee", LIM["knee"], ARMT["knee"], .2), inertial(IN["shank_" + s]), geoms("shank_" + s)))
        o.append('<geom name="col_sh_%s" class="col" type="capsule" fromto="0 0 -0.02 0 0 -0.25" size="0.027"/>' % s)
        o.append('<body name="wheel_%s" pos="0 %.5f %.5f"><joint name="wheel_%s" armature="%.3f" damping="0.02" frictionloss="0.1"/>%s\n%s' % (s, g * (YW - YS), -LEG, s, ARMT["wheel"], inertial(IN["wheel_" + s]), geoms("wheel_" + s)))
        o.append('<geom name="tire_%s" class="tire" type="cylinder" quat="0.70710678 0.70710678 0 0" size="%.4f %.4f"/></body></body></body>' % (s, RW, WW / 2))
    o.append('</body>\n</worldbody>\n<actuator>'); o += ['<motor name="%s_%s" joint="%s_%s" ctrlrange="%g %g"/>' % (k, s, k, s, -EFF[k], EFF[k]) for s in "LR" for k in ("hip", "knee", "wheel")]
    o.append('</actuator>\n<sensor><framequat name="quat" objtype="site" objname="imu"/><gyro name="gyro" site="imu"/><accelerometer name="acc" site="imu"/><velocimeter name="vel" site="imu"/></sensor>')
    o.append('<keyframe><key name="stand" qpos="0 0 %.5f 1 0 0 0 %s"/></keyframe>\n</mujoco>' % (STAND_D + RW, F([hip, knee, 0] * 2))); return "\n".join(o)
for arm in (0, 1): open(os.path.join(H, "k1_v7%s.xml" % ("_arm" if arm else "")), "w", encoding="utf-8").write(mjcf(arm))

def urdf():
    o = ['<?xml version="1.0"?>\n<robot name="k1_v7">']; par = {"thigh": "base_link", "shank": "thigh", "wheel": "shank"}
    def link(n, b, col):
        m, c, I = IN[b]; o.append('<link name="%s"><inertial><origin xyz="%s"/><mass value="%.5f"/><inertia ixx="%.6g" iyy="%.6g" izz="%.6g" ixy="%.6g" ixz="%.6g" iyz="%.6g"/></inertial>' % (n, F(c), m, I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]))
        o.extend('<visual><geometry><mesh filename="meshes/%s.stl"/></geometry><material name="%s"><color rgba="%s 1"/></material></visual>' % (x, c_, F(COL[c_])) for x, c_, _ in MESH[b]); o.append(col + "</link>")
    link("base_link", "base", '<collision><origin xyz="%s"/><geometry><box size="%s"/></geometry></collision>' % (F([(bx[0][0] + bx[1][0]) / 2, 0, (HZ0 + HZ1) / 2]), F([bx[1][0] - bx[0][0], 2 * HY, HZ1 - HZ0])))
    for s, g in (("L", 1), ("R", -1)):
        link("thigh_" + s, "thigh_" + s, '<collision><origin xyz="0 0 -0.185"/><geometry><cylinder radius="0.027" length="0.23"/></geometry></collision>'); link("shank_" + s, "shank_" + s, '<collision><origin xyz="0 0 -0.135"/><geometry><cylinder radius="0.027" length="0.23"/></geometry></collision>')
        link("wheel_" + s, "wheel_" + s, '<collision><origin rpy="1.5707963 0 0"/><geometry><cylinder radius="%.4f" length="%.4f"/></geometry></collision>' % (RW, WW))
        for k, y, z in (("hip", YT, 0), ("knee", YS - YT, -LEG), ("wheel", YW - YS, -LEG)):
            ch = {"hip": "thigh", "knee": "shank", "wheel": "wheel"}[k]; pa = par[ch]; pa = pa if pa == "base_link" else pa + "_" + s; w = {"hip": 20.9, "knee": 20.9, "wheel": 20.4}[k]; l = LIM.get(k)
            o.append('<joint name="%s_%s" type="%s"><parent link="%s"/><child link="%s_%s"/><origin xyz="0 %.5f %.5f"/><axis xyz="0 1 0"/><limit %seffort="%g" velocity="%g"/></joint>' % (k, s, "revolute" if l else "continuous", pa, ch, s, g * y, z, 'lower="%.5f" upper="%.5f" ' % tuple(np.radians(l)) if l else "", EFF[k], w))
    o.append("</robot>"); return "\n".join(o)
open(os.path.join(H, "k1_v7.urdf"), "w", encoding="utf-8").write(urdf())
top = lambda b: sorted(((round(sum(q[0] for q in acc[b] if q[3] == n), 3), n) for n in {q[3] for q in acc[b]}), reverse=True)[:9]
J = dict(total_no_arm=sum(IN[b][0] for b in BD if b != "arm"), arm=IN["arm"][0], bodies={b: dict(mass=IN[b][0], com=IN[b][1].tolist(), I=IN[b][2].tolist()) for b in BD}, stand=dict(d=STAND_D, hip=hip, knee=knee, base_z=STAND_D + RW), limits_deg=LIM, effort=EFF, armature=ARMT, geom=dict(leg=LEG, y=[YT, YS, YW], rw=RW, ww=WW, box=[bx.tolist(), HZ0, HZ1]))
json.dump(J, open(os.path.join(H, "robot_summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
for b in BD: print("%-8s %.3f kg 重心 %s 慣量 %s 面 %d" % (b, IN[b][0], IN[b][1].round(4), np.diag(IN[b][2]).round(5), sum(n for *_, n in MESH[b])), top(b)[:6])
print("整機（無手臂）%.2f kg；有手臂 %.2f kg；站姿 髖 %.1f° 膝 %.1f°" % (J["total_no_arm"], J["total_no_arm"] + J["arm"], math.degrees(hip), math.degrees(knee)))
