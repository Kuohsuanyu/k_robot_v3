"""停靠底座 (概念, build123d 快速設計) — 確認後再到 SolidWorks 做正式參數模型。

座標: 機器人 URDF 方向, x 前 / y 左 / z 上, 原點 = 地面、底座中心 (= 機器人髖軸正下方)。
材料: 3030 L300 x4 (不切) — 左右各一組倒 T (底腳橫桿沿 x + 立柱), 頂部 6061 6 mm 座板連成門型。
用法: 機器人站著 (底板離地 502) 直接騎過底座 → 蹲到 d≈170 底板貼座板 → 再收到 d=150 輪子離地 ~20 mm 完全坐上;
      起身 = 伸腿, 輪子著地後繼續伸, d>171 離開座板, LQR 接手後開走。
"""
import math
import os
import sys

from build123d import Align, Axis, Box, Color, Compound, Cylinder, Pos, Rot, fillet

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import kin  # noqa: E402
import params as P  # noqa: E402

# ---------------------------------------------------------------- 底座參數
EX = 30.0                 # 3030
EX_L = 300.0              # 現成 L300, 不切
RUBBER_T = 3.0            # 底腳橫桿下的防滑膠墊 (黏貼式)
POST_Y = 120.0            # 左右立柱中心
PLATE_X, PLATE_Y, PLATE_T = 270.0, 424.0, 6.0   # 加寬到箱外 (導軌要在箱子兩側)
# 對位: 機器人蹲坐在停靠位置後方 ~40 mm → 輪子往前推, 箱子底邊沿左右導軌滑到前擋板 = 完整停靠位置
GUIDE_GAP = 2.0           # 導軌內面距箱側板 (每邊), 左右總間隙 4 mm
GUIDE_T, GUIDE_H = 8.0, 12.0          # 6061 薄導軌 8x12 (只擋箱子底邊; 再高會碰到大腿/膝支架支柱), 底面 3xM4 攻牙
GUIDE_X0, GUIDE_X1 = -95.0, 120.5     # 直段範圍 (後 → 前擋板)
LEAD_L, LEAD_IN = 29.0, 6.0           # 後端導入斜面: 內面在 29 mm 內退 6 mm (外面保持直線, 不外擴 → 不靠近小腿)
STOP_T, STOP_H = 6.0, 25.0            # 前擋板
STOP_X = 120.5                        # 擋板內面 (箱前面 x=120, 留 0.5)
PAD_T = 0.0               # 座板上 TPU/橡膠墊 (選配, 預設不加, 高度由膠腳補)
BR = 28.0                 # 3030 角碼 28x28
BR_T = 4.0

Z_RAIL0 = RUBBER_T
Z_POST0 = Z_RAIL0 + EX
Z_PLATE0 = Z_POST0 + EX_L
Z_TOP = Z_PLATE0 + PLATE_T + PAD_T          # 座面高度

# ---------------------------------------------------------------- 機器人停靠姿態
BODY_BOT = 86.0           # 底板下表面 = 髖軸下 86
HIP_H_DOCK = Z_TOP + BODY_BOT
D_DOCK = HIP_H_DOCK - P.TIRE_R               # 底板剛好碰座板時的髖–輪距


def extrusion_3030(length, label):
    """簡化 3030: 方管外形 + 四面 8 mm 槽 + 中心孔 Ø6.8 (端面攻 M8)。沿 +Z。"""
    body = Box(EX, EX, length, align=(Align.CENTER, Align.CENTER, Align.MIN))
    for ang in (0, 90, 180, 270):
        slot = Rot(0, 0, ang) * Pos(EX / 2 - 3, 0, 0) * Box(6.2, 8.2, length + 2, align=(Align.CENTER, Align.CENTER, Align.MIN))
        body -= Pos(0, 0, -1) * slot
    body -= Pos(0, 0, -1) * Cylinder(3.4, length + 2, align=(Align.CENTER, Align.CENTER, Align.MIN))
    body.label = label
    return body


def bracket(label):
    """3030 角碼 28x28x28 (L 形, 厚 4)。原點在角落外側, 一腳沿 +X, 一腳沿 -Z, 寬沿 Y 置中。"""
    h = Box(BR, BR, BR_T, align=(Align.MIN, Align.CENTER, Align.MAX))
    v = Box(BR_T, BR, BR, align=(Align.MIN, Align.CENTER, Align.MAX))
    b = h + v
    b.label = label
    return b


def saddle_plate():
    p = Box(PLATE_X, PLATE_Y, PLATE_T, align=(Align.CENTER, Align.CENTER, Align.MIN))
    p = fillet(p.edges().filter_by(Axis.Z), 10)
    for s in (-1, 1):
        p -= Pos(0, s * POST_Y, -1) * Cylinder(4.25, PLATE_T + 2, align=(Align.CENTER, Align.CENTER, Align.MIN))   # M8 沉頭鎖立柱端
        p -= Pos(0, s * (POST_Y - EX / 2 - 17), -1) * Cylinder(3.3, PLATE_T + 2, align=(Align.CENTER, Align.CENTER, Align.MIN))  # 角碼 M6
    p.label = "stand_saddle_plate_6061_t6"
    return Pos(0, 0, Z_PLATE0) * p


def guides_and_stop():
    """左右薄導軌 (後端內側導入斜面) + 前擋板, 由座板下方 M4 鎖上。與 SolidWorks stand_guide_L/R, stand_front_stop 同尺寸。"""
    from build123d import Plane, Polyline, extrude, make_face
    out = []
    yin = P.Y_SIDE + GUIDE_GAP
    for s, side in ((1, "L"), (-1, "R")):
        pts = [(GUIDE_X1, yin), (GUIDE_X0, yin), (GUIDE_X0 - LEAD_L, yin + LEAD_IN), (GUIDE_X0 - LEAD_L, yin + GUIDE_T),
               (GUIDE_X1, yin + GUIDE_T)]
        pts = [(x, s * y, Z_TOP) for x, y in pts]
        g = extrude(make_face(Polyline(*pts, close=True)), GUIDE_H, dir=(0, 0, 1))
        g.label = f"stand_guide_{side}"
        out.append(g)
    st = Pos(STOP_X, 0, Z_TOP) * Box(STOP_T, 2 * (yin + GUIDE_T), STOP_H, align=(Align.MIN, Align.CENTER, Align.MIN))
    st.label = "stand_front_stop"
    out.append(st)
    return out


def stand_parts():
    parts = []
    for s, side in ((1, "L"), (-1, "R")):
        rail = Pos(-EX_L / 2, s * POST_Y, Z_RAIL0 + EX / 2) * Rot(0, 90, 0) * extrusion_3030(EX_L, "")
        rail.label = f"stand_rail_{side}_3030_L300"
        post = Pos(0, s * POST_Y, Z_POST0) * extrusion_3030(EX_L, "")
        post.label = f"stand_post_{side}_3030_L300"
        parts += [rail, post]
        # 底部角碼: 立柱前後面 → 橫桿頂面 (前後抗傾)
        for sx, nm in ((1, "front"), (-1, "back")):
            b = Pos(sx * EX / 2, s * POST_Y, Z_POST0) * Rot(0, 0, 0 if sx > 0 else 180) * Rot(180, 0, 0) * bracket("")
            b.label = f"stand_bracket_bottom_{side}_{nm}"
            parts.append(b)
        # 頂部角碼: 立柱內側面 → 座板下面 (左右門型剛性)
        t = Pos(0, s * (POST_Y - EX / 2), Z_PLATE0) * Rot(0, 0, -90 if s > 0 else 90) * bracket("")
        t.label = f"stand_bracket_top_{side}"
        parts.append(t)
        for fx in (-1, 1):
            f = Pos(fx * (EX_L / 2 - 20), s * POST_Y, 0) * Cylinder(10, RUBBER_T, align=(Align.CENTER, Align.CENTER, Align.MIN))
            f.label = f"stand_rubber_foot_{side}_{'f' if fx > 0 else 'b'}"
            parts.append(f)
    parts.append(saddle_plate())
    parts += guides_and_stop()
    return parts


def robot_envelope(d, label_suffix, dx=0.0):
    """機器人簡化外形 (機身箱 + 腿 + 輪), 輪在髖正下方, 髖高 = 輪半徑 + d; dx = 前後位移。"""
    return [_shift(p, dx) for p in _robot_envelope(d, label_suffix)]


def _shift(p, dx):
    lb = p.label
    q = Pos(dx, 0, 0) * p
    q.label = lb
    return q


def _robot_envelope(d, label_suffix):
    s = kin.solve(d=d)
    hip_z = s["hip_h"]
    out = []
    box = Box(P.BODY_D, P.BODY_W, 505.0, align=(Align.CENTER, Align.CENTER, Align.MIN))
    box = Pos(0, 0, hip_z - BODY_BOT) * box
    box.label = f"robot_body_box_{label_suffix}"
    out.append(box)
    for sy, side in ((1, "L"), (-1, "R")):
        hip = (0.0, hip_z)
        K = (s["K"][0], hip_z + s["K"][1])
        W = (s["W"][0], hip_z + s["W"][1])

        def link(a, b, y0, y1, w, nm):
            ln = math.hypot(b[0] - a[0], b[1] - a[1])
            ang = math.degrees(math.atan2(b[0] - a[0], b[1] - a[1]))
            yc = sy * (P.Y_SIDE + (y0 + y1) / 2)
            l = Pos(a[0], yc, a[1]) * Rot(0, ang, 0) * Box(w, y1 - y0, ln, align=(Align.CENTER, Align.CENTER, Align.MIN))
            l.label = f"robot_{nm}_{side}_{label_suffix}"
            return l
        out.append(link(hip, K, P.Y_THIGH_IN, P.Y_THIGH_OUT, 52, "thigh"))
        out.append(link(K, W, P.Y_SHANK_IN, P.Y_SHANK_OUT, 52, "shank"))
        km = Pos(0, sy * (P.Y_SIDE + (P.Y_KNEE_OUT + 95.2) / 2), hip_z) * Rot(90, 0, 0) * Cylinder(60, 95.2 - P.Y_KNEE_OUT)
        km.label = f"robot_knee_motor_{side}_{label_suffix}"
        rs03 = Pos(W[0], sy * (P.Y_SIDE + (P.Y_SHANK_OUT + 111.1) / 2), W[1]) * Rot(90, 0, 0) * Cylinder(52, 111.1 - P.Y_SHANK_OUT)
        rs03.label = f"robot_wheel_motor_{side}_{label_suffix}"
        wh = Pos(W[0], sy * (P.Y_SIDE + P.Y_WHEEL), W[1]) * Rot(90, 0, 0) * Cylinder(P.TIRE_R, P.TIRE_W)
        wh = wh - (Pos(W[0], sy * (P.Y_SIDE + P.Y_WHEEL), W[1]) * Rot(90, 0, 0) * Cylinder(P.TIRE_R - 40, P.TIRE_W + 2))
        wh.label = f"robot_wheel_{side}_{label_suffix}"
        out += [km, rs03, wh]
        boss = Pos(0, sy * (P.Y_SIDE + (P.Y_THIGH_IN + P.Y_THIGH_OUT) / 2), hip_z) * Rot(90, 0, 0) * Cylinder(P.THIGH_R_HIP, P.THIGH_T)
        boss.label = f"robot_thigh_hip_boss_{side}_{label_suffix}"
        out.append(boss)
        for i, a in enumerate(P.YOKE_SO_A):     # 膝馬達支架支柱 (側板 → 支架, 長 82)
            so = Pos(P.YOKE_SO_R * math.cos(math.radians(a)), sy * (P.Y_SIDE + 41), hip_z + P.YOKE_SO_R * math.sin(math.radians(a)))                 * Rot(90, 0, 0) * Cylinder(P.YOKE_SO_D / 2, 82)
            so.label = f"robot_yoke_standoff{i}_{side}_{label_suffix}"
            out.append(so)
    return out


def gen_step():
    stand = stand_parts()
    for p in stand:
        p.color = Color(0.75, 0.75, 0.78)
    robot = robot_envelope(D_DOCK, "docked")
    for p in robot:
        p.color = Color(0.35, 0.45, 0.65)
    return Compound(children=[Compound(children=stand, label="dock_stand"),
                              Compound(children=robot, label=f"robot_envelope_docked_d{D_DOCK:.0f}")],
                    label="dock_stand_with_robot")


def export_stl(folder):
    """每個底座零件輸出 STL (mm, 機器人 URDF 方向, 原點=地面中心), 給 MuJoCo 場景 / Blender 算圖。"""
    from build123d import export_stl as _ex
    os.makedirs(folder, exist_ok=True)
    names = []
    for p in stand_parts():
        fn = os.path.join(folder, p.label + ".stl")
        _ex(p, fn, tolerance=0.05, angular_tolerance=0.2)
        names.append(p.label)
    return names


if __name__ == "__main__":
    print(f"座面高 {Z_TOP:.0f} mm, 停靠接觸時髖高 {HIP_H_DOCK:.0f} mm, d = {D_DOCK:.0f} mm")
