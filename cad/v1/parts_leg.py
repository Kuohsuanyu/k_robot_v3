"""腿部零件 (左腿; 右腿用同一零件鏡像/翻面)。

全部在「腿平面局部座標」建模: X = 前, Y = 下, Z = 往外; 每個零件的 Z=0 = 它的內側面。
連桿在 0 度時指向 +Y (下), 關節在原點。

加工方式 (建議): 板件 6061-T6 / 7075-T6 CNC 或水刀 + CNC 精修軸承孔;
支柱/銷/膝軸 車床件。
"""

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from build123d import *
from params import *

CUT = 200.0


def cyl(r, x, y, z0, z1):
    return Pos(x, y, (z0 + z1) / 2) * Cylinder(r, z1 - z0)


def hull2(*circles):
    """circles: (x, y, r) → 2D 外形 (Face)"""
    sk = None
    for x, y, r in circles:
        c = Pos(x, y) * Circle(r)
        sk = c if sk is None else sk + c
    return make_hull(sk.edges())


def plate(face, t, z0=0.0):
    return Pos(0, 0, z0) * extrude(face, t)


def soften(part, r=1.0):
    """外露稜邊圓角: 只倒上下兩面的外輪廓 (孔不倒)。失敗就退回原件。"""
    try:
        zs = sorted(set(round(f.center().Z, 3) for f in part.faces().filter_by(Axis.Z)))
        edges = []
        for f in part.faces().filter_by(Axis.Z):
            if round(f.center().Z, 3) in (zs[0], zs[-1]):
                edges += f.outer_wire().edges()
        return fillet(edges, r)
    except Exception:
        return part


def slot(x0, y0, x1, y1, w, z0=-CUT, z1=CUT):
    """兩點之間的長圓孔 (減重/走線)"""
    import math
    L = math.hypot(x1 - x0, y1 - y0)
    ang = math.degrees(math.atan2(y1 - y0, x1 - x0))
    sk = Pos((x0 + x1) / 2, (y0 + y1) / 2) * Rot(0, 0, ang) * SlotCenterToCenter(L, w)
    return Pos(0, 0, z0) * extrude(sk, z1 - z0)


def single(part, label):
    if hasattr(part, "solids") and len(part.solids()) == 1:
        part = part.solids()[0]
    part.label = label
    return part


# ============================================================== 大腿 (髖 RS04 輸出 → 膝軸)
def make_thigh():
    """Z=0 = 大腿板內面 (y_rel 1.5)。凸台 Z -7.5..0 穿過機身側板孔, 端面鎖 RS04 輸出盤。"""
    t = THIGH_T
    body = plate(hull2((0, 0, THIGH_R_HIP), (0, L_THIGH, THIGH_R_KNEE)), t)
    body = soften(body, 1.5)
    boss_h = Y_THIGH_IN - Y_HIP_OUT           # 7.5
    body = body + cyl(THIGH_BOSS_D / 2, 0, 0, -boss_h, 0.01)
    cuts = []
    for a in RS04_OUT_SCREW_A:                # 9x M5 沉頭孔, 頭部沉入大腿外面
        x, y = polar(RS04_OUT_PCD / 2, a)
        cuts += [cyl(M5_CLR / 2, x, y, -CUT, CUT), cyl(M5_HEAD_D / 2 + 0.3, x, y, t - 5.5, CUT)]
    for a in RS04_OUT_PIN_A:                  # 3x D6 銷孔 (RS04 輸出銷凸出 3.5)
        x, y = polar(RS04_OUT_PIN_PCD / 2, a)
        cuts.append(cyl(3.05, x, y, -boss_h - 1, -boss_h + 4.5))
    cuts.append(cyl(10.0, 0, 0, -CUT, CUT))   # 中心 D20
    # 膝端: D20 膝軸孔 (H7/k6) + 3x M4 鎖膝軸法蘭 (法蘭在大腿內側)
    cuts.append(cyl(KNEE_SHAFT_D / 2, 0, L_THIGH, -CUT, CUT))
    for a in (90, 210, 330):
        x, y = polar(13.5, a)
        cuts.append(cyl(1.65, x, L_THIGH + y, -CUT, CUT))   # M4 牙孔
    # 減重長孔 x3
    cuts += [slot(0, 75, 0, 135, 22), slot(0, 160, 0, 215, 20), slot(0, 238, 0, 275, 17)]
    for c in cuts:
        body = body - c
    return single(body, "thigh")


# ============================================================== 曲柄 (膝 RS04 輸出 → 銷 A)
def make_crank():
    """Z=0 = 曲柄臂內面 (y_rel 32, 面向連桿); 臂 Z 0..8, 凸台 Z 8..11 貼 RS04 輸出盤。A 在 (0, R_CRANK)。"""
    t, bh = CRANK_T, CRANK_BOSS_H
    body = soften(plate(hull2((0, 0, CRANK_R_HUB), (0, R_CRANK, CRANK_R_TIP)), t), 1.0)
    body = body + cyl(THIGH_BOSS_D / 2, 0, 0, t - 0.01, t + bh)
    cuts = []
    for a in RS04_OUT_SCREW_A:
        x, y = polar(RS04_OUT_PCD / 2, a)
        cuts += [cyl(M5_CLR / 2, x, y, -CUT, CUT), cyl(M5_HEAD_D / 2 + 0.3, x, y, -CUT, 5.0)]
    for a in RS04_OUT_PIN_A:
        x, y = polar(RS04_OUT_PIN_PCD / 2, a)
        cuts.append(cyl(3.05, x, y, t + bh - 4.5, CUT))
    cuts.append(cyl(10.0, 0, 0, -CUT, CUT))
    cuts.append(cyl(PIN_D / 2, 0, R_CRANK, -CUT, CUT))   # 銷 A 壓入孔 (H7/m6)
    for c in cuts:
        body = body - c
    return single(body, "crank")


# ============================================================== 連桿 coupler (A → B, 與大腿平行等長)
def make_coupler():
    """Z=0 = 內面 (y_rel 20)。A 在原點, B 在 (0, L_THIGH)。兩端各 2x 6800-2RS。7075-T6。"""
    t = COUP_T
    body = soften(plate(hull2((0, 0, COUP_W / 2), (0, L_THIGH, COUP_W / 2)), t), 1.0)
    for y in (0.0, L_THIGH):
        body = body - cyl(BRG_PIN[1] / 2, 0, y, -CUT, CUT)
        body = body + (cyl(BRG_PIN[1] / 2, 0, y, t / 2 - 0.75, t / 2 + 0.75)
                       - cyl(BRG_PIN[1] / 2 - 2.0, 0, y, -CUT, CUT))   # 中間 1.5 mm 擋肩 (軸承各一邊)
    body = body - slot(0, 40, 0, L_THIGH - 40, 8.0)
    return single(body, "coupler")


# ============================================================== 小腿 (含搖桿, 膝軸承座, 輪馬達支柱座)
def rocker_xy():
    return polar(R_CRANK, 90.0 + PSI0_DEG)     # 局部: 小腿 +Y 方向轉 PSI0


def make_shank():
    """Z=0 = 小腿內面 (y_rel 32); 板 Z 0..12, 膝軸承凸台到 Z 16。膝在原點, 輪軸在 (0, L_SHANK)。"""
    t = SHANK_T
    bx, by = rocker_xy()
    beam = hull2((0, 0, SHANK_R_KNEE), (0, L_SHANK - 40, 32.0))
    rock = hull2((0, 0, SHANK_R_KNEE), (bx, by, SHANK_R_ROCKER))
    foot = Pos(0, L_SHANK) * Circle(SHANK_R_FOOT)
    body = soften(plate(beam + rock + foot, t), 1.5)
    body = body + cyl(SHANK_BOSS_D / 2, 0, 0, t - 0.01, t + SHANK_BOSS_H)
    cuts = [cyl(BRG_KNEE[1] / 2, 0, 0, -CUT, CUT)]
    cuts.append(cyl(PIN_D / 2, bx, by, -CUT, CUT))               # 銷 B 壓入孔
    cuts.append(cyl(22.0, 0, L_SHANK, -CUT, CUT))                # D44 走線孔 (RS03 尾蓋接頭)
    for k in range(4):                                           # 4x M5 支柱 (頭在小腿內面)
        x, y = polar(RS03_SO_R, 90 * k)
        cuts += [cyl(M5_CLR / 2, x, L_SHANK + y, -CUT, CUT), cyl(M5_HEAD_D / 2 + 0.3, x, L_SHANK + y, -CUT, 5.5)]
    for k in range(4):                                           # 腳盤減重
        x, y = polar(RS03_SO_R - 2, 45 + 90 * k)
        cuts.append(cyl(11.0, x, L_SHANK + y, -CUT, CUT))
    cuts += [slot(0, 60, 0, 125, 22), slot(0, 150, 0, 205, 22)]
    for c in cuts:
        body = body - c
    # 兩顆 6804 中間的擋肩 (D28, 寬 2)
    shoulder = cyl(BRG_KNEE[1] / 2, 0, 0, 7.0, 9.0) - cyl(14.0, 0, 0, -CUT, CUT)
    body = body + shoulder
    return single(body, "shank")


# ============================================================== 膝馬達支架 (機身 → 膝 RS04 背面)
def yoke_so_local():
    """支柱位置 (機器人 x-z 角度 → 局部 (x, -z))"""
    out = []
    for a in YOKE_SO_A:
        x, z = polar(YOKE_SO_R, a)
        out.append((x, -z))
    return out


def make_knee_yoke():
    """Z=0 = 內面 (y_rel 82) 貼 RS04 背面。10x M4 由外側鎖入 RS04 背面 (深6)。"""
    t = YOKE_T
    sos = yoke_so_local()
    shape = hull2((0, 0, YOKE_RING_R), *[(x, y, YOKE_SO_D / 2 + 4) for x, y in sos])
    body = soften(plate(shape, t), 1.5)
    cuts = [cyl(RS04_CAP_D / 2 + 1.5, 0, 0, -CUT, CUT)]
    # 接頭出線缺口 (膝 RS04 接頭朝上 = 局部 -Y)
    cuts.append(Pos(0, -(RS04_CAP_D / 2 + 8), t / 2) * Box(26.0, 20.0, CUT))
    for k in range(RS04_MOUNT_N):
        x, y = polar(RS04_MOUNT_PCD / 2, RS04_MOUNT_A0 + 36 * k)
        if y < -(RS04_CAP_D / 2 - 2) and abs(x) < 20:
            continue                                            # 被缺口吃掉的那顆不用
        cuts.append(cyl(M4_CLR / 2, x, y, -CUT, CUT))
    for x, y in sos:
        cuts += [cyl(M6_CLR / 2, x, y, -CUT, CUT), cyl(M6_HEAD_D / 2 + 0.3, x, y, t - 6.5, CUT)]
    # 支柱之間減重
    import math
    for i in range(len(sos) - 1):
        (x0, y0), (x1, y1) = sos[i], sos[i + 1]
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        r = math.hypot(mx, my)
        cx, cy = mx / r * (YOKE_RING_R + 16), my / r * (YOKE_RING_R + 16)
        cuts.append(cyl(9.0, cx, cy, -CUT, CUT))
    for c in cuts:
        body = body - c
    return single(body, "knee_yoke")


def make_standoff(d, length, thread="M6", label="standoff"):
    """六角/圓柱支柱 (圓柱表示), 兩端內牙。Z 0..length。"""
    tap = {"M5": 4.2, "M6": 5.0}[thread]
    s = Cylinder(d / 2, length, align=(Align.CENTER, Align.CENTER, Align.MIN))
    s = fillet(s.edges(), 0.8)
    s = s - cyl(tap / 2, 0, 0, -1, 14) - cyl(tap / 2, 0, 0, length - 14, length + 1)
    return single(s, label)


# ============================================================== 小件: 膝軸, 隔套, 銷
def make_knee_shaft():
    """Z=0 = 法蘭外面 (在大腿內側, y_rel -1.5)。法蘭 D36x3 + 軸 D20 到 y_rel 48。"""
    fl = 3.0
    L = (Y_SHANK_IN + SHANK_T + SHANK_BOSS_H) - (Y_THIGH_IN - fl)     # 51
    s = cyl(18.0, 0, 0, 0, fl) + cyl(KNEE_SHAFT_D / 2, 0, 0, fl - 0.01, L)
    s = fillet(s.edges().filter_by(GeomType.CIRCLE).group_by(Axis.Z)[0], 0.8)
    for a in (90, 210, 330):
        x, y = polar(13.5, a)
        s = s - cyl(M4_CLR / 2, x, y, -1, fl + 1)
    s = s - cyl(3.4, 0, 0, L - 16, L + 1)       # 端部 M8 牙孔 (壓板+螺絲鎖軸承內圈)
    return single(s, "knee_shaft")


def make_sleeve(od, idd, length, label):
    s = Cylinder(od / 2, length, align=(Align.CENTER, Align.CENTER, Align.MIN)) - cyl(idd / 2, 0, 0, -1, length + 1)
    return single(s, label)


def make_pin(length, label):
    """D10 硬化銷, 一端 M5 牙孔 (壓板螺絲固定在連桿內側)。"""
    s = Cylinder(PIN_D / 2, length, align=(Align.CENTER, Align.CENTER, Align.MIN))
    s = chamfer(s.edges(), 0.5) - cyl(2.1, 0, 0, -1, 10)
    return single(s, label)


def make_bearing(d, D, B, label):
    s = Cylinder(D / 2, B, align=(Align.CENTER, Align.CENTER, Align.MIN)) - cyl(d / 2, 0, 0, -1, B + 1)
    s = s - (cyl(D / 2 - 1.5, 0, 0, -1, 0.4) - cyl(d / 2 + 1.5, 0, 0, -2, 2)) \
          - (cyl(D / 2 - 1.5, 0, 0, B - 0.4, B + 1) - cyl(d / 2 + 1.5, 0, 0, B - 2, B + 2))
    return single(s, label)


def gen_step():
    parts = [make_thigh(), make_crank(), make_coupler(), make_shank(), make_knee_yoke()]
    x = 0.0
    out = []
    for p in parts:
        out.append(Pos(x, 0, 0) * p)
        x += 180
    return Compound(children=out, label="leg_parts_layout")
