"""場景組裝: 機器人 + (選用) 停靠站架 / 坡道障礙地形。

    from dock_scene import load_scene
    m = load_scene(dock=True)                 # 站架 (原點在地面站架中心, 機器人從 -x 方向開進來)
    m = load_scene(terrain=True)              # 坡道 8° + 減速丘 + 2 cm 台階

站架尺寸取自 cad/v1/concept/dock_stand.py / cad/v1/dock/dock_stand.SLDASM (URDF 座標, m):
    座板頂 z 0.339, 導軌 y ±0.202..0.210 高 12 mm, 前擋板 x 0.1205..0.1265 高 25 mm
碰撞簡化:
    站架只跟「機身盒」碰撞 (contype 2); 腿/輪與站架的間隙已在 CAD 檢查過 (最小 12 mm),
    MuJoCo 的腿是粗圓柱, 讓它們互撞反而不真實。
    座板/導軌摩擦 0.2 (座板上貼 UHMW-PE 滑條), priority=1 讓這個摩擦值優先。
"""
import math
import os
import re

import mujoco

from load_model import scene_xml, MESH

SADDLE_TOP = 0.339
GUIDE_IN, GUIDE_OUT, GUIDE_H = 0.202, 0.210, 0.012
GUIDE_X0, GUIDE_X1, LEAD_X = -0.095, 0.1205, -0.124      # 直段後端, 前端, 導入段最後端
STOP_X0, STOP_T, STOP_H, STOP_W = 0.1205, 0.006, 0.025, 0.210
MU_SLIDE = 0.2


def _box(name, c, h, rgba, extra=""):
    return (f'<geom name="{name}" type="box" pos="{c[0]:.5f} {c[1]:.5f} {c[2]:.5f}" '
            f'size="{h[0]:.5f} {h[1]:.5f} {h[2]:.5f}" rgba="{rgba}" {extra}/>')


def dock_geoms(x0=0.0):
    col = f'contype="2" conaffinity="2" priority="1" friction="{MU_SLIDE} 0.005 0.0001" condim="3"'
    vis = 'contype="0" conaffinity="0"'
    alu, dark, plate = "0.72 0.74 0.78 1", "0.2 0.2 0.22 1", "0.80 0.82 0.85 1"
    g = []
    # 3030 底軌 x2 (沿 x), 立柱 x2, 橡膠腳 x4 (純外觀)
    for s, sy in (("L", 1), ("R", -1)):
        y = 0.120 * sy
        g.append(_box(f"dock_rail_{s}", (x0, y, 0.018), (0.150, 0.015, 0.015), alu, vis))
        g.append(_box(f"dock_post_{s}", (x0, y, 0.183), (0.015, 0.015, 0.150), alu, vis))
        for fb, sx in (("f", 1), ("b", -1)):
            g.append(_box(f"dock_foot_{s}{fb}", (x0 + 0.125 * sx, y, 0.0015), (0.015, 0.015, 0.0015), dark, vis))
    # 座板 6 mm
    g.append(_box("dock_saddle", (x0, 0, SADDLE_TOP - 0.003), (0.135, 0.212, 0.003), plate, col))
    # 導軌: 直段 + 後端導入斜段
    zc, hz = SADDLE_TOP + GUIDE_H / 2, GUIDE_H / 2
    for s, sy in (("L", 1), ("R", -1)):
        xc, hx = (GUIDE_X0 + GUIDE_X1) / 2, (GUIDE_X1 - GUIDE_X0) / 2
        yc, hy = sy * (GUIDE_IN + GUIDE_OUT) / 2, (GUIDE_OUT - GUIDE_IN) / 2
        g.append(_box(f"dock_guide_{s}", (x0 + xc, yc, zc), (hx, hy, hz), dark, col))
        # 導入段: 內面從 (GUIDE_X0, 0.202) 斜到 (LEAD_X, 0.208)
        dx, dy = LEAD_X - GUIDE_X0, 0.006
        ln = math.hypot(dx, dy)
        ang = math.degrees(math.atan2(dy * sy, dx))
        # 盒中心 = 內面中點往外 2 mm (斜角小, 沿 y 外推即可)
        cx = x0 + (GUIDE_X0 + LEAD_X) / 2
        cy = sy * ((GUIDE_IN + GUIDE_IN + dy) / 2 + 0.002)
        g.append(f'<geom name="dock_lead_{s}" type="box" pos="{cx:.5f} {cy:.5f} {zc:.5f}" '
                 f'size="{ln / 2:.5f} 0.002 {hz:.5f}" euler="0 0 {ang:.3f}" rgba="{dark}" {col}/>')
    # 前擋板
    g.append(_box("dock_stop", (x0 + STOP_X0 + STOP_T / 2, 0, SADDLE_TOP + STOP_H / 2),
                  (STOP_T / 2, STOP_W, STOP_H / 2), dark, col))
    return g


# 地形: 坡道 8°, 平台, 下坡, 減速丘 (3 cm), 台階 (2 cm)
RAMP_DEG = 8.0
TERRAIN = dict(x_ramp=0.0, L_ramp=1.0, L_top=0.8, x_bump=None, x_step=None)


def terrain_geoms():
    a = math.radians(RAMP_DEG)
    L, Lt, th = TERRAIN["L_ramp"], TERRAIN["L_top"], 0.10
    x0 = TERRAIN["x_ramp"]
    H = L * math.sin(a)
    run = L * math.cos(a)
    rg = 'rgba="0.55 0.52 0.48 1" friction="1.0 0.02 0.002"'
    g = []
    # 上坡: 頂面從 (x0, 0) 到 (x0+run, H)
    cx, cz = x0 + run / 2 - math.sin(a) * th / 2, H / 2 - math.cos(a) * th / 2
    g.append(f'<geom name="ramp_up" type="box" pos="{cx:.5f} 0 {cz:.5f}" size="{L / 2 + 0.005:.5f} 1.0 {th / 2}" '
             f'euler="0 {-RAMP_DEG} 0" {rg}/>')
    xt = x0 + run
    g.append(f'<geom name="ramp_top" type="box" pos="{xt + Lt / 2:.5f} 0 {H / 2:.5f}" size="{Lt / 2:.5f} 1.0 {H / 2:.5f}" {rg}/>')
    xd = xt + Lt
    cx, cz = xd + run / 2 + math.sin(a) * th / 2, H / 2 - math.cos(a) * th / 2
    g.append(f'<geom name="ramp_down" type="box" pos="{cx:.5f} 0 {cz:.5f}" size="{L / 2 + 0.005:.5f} 1.0 {th / 2}" '
             f'euler="0 {RAMP_DEG} 0" {rg}/>')
    xe = xd + run
    TERRAIN["x_end_ramp"], TERRAIN["H"] = xe, H
    xb = xe + 1.0
    TERRAIN["x_bump"] = xb
    g.append(f'<geom name="bump" type="cylinder" pos="{xb:.4f} 0 0" size="0.03 1.0" euler="90 0 0" '
             f'rgba="0.85 0.65 0.1 1" friction="1.0 0.02 0.002"/>')
    xs = xb + 1.2
    TERRAIN["x_step"] = xs
    g.append(f'<geom name="step" type="box" pos="{xs + 0.3:.4f} 0 0.01" size="0.3 1.0 0.01" '
             f'rgba="0.45 0.47 0.5 1" friction="1.0 0.02 0.002"/>')
    TERRAIN["x_finish"] = xs + 1.6
    return g


def load_scene(dock=False, terrain=False, visual=True, dock_x=0.0):
    xml = scene_xml(visual)
    extra = []
    if dock:
        extra += dock_geoms(dock_x)
        # 機身盒: 讓它也能跟 contype 2 的站架碰撞
        xml = re.sub(r'(<geom class="collision" type="box"[^>]*)/>', r'\1 conaffinity="3"/>', xml, count=1)
    if terrain:
        extra += terrain_geoms()
    xml = xml.replace("</worldbody>", "\n".join("    " + e for e in extra) + "\n  </worldbody>", 1)
    assets = {}
    if visual:
        for fn in set(re.findall(r'file="([^"]+\.stl)"', xml)):
            assets[fn] = open(os.path.join(MESH, fn), "rb").read()
    return mujoco.MjModel.from_xml_string(xml, assets)
