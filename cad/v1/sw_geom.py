"""SolidWorks 草圖幾何產生器 (給 solidworks-mcp sketch_add 用)。

SW 零件座標: X = 往後, Y = 上, Z = 往外 (左腿); 關節在原點, 連桿 0 度朝 -Y。
(= build123d 腿平面局部座標繞 Z 轉 180 度: X_sw = -x, Y_sw = -y)
SW 組合件座標: X = 機器人往後, Y = 上, Z = 機器人左。
"""

import json, math, sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
from params import *


def r6(v):
    return round(v, 4)


def circle_hull(circles):
    """circles: [(x, y, r)] → sketch_add entities (lines + 3-point arcs) 的封閉凸包外形。"""
    pts = []
    for i, (x, y, r) in enumerate(circles):
        for k in range(720):
            t = 2 * math.pi * k / 720
            pts.append((x + r * math.cos(t), y + r * math.sin(t), i))
    pts = sorted(set(pts))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]          # CCW
    seq = []
    for p in hull:
        if not seq or seq[-1] != p[2]:
            seq.append(p[2])
    while len(seq) > 1 and seq[0] == seq[-1]:
        seq.pop()
    if len(seq) == 1:
        x, y, r = circles[seq[0]]
        return [{"kind": "circle", "center": [x, y], "radiusMm": r}]
    # tangent normals between consecutive hull circles (CCW, outward normal on the right)
    n = len(seq)
    normals = []
    for k in range(n):
        i, j = seq[k], seq[(k + 1) % n]
        (xi, yi, ri), (xj, yj, rj) = circles[i], circles[j]
        dx, dy = xj - xi, yj - yi
        L = math.hypot(dx, dy)
        a = math.atan2(dy, dx)
        normals.append(a - math.acos((ri - rj) / L))
    ents = []
    for k in range(n):
        i, j = seq[k], seq[(k + 1) % n]
        (xi, yi, ri), (xj, yj, rj) = circles[i], circles[j]
        t = normals[k]
        p0 = (xi + ri * math.cos(t), yi + ri * math.sin(t))
        p1 = (xj + rj * math.cos(t), yj + rj * math.sin(t))
        ents.append({"kind": "line", "from": [r6(p0[0]), r6(p0[1])], "to": [r6(p1[0]), r6(p1[1])]})
        # arc on circle j from normal t to next normal
        t2 = normals[(k + 1) % n]
        while t2 < t:
            t2 += 2 * math.pi
        tm = (t + t2) / 2
        ents.append({"kind": "arc",
                     "start": [r6(xj + rj * math.cos(t)), r6(yj + rj * math.sin(t))],
                     "mid": [r6(xj + rj * math.cos(tm)), r6(yj + rj * math.sin(tm))],
                     "end": [r6(xj + rj * math.cos(t2)), r6(yj + rj * math.sin(t2))]})
    return ents


def circ(x, y, d):
    return {"kind": "circle", "center": [r6(x), r6(y)], "diameterMm": d}


def pcd(cx, cy, pcd_d, angles, d):
    out = []
    for a in angles:
        x, y = polar(pcd_d / 2, a)
        out.append(circ(cx + x, cy + y, d))
    return out


def sw_xy(x_local, y_local):
    return (-x_local, -y_local)


# ---------------------------------------------------------------- 各零件
def rocker_sw():
    x, y = polar(R_CRANK, 90.0 + PSI0_DEG)          # 局部 (x前, y下)
    return sw_xy(x, y)


def yoke_so_sw():
    out = []
    for a in YOKE_SO_A:
        x, z = polar(YOKE_SO_R, a)                   # 機器人 x前, z上
        out.append((-x, z))
    return out


PARTS = {}
PARTS["thigh_outline"] = circle_hull([(0, 0, THIGH_R_HIP), (0, -L_THIGH, THIGH_R_KNEE)])
PARTS["crank_outline"] = circle_hull([(0, 0, CRANK_R_HUB), (0, -R_CRANK, CRANK_R_TIP)])
bx, by = rocker_sw()
PARTS["shank_beam"] = circle_hull([(0, 0, SHANK_R_KNEE), (0, -(L_SHANK - 40), 32.0)])
PARTS["shank_rocker"] = circle_hull([(0, 0, SHANK_R_KNEE), (bx, by, SHANK_R_ROCKER)])
PARTS["yoke_outline"] = circle_hull([(0, 0, YOKE_RING_R)] + [(x, y, YOKE_SO_D / 2 + 4) for x, y in yoke_so_sw()])

if __name__ == "__main__":
    key = sys.argv[1]
    if key == "info":
        print("rocker B (sw):", rocker_sw())
        print("yoke standoffs (sw):", yoke_so_sw())
    else:
        print(json.dumps(PARTS[key]))
