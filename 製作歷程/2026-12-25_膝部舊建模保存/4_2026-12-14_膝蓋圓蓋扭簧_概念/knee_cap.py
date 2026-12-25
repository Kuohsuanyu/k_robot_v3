"""膝蓋圓蓋扭簧 K1 — 概念模型 (build123d)。確認後才進 SolidWorks。
參數唯一來源: docs/方案_膝蓋圓蓋扭簧/cap_spec.py (彈簧 / 疊層 / 圓蓋尺寸)。

座標 (膝座標, mm): 原點 = 膝軸中心, Z = y_rel (往外), 角度 θ 從 +Y 量 (θ = 0 指向輪軸), 往 +X 為正。
  → Blender / MuJoCo 小腿座標: (X, Y, Z)_小腿 = (x, z − Y_SHANK_BODY, −y)  (= 繞 X 轉 −90°)
執行 (env cadskills):
  python -B knee_cap.py [--flex 91.65]     # 輸出 knee_cap.step + knee_cap_stl/*.stl + 間隙檢核
"""
import argparse
import json
import math
import os
import sys

from build123d import (Align, Axis, Box, Compound, Cylinder, GeomType, Helix, Location, Plane, Pos, Rectangle, Rot,
                       export_step, export_stl, fillet, sweep)

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(PROJ, "docs", "方案_膝蓋圓蓋扭簧"))
import cap_spec as C  # noqa: E402

SP, ST = C.SP, C.stack()
R_CAP, WALL = C.CAP_R, C.WALL
OUT_STL = os.path.join(HERE, "knee_cap_stl")


def cyl(r, z0, z1, x=0.0, y=0.0):
    return Pos(x, y, z0) * Cylinder(r, z1 - z0, align=(Align.CENTER, Align.CENTER, Align.MIN))


def polar(r, th):
    t = math.radians(th)
    return r * math.sin(t), r * math.cos(t)


def soft(part, r, sel=None):
    """外露稜邊倒圓 (失敗就退一半半徑, 再失敗就原樣)。"""
    edges = sel(part) if sel else part.edges()
    for rr in (r, r / 2):
        try:
            return fillet(edges, rr)
        except Exception:
            continue
    return part


# ---------------------------------------------------------------- ① 圓蓋殼 (杯形, 底板鎖小腿) — 跟小腿
def make_cup():
    z0, z1 = ST["base"][0], ST["case"][1]
    cup = cyl(R_CAP, z0, z1) - cyl(R_CAP - WALL, ST["base"][1], z1 + 1) - cyl(C.BOSS_D / 2 + 0.5, z0 - 1, z1)
    # 外腳槽: 內壁 θ = 0 加一條軸向肋 (12 寬), 肋上開 (b+1) 寬的槽給外腳徑向插入
    zc, hz = (ST["base"][1] + z1) / 2, z1 - ST["base"][1]
    x, y = polar(R_CAP - WALL - 1.5, 0.0)
    rib = Pos(x, y, zc) * Box(12.0, 5.0, hz)
    rib = rib - Pos(x, y, zc + 2) * Box(C.SP["b"] + 1.0, 8.0, hz)
    cup = cup + rib
    for a in C.BOLT_A:                       # 4×M4 底孔 (沉頭螺絲由小腿內側鎖入, 這裡是 M4 牙底 Ø3.3)
        bx, by = polar(C.BOLT_R, a)
        cup = cup - cyl(1.65, z0 - 1, ST["base"][1] - 0.5, bx, by)
    for k in range(6):                       # 6×M3 外蓋固定孔 (殼口端面, 牙底 Ø2.5, 深 8)
        bx, by = polar(R_CAP - WALL / 2, 30 + 60 * k)
        cup = cup - cyl(1.25, z1 - 8, z1 + 1, bx, by)
    cup = soft(cup, 3.0, lambda p: p.edges().filter_by(GeomType.CIRCLE).group_by(Axis.Z)[-1]
               .filter_by(lambda e: e.radius > R_CAP - 0.5))
    return cup


# ---------------------------------------------------------------- ② 外蓋 (含 6904 座) — 跟小腿
def make_lid():
    z0, z1 = ST["lid"]
    lid = cyl(R_CAP, z0, z1)
    lid = lid + cyl(C.BRG_OUT[1] / 2 + 4.0, ST["brg_out"][0], z1)            # 軸承座凸台 (往內)
    lid = lid - cyl(C.BRG_OUT[1] / 2, ST["brg_out"][0] - 1, z1 - 1.5)         # 6904 座 (外側留 1.5 擋肩)
    lid = lid - cyl(C.BRG_OUT[1] / 2 - 2.5, z1 - 2.0, z1 + 1)                 # 外側開口 (給端蓋)
    for k in range(6):                                                        # 6×M3 沉頭
        bx, by = polar(R_CAP - WALL / 2 - 0.5, 30 + 60 * k)
        lid = lid - cyl(1.7, z0 - 1, z1 + 1, bx, by) - cyl(3.0, z1 - 1.6, z1 + 1, bx, by)
    lid = soft(lid, 4.0, lambda p: p.edges().filter_by(GeomType.CIRCLE).group_by(Axis.Z)[-1]
               .filter_by(lambda e: e.radius > R_CAP - 0.5))
    return lid


def make_bearing():
    z0, z1 = ST["brg_out"]
    return cyl(C.BRG_OUT[1] / 2, z0, z1) - cyl(C.BRG_OUT[0] / 2, z0 - 1, z1 + 1)


# ---------------------------------------------------------------- ③ 心軸套 (杯形轂, D 形孔) — 跟大腿
def make_arbor():
    z0, z1 = ST["arbor"]
    ro = C.ARBOR_OD / 2
    a = cyl(ro, z0, z1) - cyl(ro - 4.0, z0 - 1, z1 - 4.0)                     # 外環 + 外側腹板
    a = a + cyl(14.0, z0, z1)                                                   # 轂
    d_bore = cyl(C.SHAFT_D / 2, z0 - 1, z1 + 1) - Pos(0, C.SHAFT_D / 2 - 1.0 + 5, (z0 + z1) / 2) * Box(30, 10, z1 - z0 + 4)
    a = a - d_bore                                                             # D 形孔 (軸削 1 mm 平面)
    # 內腳槽 (外環 θ = 180, 呼叫端再轉到彈簧內腳角度); 軸向開到外端, 捲緊時內腳往外移 ~2 mm 也不卡
    z_tang = ST["spring"][0] + SP["b"] / 2 + (SP["b"] + C.GAP) * SP["N"]
    zs0 = z_tang - SP["b"] / 2 - 1.0
    sx, sy = polar(ro - 2.0, 180.0)
    a = a - Pos(sx, sy, (zs0 + z1 + 1) / 2) * Box(SP["b"] + 1.0, 8.0, z1 + 1 - zs0)
    for k in range(4):                                                         # 腹板減重
        hx, hy = polar(21.5, 45 + 90 * k)
        a = a - cyl(4.5, z1 - 5, z1 + 1, hx, hy)
    return soft(a, 1.0, lambda p: p.edges().filter_by(GeomType.CIRCLE).group_by(Axis.Z)[-1])


# ---------------------------------------------------------------- ④ 膝軸 (加長段) + ⑤ 端蓋 — 跟大腿
def make_shaft_ext():
    z0, z1 = ST["shaft"]
    s = cyl(C.SHAFT_D / 2, z0, z1) - cyl(5.0, z0 - 1, z1 + 1)
    s = s - Pos(0, C.SHAFT_D / 2 + 5 - 1.0, (ST["arbor"][0] + ST["arbor"][1]) / 2) * Box(30, 10, ST["arbor"][1] - ST["arbor"][0])
    return s


def make_screws():
    """6×M3 沉頭 (外蓋) — 只畫頭, 跟小腿。"""
    z1 = ST["lid"][1]
    s = None
    for k in range(6):
        bx, by = polar(R_CAP - WALL / 2 - 0.5, 30 + 60 * k)
        h = cyl(2.9, z1 - 1.6, z1 - 0.2, bx, by) - cyl(1.0, z1 - 1.0, z1, bx, by)
        s = h if s is None else s + h
    return s


def make_cover():
    z0, z1 = ST["cover"]
    c = cyl(C.BRG_OUT[1] / 2 - 3.0, z0 - 1.5, z1)
    return soft(c, 1.5, lambda p: p.edges().group_by(Axis.Z)[-1])


# ---------------------------------------------------------------- ⑥ 扭簧 (扁線立繞) — 外腳跟小腿, 內腳跟大腿
def make_spring(flex=0.0):
    """free 狀態 N 圈; 屈膝 flex° → 內端相對外端多捲 flex° (捲緊), 中徑依 D·N/(N+Δ) 縮小。"""
    n = SP["N"] + flex / 360.0
    d = SP["D"] * SP["N"] / n
    pitch = SP["b"] + C.GAP * SP["N"] / n
    r = d / 2
    h = pitch * n
    z0 = ST["spring"][0] + SP["b"] / 2
    hx = Helix(pitch, h, r, lefthand=False)    # 右旋: 屈膝時大腿相對小腿往 −θ 轉 (poses.json 實測) → 捲緊
    prof = Plane(origin=hx @ 0, x_dir=(1, 0, 0), z_dir=hx % 0) * Rectangle(SP["h"], SP["b"])
    coil = sweep(prof, path=hx, is_frenet=True)
    coil = Pos(0, 0, z0) * coil
    # 起點在 +X (θ = 90°) → 轉到外腳槽 θ = 0 (殼肋); 內腳 (末端) 角度 = 0 − n·360 (用 build123d 實際末端)
    coil = Rot(Z=90) * coil
    e = hx @ 1
    end = (-e.Y, e.X)                                       # 繞 Z 轉 90°
    th_end = math.degrees(math.atan2(end[0], end[1]))
    # 外腳 (起點, 往外插殼槽) / 內腳 (終點, 往內插心軸套槽)
    r_wall = R_CAP - WALL + 2.0                              # 外腳插進殼肋槽, 到殼壁內 2 mm (不穿出殼外)
    ox, oy = polar((r + r_wall) / 2, 0.0)
    tang_o = Pos(ox, oy, z0) * Box(SP["b"], r_wall - r, SP["b"])
    r_arb = C.ARBOR_OD / 2 - 3.0                             # 內腳插進心軸套外環槽 (外環 R25–29)
    ix, iy = polar((r + r_arb) / 2, th_end)
    tang_i = Pos(ix, iy, z0 + h) * Rot(Z=-th_end) * Box(SP["b"], r - r_arb, SP["b"])
    return coil + tang_o + tang_i, th_end


def build(flex=0.0):
    spring, th_in = make_spring(flex)
    arbor = Rot(Z=-(th_in - 180.0)) * make_arbor()          # 心軸套內腳槽對齊彈簧內腳
    parts = dict(cup=make_cup(), lid=make_lid(), bearing=make_bearing(), arbor=arbor,
                 shaft_ext=make_shaft_ext(), cover=make_cover(), screws=make_screws(), spring=spring)
    return parts, th_in


def checks():
    rows = []
    rows.append(("圓蓋 R vs 搖桿銷 B 端 (R55−6)", C.R_PIN_B - C.PIN_HEAD_R - R_CAP, 1.5))
    rows.append(("彈簧外緣 vs 殼內壁 (free)", R_CAP - WALL - SP["OD"] / 2, 1.0))
    rows.append(("彈簧捲緊內緣 vs 心軸套 (157.8°)", SP["ID_wound"] / 2 - C.ARBOR_OD / 2, 2.0))
    rows.append(("彈簧捲緊長 vs 殼內長", ST["case"][1] - ST["spring"][0] - SP["H"] - SP["dH"], 0.5))
    rows.append(("圓蓋外面 vs 輪胎內側 (y)", C.Y_TIRE_IN - ST["cover"][1], 10.0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flex", type=float, nargs="*", default=None, help="彈簧要輸出的屈膝角 (預設 0 / 37.8 / 91.65 / 157.8)")
    a = ap.parse_args()
    os.makedirs(OUT_STL, exist_ok=True)
    parts, _ = build(0.0)
    asm = Compound(children=[p for p in parts.values()], label="knee_cap_K1")
    export_step(asm, os.path.join(HERE, "knee_cap.step"))
    for k, p in parts.items():
        if k != "spring":
            export_stl(p, os.path.join(OUT_STL, f"{k}.stl"), tolerance=0.05, angular_tolerance=0.2)
    meta = {}
    for fl in (a.flex or [0.0, 37.8, 91.65, 157.8]):
        sp, th_in = make_spring(fl)
        export_stl(sp, os.path.join(OUT_STL, f"spring_{fl:.2f}.stl"), tolerance=0.05, angular_tolerance=0.2)
        meta[f"{fl:.2f}"] = dict(th_in=th_in)
    vol = {k: round(p.volume / 1000, 1) for k, p in parts.items()}
    meta["volume_cm3"] = vol
    with open(os.path.join(OUT_STL, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print("體積 cm³:", vol)
    print("| 間隙檢核 | mm | 要求 ≥ | 判定 |")
    for name, v, req in checks():
        print(f"| {name} | {v:.1f} | {req} | {'OK' if v >= req else '不足'} |")
    print("內腳角度 (膝座標):", {k: round(v["th_in"], 1) for k, v in meta.items() if k != "volume_cm3"})


if __name__ == "__main__":
    main()
