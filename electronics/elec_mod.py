# K1 電控配置：訊號板、Jetson、電控箱同一層；Jetson 上方四根柱子撐兩層平台，IMU 在第一層正中間。環境 build123d
# 螺絲統一：除了 Jetson 板子本身，全部是內六角圓柱頭 M3×10 或 M4×10（ISO 4762）
#   python elec_mod.py <cad 資料夾（含 parts/、placement.json）> [輸出資料夾]
# 座標沿用整機 CAD：前 −x、上 +y、左 +z，單位 mm。只新增零件，不改原本的箱體和電池上板。
import sys, os, json, math
from build123d import *
sys.stdout.reconfigure(encoding="utf-8")
CAD = sys.argv[1]; H = os.path.dirname(os.path.abspath(__file__)); QK = "--quick" in sys.argv; OUT = ([a for a in sys.argv[2:] if a != "--quick"] + [H])[0]      # --quick：只輸出零件，不做檢查
for k in ("step", "print", "mesh"): os.makedirs(os.path.join(OUT, k), exist_ok=True)

def cy(x, z, d, y0, y1): return Pos(x, (y0 + y1) / 2, z) * Rot(90, 0, 0) * Cylinder(d / 2, y1 - y0)
def cz(x, y, d, z0, z1): return Pos(x, y, (z0 + z1) / 2) * Cylinder(d / 2, z1 - z0)
def bx(x0, x1, y0, y1, z0, z1): return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)
def rb(x0, x1, y0, y1, r, z0, h): return extrude(Pos((x0 + x1) / 2, (y0 + y1) / 2, z0) * RectangleRounded(x1 - x0, y1 - y0, r), h)      # 沿 z 的圓角板
UP = lambda x, y, z: Plane(origin=(x, y, z), x_dir=(0, 0, -1), z_dir=(0, 1, 0))      # 從上往下看：字的右邊朝 −z、字頭朝前（−x）
def eng(s, x, z, y, size, dep=.6): return extrude(UP(x, y, z) * Text(s, font_size=size, font_style=FontStyle.BOLD), -dep)
def arrow(y, dep=.6): return Pos(-10.5, 0, 0) * extrude(UP(0, y, 0) * Polygon((-8, 42), (0, 52), (8, 42), (3, 42), (3, 31), (-3, 31), (-3, 42), align=None), -dep)
def one(s): L = sorted(s.solids(), key=lambda q: -q.volume); assert len(L) == 1 or L[1].volume < .5, [round(q.volume, 1) for q in L]; return L[0]

# ---------- 中間模組：底座、Jetson 托盤、四柱兩層平台 ----------
YD = 250.                                     # 電池上板頂面
T1, T2, SO, TP = 7., 4., 5., 3.5              # 底座厚、托盤厚、Jetson 銅柱座高、平台厚
Y1, Y2 = YD + T1, YD + T1 + T2                # 底座頂、托盤頂
L1, L2 = 45., 18.                             # Ø8 圓柱長度：下段、上段，兩端都是 M4 內牙
YA = Y2 + 3 + L1; YB = YA + TP + L2           # 第一層（IMU）、第二層的底面
ZC, XH, Z0, Z1 = -35., 78., -97., 27.         # 托盤中心 z、前後半長、左右範圍（往右偏，讓出訊號板的接線空間；IMU 仍在 z=0）
PST = [(-62., 22.), (62., 22.), (-62., -92.), (56., -92.)]           # 四根柱子：右後那根內縮 6 mm，平台裝反就對不上孔
PSU = [(-50., 22.), (50., 22.), (-50., -92.), (44., -92.)]          # 上段柱子和下段錯開，每一層各自有螺絲，拆第二層不會動到 IMU
IC = [(35., 0.), (-35., 0.)]                  # IMU 壓板 2×M3
PA, PB = (-72., -20.), (72., -38.)            # 托盤定位銷 A（圓孔）、B（長孔）：轉 180° 差 12 mm，裝反插不進去
SC = [(sx * 72., z) for sx in (1, -1) for z in (8., -78.)]           # 托盤 4×M4，在平台外側，起子直接從上面下去
DK = [(sx * 33., z) for sx in (1, -1) for z in (18., -18., -48., -78.)]      # 底座用電池上板現有長孔，從底下鎖
JH = [(7., 10.5), (93., 10.5), (7., 68.5), (93., 68.5)]      # Jetson 固定孔 86×58 mm：未經官方圖面確認，列印前要量實物；改這一行就好
JX = -51.                                     # Jetson 板子接頭邊的 x：接頭朝前，不佔左右空間
JP = [(JX + Y, X - 50 + ZC) for X, Y in JH]
def outline(y0, h):                           # 前端做成尖的，外形本身就是方向箭頭
    p = [(-XH, Z0), (-XH, ZC - 26), (-XH - 12, ZC), (-XH, ZC + 26), (-XH, Z1), (XH, Z1), (XH, Z0)]
    s = extrude(Plane(origin=(0, y0, 0), x_dir=(1, 0, 0), z_dir=(0, 1, 0)) * Polygon(*[(x, -z) for x, z in p], align=None), h)
    for z in (Z0, Z1): s -= Pos(0, y0 + h / 2, z) * Rot(0, 45, 0) * Box(3, h + 1, 3)      # 對位缺口：每一層都在 x=0
    return s
MK1 = lambda: [eng("FRONT", -72, -50, Y1, 6)]                        # 刻字（0.6 深，可上色或換色列印）
MK2 = lambda: [eng("FRONT", -72, -50, Y2, 6), eng("A", -72, -11, Y2, 6), eng("B", 72, -29, Y2, 6)]
MK3 = lambda y, s: [arrow(y), eng(s, -39, 15, y, 6), eng("FRONT", -39, -20, y, 6)]
def dock():
    s = outline(YD, T1)
    for x0, x1 in ((-60, -41), (-25, -4), (4, 25), (41, 60)):
        for z0, z1 in ((-90, -38), (-32, 20)): s -= bx(x0, x1, YD - 1, Y1 + 1, z0, z1)
    for x, z in DK: s -= cy(x, z, 4., YD - .1, YD + 6.3)           # M3 熱熔銅螺母
    for x, z in SC: s -= cy(x, z, 5.6, Y1 - 6.2, Y1 + .1)          # M4 熱熔銅螺母
    for x, z in (PA, PB): s -= cy(x, z, 3.95, YD - .1, Y1 + .1)    # Ø4 定位銷，壓入
    return one(s - MK1()[0])
def tray():
    s = outline(Y1, T2)
    for x, z in JP: s += cy(x, z, 7, Y2 - .5, Y2 + SO)
    for x, z in PST: s += cy(x, z, 11, Y2 - .5, Y2 + 3)
    for z0, z1 in ((-72, -39), (-31, 2)): s -= bx(-34, 11, Y1 - 1, Y2 + 1, z0, z1)
    s -= bx(28, 48, Y1 - 1, Y2 + 1, -84, 14)
    for x, z in JP: s -= cy(x, z, 2.2, Y1 + 1, Y2 + SO + .1)
    for x, z in PST: s -= cy(x, z, 4.3, Y1 - 1, Y2 + 4) + cy(x, z, 7.8, Y1 - 1, Y1 + 4.2)      # 柱子從托盤底下鎖，螺絲頭沉進去
    for x, z in SC: s -= cy(x, z, 4.5, Y1 - 1, Y2 + 1)
    s -= cy(*PA, 4.1, Y1 - 1, Y2 + 1); s -= bx(PB[0] - .6, PB[0] + .6, Y1 - 1, Y2 + 1, PB[1] - 2.05, PB[1] + 2.05) + cy(PB[0] - .6, PB[1], 4.1, Y1 - 1, Y2 + 1) + cy(PB[0] + .6, PB[1], 4.1, Y1 - 1, Y2 + 1)
    for q in MK2(): s -= q
    return one(s)
IX, IZ, IH = 49., 42., 13.                    # AGM-610 外形，尚未量實物
def deck(y, imu_on, name):                    # 平台：10 mm 間距的 M3 孔，之後要加的東西直接鎖
    s = extrude(Plane(origin=(0, y, (Z0 + Z1) / 2), x_dir=(1, 0, 0), z_dir=(0, 1, 0)) * RectangleRounded(134, Z1 - Z0, 6), TP)
    if imu_on:
        for x, z in PST + PSU: s -= cy(x, z, 4.15 if (x, z) in (PST[0], PST[3]) else 4.5, y - 1, y + TP + 1)      # 對角兩孔緊配合定位
    else:
        for x, z in PSU: s -= cy(x, z, 4.15 if (x, z) in (PSU[0], PSU[3]) else 4.5, y - 1, y + TP + 1)
        for x, z in PST: a, b = sorted((x - math.copysign(4.6, x), math.copysign(80, x))); c, d = sorted((z - math.copysign(4.6, z - ZC), math.copysign(110, z - ZC))); s -= bx(a, b, y - 1, y + TP + 1, c, d)      # 四角開缺口：起子直接鎖到下面那層
    for z in (Z0, Z1): s -= Pos(0, y + TP / 2, z) * Rot(0, 45, 0) * Box(3, TP + 1, 3)
    if imu_on:
        g, w, yt = .2, 2.5, y + TP; r = bx(-IX / 2 - g - w, IX / 2 + g + w, yt - .5, yt + 4, -IZ / 2 - g - w, IZ / 2 + g + w) - bx(-IX / 2 - g, IX / 2 + g, yt - 1, yt + 9, -IZ / 2 - g, IZ / 2 + g)
        s += r - bx(-14, 14, yt, yt + 9, -60, 60) - bx(-60, 60, yt, yt + 9, -12, 12)
        for x, z in IC: s += cy(x, z, 8, yt - .5, yt + 3); s -= cy(x, z, 4., y - 1, yt + 3.1)      # 壓板的 M3 熱熔銅螺母
    H3 = [(x, z) for x in range(-50, 51, 10) for z in range(-85, 16, 10) if not (x < -30 and z > -34) and not (imu_on and abs(x) < 42 and z > -29) and min(math.dist((x, z), q) for q in PST + PSU) > 8.5]
    for x, z in H3: s -= cy(x, z, 3.2, y - 1, y + TP + 1)
    for q in MK3(y + TP, name): s -= q
    return one(s), len(H3)
YI = YA + TP; imu = bx(-IX / 2, IX / 2, YI, YI + IH, -IZ / 2, IZ / 2)
def clamp():                                  # IMU 壓板：跨過 IMU 上面，兩腳各一顆 M3；和 IMU 之間留 0.5 mm 貼薄泡棉
    a = YI + IH + .5; s = bx(-29, 29, a, a + 3, -6, 6)
    for sx in (1, -1): x0, x1 = sorted((sx * 25.3, sx * 29)); f0, f1 = sorted((sx * 25.3, sx * 39.5)); s += bx(x0, x1, YI + 3, a + 1, -6, 6) + bx(f0, f1, YI + 3, YI + 7, -6, 6)
    for x, z in IC: s -= cy(x, z, 3.4, YI, YI + 9)
    return one(s)
PJ = Y2 + SO                                  # Jetson 板底
jet = bx(JX - 9, JX + 81.5, PJ, PJ + 34.8, ZC - 51.5, ZC + 51.5)     # Orin Nano Super 開發套件外形範圍（103×90.5×34.8，含風扇；當成全部在板底以上，保守）
for x, z in JP: jet -= cy(x, z, 7.4, PJ - 1, PJ + 40)
tube = lambda x, z, a, b: cy(x, z, 8, a, b) - cy(x, z, 4.05, a - 1, b + 1)
post1 = Compound([tube(x, z, Y2 + 3, YA) for x, z in PST]); post2 = Compound([tube(x, z, YA + TP, YB) for x, z in PSU])
dowel = [cy(x, z, 4, YD, Y2 + 3) for x, z in (PA, PB)]

# ---------- 訊號板 v1 平台（箱內左側，平躺） ----------
# 平躺、零件面朝上，打開上蓋就看得到燈；兩條長邊外側各留約 27 mm 接線，板下留 22 mm 走線
TH = math.radians(90); ZL, YL = 44.5, 272.    # 板背面靠中央那一邊的位置（TH＝90 度就是平躺）
PL = Plane(origin=(0, YL + 50 * math.cos(TH), ZL + 50 * math.sin(TH)), x_dir=(-1, 0, 0), z_dir=(0, math.sin(TH), -math.cos(TH)))      # 板背面中心；x＝板圖右、y＝板圖上
OB = lambda s: PL.location * s                # 板座標 → 整機
def lb(x0, x1, y0, y1, z0, z1): return Pos((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2) * Box(x1 - x0, y1 - y0, z1 - z0)
def lc(x, y, d, z0, z1): return Pos(x, y, (z0 + z1) / 2) * Cylinder(d / 2, z1 - z0)
BH = [(sx * 76., sy * 46.) for sx in (1, -1) for sy in (1, -1)]; FT = [(sx * 44., z) for sx in (1, -1) for z in (74., 115.)]      # 四支腳鎖在電池上板現有長孔（M3×12 從下面鎖）
def stand():
    s = OB(rb(-80, 80, -50, 50, 4, -8, 3.5)); s -= OB(rb(-68, 68, -38, 38, 6, -9, 6)); s += OB(lb(-50, -40, -40, 40, -8, -4.5)) + OB(lb(40, 50, -40, 40, -8, -4.5))
    for sx in (1, -1): s += OB(lb(sx * 45 - 1.5, sx * 45 + 1.5, -45, 45, -14, -7))                 # 加強肋
    for x, z in FT: s += cy(x, z, 11, 250, YL - 5)
    for x, y in BH: s += OB(lc(x, y, 7.5, -5, 0))
    for x, y in BH: s -= OB(lc(x, y, 4., -9, 1))                     # M3 熱熔銅螺母
    for x, z in FT: s -= cy(x, z, 4., 249, 257)
    return one(s)
def shcs(M, x, y, z, up):                     # 內六角圓柱頭 M×10；y＝螺絲頭座面，up=1 頭朝上（從上面鎖）
    k = {3: (5.5, 3., 2.5), 4: (7., 4., 3.)}[M]; q = Cylinder(k[0] / 2, k[1], align=(Align.CENTER, Align.CENTER, Align.MIN)) + Cylinder(M / 2, 10, align=(Align.CENTER, Align.CENTER, Align.MAX)); q -= Pos(0, 0, k[1] - .55 * M) * extrude(RegularPolygon(k[2] / 2, 6, major_radius=False), M)
    return Pos(x, y, z) * Rot(-90 * up, 0, 0) * q
def pcb():                                    # 板子外形＋高的零件（端子、保險絲高度為估計，用來留空間）
    s = rb(-80, 80, -50, 50, 3, 0, 1.6)
    for x, y in BH: s -= lc(x, y, 3.2, -1, 3)
    def b(x0, x1, y0, y1, h): nonlocal s; s += lb(x0 - 80, x1 - 80, 50 - y1, 50 - y0, 1.59, 1.6 + h)
    b(.6, 13.2, 44, 63.2, 18)
    for k in range(4): b(28.8 + 16 * k, 39.2 + 16 * k, .2, 9.8, 10); b(29.1 + 13 * k, 36.9 + 13 * k, 92.7, 99.8, 8.6); b(153, 160, 16.2 + 20 * k, 27.8 + 20 * k, 8.6)
    b(82.2, 93.8, 92.7, 99.8, 8.6); b(20.2, 39.8, 43.6, 48.4, 20); b(28.2, 38.9, 30.6, 41.3, 10.5); b(42.2, 52.9, 30.6, 41.3, 10.5); b(67.3, 77.6, 55.8, 67.2, 4); b(99.5, 108.7, .05, 8.2, 3.3)
    return OB(one(s))
LED = [(31.9 + 16 * k, 18) for k in range(4)] + [(28.3 + 16 * k, 20) for k in range(4)] + [(27 + 13 * k, 80) for k in range(4)] + [(35.4 + 13 * k, 78.2) for k in range(4)] + [(87.5, 60), (71.5, 38), (98, 40.4), (118.5, 38.4), (122.2, 38.4), (118.5, 80.4), (122.2, 80.4)]
EB = [-98., 98., 252., 340., -158., -100.]     # 電控箱（電源分配）預留的最大範圍：尺寸未定
json.dump(dict(max=EB, size_LWH=[EB[1] - EB[0], EB[5] - EB[4], EB[3] - EB[2]]), open(os.path.join(OUT, "ebox.json"), "w"))
(D1, n1), (D2, n2) = deck(YA, True, "IMU"), deck(YB, False, "TOP"); print("平台固定孔（M3，間距 10 mm）：第一層 %d 個、第二層 %d 個" % (n1, n2))
R = dict(E1_dock_PA6CF=dock(), E2_jetson_tray_PA6CF=tray(), E3_imu_deck_PA6CF=D1, E5_upper_deck_PA6CF=D2, E6_imu_clamp_PA6CF=clamp(), E4_board_stand_PA6CF=stand())
BP3 = [(lambda v: (v.X, v.Z))((PL.location * Pos(x, y, 0)).position) for x, y in BH]
SCR = dict(ref_scr_base=[(3, x, YD - 4, z, -1) for x, z in DK + FT], ref_scr_tray=[(4, x, Y2, z, 1) for x, z in SC] + [(4, x, Y1 + 4.2, z, -1) for x, z in PST], ref_scr_imu=[(4, x, YA + TP, z, 1) for x, z in PST] + [(4, x, YA, z, -1) for x, z in PSU] + [(3, x, YI + 7, z, 1) for x, z in IC], ref_scr_top=[(4, x, YB + TP, z, 1) for x, z in PSU], ref_scr_board=[(3, x, YL + 1.6, z, 1) for x, z in BP3])
NS = {M: sum(q[0] == M for v in SCR.values() for q in v) for M in (3, 4)}; print("內六角螺絲：M3×10 共 %d 顆、M4×10 共 %d 顆" % (NS[3], NS[4]))
REF = dict(**{k: Compound([shcs(*q) for q in v]) for k, v in SCR.items()}, ref_signal_board_v1=pcb(), ref_IMU_AGM610=imu, ref_jetson_envelope=jet, ref_dowels=Compound(dowel), ref_posts_low=post1, ref_posts_up=post2, ref_ebox_max=bx(*EB))
MARK = dict(mark_tray=Compound([q for s in MK2() for q in s.solids()]), mark_imu=Compound([q for s in MK3(YA + TP, "IMU") for q in s.solids()]), mark_top=Compound([q for s in MK3(YB + TP, "TOP") for q in s.solids()]), mark_dock=Compound([q for s in MK1() for q in s.solids()]))
for k, s in MARK.items(): export_stl(Pos(0, .03, 0) * s, os.path.join(OUT, "mesh", k + ".stl"), tolerance=.03, angular_tolerance=.15)
json.dump({k: [round(v.volume * 1.17e-3, 1)] for k, v in R.items()}, open(os.path.join(OUT, "mass_g.json"), "w"), indent=1); print({k: "%.0f g" % (v.volume * 1.17e-3) for k, v in R.items()})
DOWN = dict(E1_dock_PA6CF=(90, 0, 0), E2_jetson_tray_PA6CF=(90, 0, 0), E3_imu_deck_PA6CF=(90, 0, 0), E5_upper_deck_PA6CF=(90, 0, 0), E6_imu_clamp_PA6CF=(-90, 0, 0), E4_board_stand_PA6CF=(-90, 0, 0))
for k, s in {**R, **REF}.items():
    if k in R or k == "ref_signal_board_v1": export_step(s, os.path.join(OUT, "step", k + ".step"))
    export_stl(s, os.path.join(OUT, "mesh", k + ".stl"), tolerance=.03, angular_tolerance=.15)
    if k in DOWN: q = Rot(*DOWN[k]) * s; q = Pos(0, 0, -q.bounding_box().min.Z) * q; export_stl(q, os.path.join(OUT, "print", k + ".stl"), tolerance=.01, angular_tolerance=.1)

if QK: sys.exit()

# ---------- 檢查 ----------
def iv(a, b):
    v = a & b; return 0. if not v else sum(q.volume for q in v.solids())
def ov(a, b, m=0.): return all(getattr(a.min, c) - m < getattr(b.max, c) and getattr(b.min, c) - m < getattr(a.max, c) for c in "XYZ")
A = {**R, **REF}; BBX = {k: s.bounding_box() for k, s in A.items()}; bad = []; K = list(A)
SKIP = {("E1_dock_PA6CF", "ref_dowels")}
for i, a in enumerate(K):
    for b in K[i + 1:]:
        if (a, b) not in SKIP and ov(BBX[a], BBX[b]) and (v := iv(A[a], A[b])) > .05: bad.append((a, b, round(v, 2)))
print("新零件互相干涉", bad or 0); N = []
for e in json.load(open(os.path.join(CAD, "placement.json"), encoding="utf-8")):
    if e["grp"] == "電控" or e["file"].startswith(("A2_", "ball_RS", "HA_")): continue
    p = os.path.join(CAD, "parts", e["file"] + ".step")
    if not os.path.exists(p): continue
    s = import_step(p).moved(Location(Plane(origin=tuple(e["t"]), x_dir=tuple(e["ex"]), z_dir=tuple(e["ez"])))); N.append((e["file"] + "@" + e["grp"], s, s.bounding_box()))
hit = [(a, n, round(v, 2)) for a in K for n, s, b in N if ov(BBX[a], b) and (v := iv(A[a], s)) > .05]; print("和原本零件干涉", hit or 0)
TOP = ["E5_upper_deck_PA6CF", "ref_scr_top"]; MID = TOP + ["ref_posts_up", "E3_imu_deck_PA6CF", "ref_IMU_AGM610", "E6_imu_clamp_PA6CF", "ref_scr_imu"]; GRP = dict(第二層單獨拿=TOP, IMU層單獨拿=MID, 中間模組整組拿=MID + ["ref_posts_low", "E2_jetson_tray_PA6CF", "ref_jetson_envelope", "ref_scr_tray"], 訊號板單獨拿=["ref_signal_board_v1", "ref_scr_board"], 電控箱單獨拿=["ref_ebox_max"])      # 上蓋已打開，其他零件都留在原位
LID = lambda n: "lid" in n or "傳接球臂" in n      # 手臂座裝在上蓋上，打開時一起拿走
lift = {}
for g, mod in GRP.items():
    lift[g] = []
    for dy in range(4, 125, 10):
        for a in mod:
            s = Pos(0, dy, 0) * A[a]; b = s.bounding_box()
            for n, q, c in N + [(k, A[k], BBX[k]) for k in K if k not in mod]:
                if LID(n) or not ov(b, c): continue
                if (v := iv(s, q)) > .05: lift[g].append((dy, a, n, round(v, 1)))
print("往上取出碰撞", {k: v or 0 for k, v in lift.items()})
def drv(P, d, y, skip=()):      # 起子從正上方下去，會不會碰到別的零件
    return [(x, z, n) for x, z in P for q0 in [cy(x, z, d, y, 420)] for n, q, c in N + [(k, A[k], BBX[k]) for k in K if k not in skip] if not LID(n) and ov(q0.bounding_box(), c) and iv(q0, q) > .05]
up = tuple(MID + ["ref_posts_low"])
drive = dict(托盤M4=drv(SC, 7.4, Y2 + 4.1), IMU層M4=drv(PST, 7.4, YA + TP + 4.1), 第二層M4=drv(PSU, 7.4, YB + TP + 4.1), 訊號板M3=drv(BP3, 6, YL + 4.7), IMU壓板M3=drv(IC, 6, YI + 10.1, tuple(TOP)), Jetson=drv(JP, 5, PJ + 1.7, up)); print("起子碰撞", {k: v or 0 for k, v in drive.items()})
print("電控箱最大（前後×左右×高）%.0f × %.0f × %.0f mm，Jetson 接頭到前壁 %.0f mm" % (EB[1] - EB[0], EB[5] - EB[4], EB[3] - EB[2], BBX["ref_jetson_envelope"].min.X + 117))
FL = lambda s: Pos(0, 0, ZC) * Rot(0, 180, 0) * Pos(0, 0, -ZC) * s      # 繞托盤中心轉 180°＝裝反
print("裝反 180° 會卡到（mm³，>0 表示裝不進去）：托盤對定位銷 %.0f、IMU 層對柱子 %.0f、第二層對柱子 %.0f" % (iv(FL(R["E2_jetson_tray_PA6CF"]), REF["ref_dowels"]), iv(FL(D1), Compound([cy(x, z, 4, YA - 2, YA + TP + 2) for x, z in PST])), iv(FL(D2), Compound([cy(x, z, 4, YB - 2, YB + TP + 2) for x, z in PSU]))))
c = imu.center(); print("IMU 中心 (%.1f, %.1f, %.1f)" % (c.X, c.Y, c.Z)); m = dict(板子最高處到上蓋底=353 - BBX["ref_signal_board_v1"].max.Y, 板子底下走線高度=BBX["ref_signal_board_v1"].min.Y - YD, IMU壓板到第二層底=YB - BBX["E6_imu_clamp_PA6CF"].max.Y, 第一層可放高度=L2, 第二層可放高度=353 - YB - TP, Jetson頂到IMU層底=YA - BBX["ref_jetson_envelope"].max.Y, 板子到Jetson=BBX["ref_signal_board_v1"].min.Z - BBX["ref_jetson_envelope"].max.Z); print({k: round(v, 1) for k, v in m.items()})
wl = min(v.bounding_box().min.Z for n, q, c in N if "K1_box" in n for w in [q & bx(-55, 60, YL, YL + 12, 145, 180)] if w for v in w.solids()); m["端子到箱壁"] = wl - ZL - 100; print("訊號板兩側接線空間：靠箱壁 %.1f mm、靠 Jetson %.1f mm" % (m["端子到箱壁"], m["板子到Jetson"]))
def wires():      # 端子出線空間：每排端子沿板面往外 22 mm 的空間（線要能轉彎），看會不會碰到別的零件
    W = dict(十二伏輸出=lb(-51, 8, 50, 72, 3, 11), 五伏輸出=lb(-51, 14, -72, -50, 3, 10), CAN=lb(80, 105, -30, 34, 3, 10), 十二伏輸入=lb(-105, -80, -14, 7, 3, 16)); o = {}
    for k, v in W.items(): v = OB(v); b = v.bounding_box(); o[k] = [(n, round(iv(v, q))) for n, q, c in N + [(k, A[k], BBX[k]) for k in K if k != "ref_signal_board_v1"] if ov(b, c) and iv(v, q) > 1]
    return o
W_ = wires(); print("出線空間被佔", W_)
blk = 0
for x, y in LED:      # 從燈正上方往下看有沒有被擋住（上蓋打開）
    o = (PL.location * Pos(x - 80, 50 - y, 1.9)).position; ray = Pos(o.X, o.Y + 100, o.Z) * Rot(90, 0, 0) * Cylinder(.4, 198); ray = ray - bx(-200, 200, 0, o.Y + .8, -200, 200); blk += any(iv(ray, A[k]) > .02 for k in A)
print("燈 %d 顆，從正上方被擋住 %d 顆" % (len(LED), blk))
print("定位銷距離 %.1f mm，單邊間隙 0.05 時最大偏轉 %.3f°" % (math.dist(PA, PB), math.degrees(.1 / math.dist(PA, PB))))
json.dump(dict(self=bad, parts=hit, lift=lift, imu=[c.X, c.Y, c.Z], gaps=m, wires=W_, drive=drive, screws={"M3x10": NS[3], "M4x10": NS[4]}, holes=[n1, n2], led=len(LED), led_blocked=blk), open(os.path.join(OUT, "check.json"), "w", encoding="utf-8"), ensure_ascii=False)
