"""組合件擺放計算 (SW 組合件座標: X = 機器人往後, Y = 上, Z = 機器人左; 單位 mm)。

python asm_layout.py [d] [side]   → 印出每個零件的 originMm / rotation (asm_insert 用)
側向位置 (左腿, 實測 RS04 輸出盤凸出外殼前面 0.5 mm 後的實際堆疊):
    2026-12-09 起機身加寬 (3030 直立箱, 寬 400), 整條腿往外移 DZ = 55 mm; 下列為舊數字, 程式內已加 DZ
    側板 139..145, 髖 RS04 前面 139 (輸出朝外, 本體在機身內), 輸出盤面 139.5
    大腿 147..159 (凸台 139.5..147), 連桿 165..175, 曲柄 176.5..184.5 (凸台到 187.5)
    膝 RS04 前面 188 / 背面 227, 支架 227..235, 小腿 177.5..189.5 (凸台到 193.5)
    RS03 鋁管 8x1 + PA-CF 罩殼 189.5..248.6, 固定環 248.6..256.6, RS03 輸出面 251.1
    碟片轉接座 凸台 251.1..258.6 + 法蘭 258.6..264.6, 碟片 264.6..266.4, 花鼓碟片座面 266.4, 輪胎中心 305.8
"""
import json, math, sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
from params import *
import kin
from sw_geom import yoke_so_sw

DZ = 55.0              # 機身加寬後腿外移量 (Y_SIDE 145 → 200)
Z_SIDE = 145.0 + DZ
Z_HIP_FRONT = 139.0 + DZ
Z_THIGH = 147.0 + DZ
Z_COUP = 165.0 + DZ
Z_CRANK = 176.5 + DZ
Z_KNEE_FRONT = 188.0 + DZ
Z_YOKE = 227.0 + DZ
Z_SHAFT = 144.0 + DZ
Z_SLEEVE = 159.0 + DZ
Z_SHANK = 177.5 + DZ
Z_RS03_SO = 189.5 + DZ
Z_RING = 248.6 + DZ
Z_RS03_EAR = 248.6 + DZ
Z_ADP = 251.1 + DZ          # 碟片轉接座 (RS03 輸出面)
Z_ROTOR = 264.6 + DZ
Z_HUB = 266.4 + DZ          # 花鼓碟片座面 = 輪圈/輻條/外胎零件原點


def asm_xy(p):              # 機器人 (x 前, z 上) → 組合件 (X 後, Y 上)
    return (-p[0], p[1])


def rz(deg):
    return {"axis": [0, 0, 1], "angleDeg": round(deg, 4)}


def rz_ry180(phi):          # 先繞 Y 轉 180 (翻面), 再繞 Z 轉 phi
    h = math.radians(phi) / 2
    return {"axis": [round(-math.sin(h), 6), round(math.cos(h), 6), 0], "angleDeg": 180}


def rot2(v, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return (v[0] * c - v[1] * s, v[0] * s + v[1] * c)


def layout(d=D_NOM):
    s = kin.solve(d=d)
    tt, ts, tc = s["th_t"], s["th_s"], s["th_c"]
    K, A, B, W = (asm_xy(s[k]) for k in ("K", "A", "B", "W"))
    L = []

    def add(name, path, xy, z, rot=None, parent=None, joint=None):
        L.append(dict(name=name, path=path, origin=[round(xy[0], 4), round(xy[1], 4), z],
                      rotation=rot, parent=parent, joint=joint))

    add("side", "body_side_plate_L.SLDPRT", (0, 0), Z_SIDE)
    add("hip_main", "motors/RS04_MAIN.SLDPRT", (0, 0), Z_HIP_FRONT, rz_ry180(0), "side")
    add("hip_horn", "motors/RS04_HORN.SLDPRT", (0, 0), Z_HIP_FRONT, rz_ry180((15 + tt) % 120), None, "hip")
    add("thigh", "thigh.SLDPRT", (0, 0), Z_THIGH, rz(tt), "hip_horn")
    for i, (x, y) in enumerate(yoke_so_sw()):
        add(f"yso{i}", "hardware/tube_al_12x2_L82.SLDPRT", (x, y), Z_SIDE, None, "side")   # 鋁管 12x2 + M6 貫穿螺栓
    add("knee_shroud", "knee_shroud_pacf.SLDPRT", (0, 0), Z_SIDE, None, "side")   # PA-CF C 形包覆, 三管穿過
    add("yoke", "knee_yoke.SLDPRT", (0, 0), Z_YOKE, None, "side")
    add("knee_main", "motors/RS04_MAIN.SLDPRT", (0, 0), Z_KNEE_FRONT, None, "yoke")
    add("knee_horn", "motors/RS04_HORN.SLDPRT", (0, 0), Z_KNEE_FRONT, rz(tc - 45), None, "knee")
    add("crank", "crank.SLDPRT", (0, 0), Z_CRANK, rz(tc), "knee_horn")
    add("shaft", "knee_shaft.SLDPRT", K, Z_SHAFT, rz(tt), "thigh")
    add("sleeve", "hardware/knee_sleeve_26x20x18.5.SLDPRT", K, Z_SLEEVE, None, "shaft")
    add("shank", "shank.SLDPRT", K, Z_SHANK, rz(ts), None, "knee_rev")
    add("brgK1", "hardware/bearing_6804_20x32x7.SLDPRT", K, Z_SHANK, None, "shank")
    add("brgK2", "hardware/bearing_6804_20x32x7.SLDPRT", K, Z_SHANK + 9, None, "shank")
    add("coupler", "coupler.SLDPRT", A, Z_COUP, rz(tt), None, "coupler")
    add("pinA", "hardware/pin_A_D10x21.SLDPRT", A, 164.0 + DZ, None, "crank")
    add("pinB", "hardware/pin_B_D10x25.SLDPRT", B, 164.5 + DZ, None, "shank")
    for i, (xy, z) in enumerate([(A, 164.25 + DZ), (A, 170.75 + DZ), (B, 164.25 + DZ), (B, 170.75 + DZ)]):
        add(f"brgP{i}", "hardware/bearing_6800_10x19x5.SLDPRT", xy, z, None, "coupler")
    add("shim", "hardware/shim_14x10x1.25.SLDPRT", B, 175.9 + DZ, None, "shank")
    for i, a in enumerate([0, 90, 180, 270]):
        off = rot2((58 * math.cos(math.radians(a)), 58 * math.sin(math.radians(a))), ts)
        add(f"rso{i}", "hardware/tube_al_8x1_L59.1.SLDPRT", (W[0] + off[0], W[1] + off[1]), Z_RS03_SO, None, "shank")
    add("shroud", "rs03_shroud_pacf.SLDPRT", W, Z_RS03_SO, rz(ts - 45), "shank")   # PA-CF 罩殼, 出線窗對 RS03 接頭
    add("ring", "rs03_mount_ring.SLDPRT", W, Z_RING, rz(ts), "shank")
    add("rs03_main", "motors/RS03_MAIN.SLDPRT", W, Z_RS03_EAR, rz_ry180(ts + 45), "ring")
    add("rs03_horn", "motors/RS03_HORN.SLDPRT", W, Z_RS03_EAR, rz_ry180(ts + 45), None, "wheel")
    add("adapter", "wheel_disc_adapter.SLDPRT", W, Z_ADP, rz(ts + 45), "rs03_horn")
    add("rotor", "hardware/disc_rotor_160_6bolt.SLDPRT", W, Z_ROTOR, rz(ts + 45), "adapter")
    add("hub", "envelopes/hub_disc_front_env.SLDPRT", W, Z_HUB, rz(ts + 45), "adapter")
    for n in ("wheel_rim_406", "wheel_spokes_28", "wheel_tire_20x1.95"):
        add(n.split("_")[1], n + ".SLDPRT", W, Z_HUB, rz(ts + 45), "adapter")
    return s, L


def layout_R(d=D_NOM):
    """右腿: 有左右手之分的零件用 *_R (對前基準面鏡射, 零件 Z 變成朝 -Z = 往右外側);
    對稱零件/馬達/花鼓 用原檔, 以旋轉擺到鏡像位置 (z → -z)。"""
    s = kin.solve(d=d)
    tt, ts, tc = s["th_t"], s["th_s"], s["th_c"]
    K, A, B, W = (asm_xy(s[k]) for k in ("K", "A", "B", "W"))
    L = []

    def add(name, path, xy, z, rot=None, parent=None, joint=None):
        L.append(dict(name=name, path=path, origin=[round(xy[0], 4), round(xy[1], 4), z],
                      rotation=rot, parent=parent, joint=joint))

    add("side", "body_side_plate_R.SLDPRT", (0, 0), -Z_SIDE)
    add("hip_main", "motors/RS04_MAIN.SLDPRT", (0, 0), -Z_HIP_FRONT, rz(-6), "side")
    add("hip_horn", "motors/RS04_HORN.SLDPRT", (0, 0), -Z_HIP_FRONT, rz(tt - 45), None, "hip")
    add("thigh", "thigh_R.SLDPRT", (0, 0), -Z_THIGH, rz(tt), "hip_horn")
    for i, (x, y) in enumerate(yoke_so_sw()):
        add(f"yso{i}", "hardware/tube_al_12x2_L82.SLDPRT", (x, y), -Z_YOKE, None, "side")
    add("knee_shroud", "knee_shroud_pacf.SLDPRT", (0, 0), -Z_YOKE, None, "side")
    add("yoke", "knee_yoke_R.SLDPRT", (0, 0), -Z_YOKE, None, "side")
    add("knee_main", "motors/RS04_MAIN.SLDPRT", (0, 0), -Z_KNEE_FRONT,
        {"axis": [0.99863, 0.052336, 0], "angleDeg": 180}, "yoke")   # 接頭朝前 (186°), 對 yoke 前缺口
    add("knee_horn", "motors/RS04_HORN.SLDPRT", (0, 0), -Z_KNEE_FRONT, rz_ry180((15 + tc) % 120), None, "knee")
    add("crank", "crank_R.SLDPRT", (0, 0), -Z_CRANK, rz(tc), "knee_horn")
    add("shaft", "knee_shaft.SLDPRT", K, -Z_SHAFT, rz_ry180(tt), "thigh")
    add("sleeve", "hardware/knee_sleeve_26x20x18.5.SLDPRT", K, -(Z_SLEEVE + 18.5), None, "shaft")
    add("shank", "shank_R.SLDPRT", K, -Z_SHANK, rz(ts), None, "knee_rev")
    add("brgK1", "hardware/bearing_6804_20x32x7.SLDPRT", K, -(Z_SHANK + 7), None, "shank")
    add("brgK2", "hardware/bearing_6804_20x32x7.SLDPRT", K, -(Z_SHANK + 16), None, "shank")
    add("coupler", "coupler.SLDPRT", A, -(Z_COUP + COUP_T), rz(tt), None, "coupler")
    add("pinA", "hardware/pin_A_D10x21.SLDPRT", A, -185.0 - DZ, None, "crank")
    add("pinB", "hardware/pin_B_D10x25.SLDPRT", B, -189.5 - DZ, None, "shank")
    for i, (xy, z) in enumerate([(A, 169.25 + DZ), (A, 175.75 + DZ), (B, 169.25 + DZ), (B, 175.75 + DZ)]):
        add(f"brgP{i}", "hardware/bearing_6800_10x19x5.SLDPRT", xy, -z, None, "coupler")
    add("shim", "hardware/shim_14x10x1.25.SLDPRT", B, -177.15 - DZ, None, "shank")
    for i, a in enumerate([0, 90, 180, 270]):
        off = rot2((58 * math.cos(math.radians(a)), 58 * math.sin(math.radians(a))), ts)
        add(f"rso{i}", "hardware/tube_al_8x1_L59.1.SLDPRT", (W[0] + off[0], W[1] + off[1]), -Z_RING, None, "shank")
    add("shroud", "rs03_shroud_pacf.SLDPRT", W, -Z_RING, rz(ts - 45), "shank")
    add("ring", "rs03_mount_ring.SLDPRT", W, -(Z_RING + RING_T), rz(ts), "shank")
    add("rs03_main", "motors/RS03_MAIN.SLDPRT", W, -Z_RS03_EAR, rz(ts + 225), "ring")
    add("rs03_horn", "motors/RS03_HORN.SLDPRT", W, -Z_RS03_EAR, rz(ts + 225), None, "wheel")
    # 右側: 實際組合件裡轉接座/碟片/花鼓/輪是用 asm_component_move 以「繞面內軸 180°」翻面擺放, 原點 z 取負
    add("adapter", "wheel_disc_adapter.SLDPRT", W, -Z_ADP, rz_ry180(ts + 105), "rs03_horn")
    add("rotor", "hardware/disc_rotor_160_6bolt.SLDPRT", W, -Z_ROTOR, rz_ry180(ts + 105), "adapter")
    add("hub", "envelopes/hub_disc_front_env.SLDPRT", W, -Z_HUB, rz_ry180(ts + 105), "adapter")
    for n in ("wheel_rim_406", "wheel_spokes_28", "wheel_tire_20x1.95"):
        add(n.split("_")[1], n + ".SLDPRT", W, -Z_HUB, rz_ry180(ts + 105), "adapter")
    return s, L


if __name__ == "__main__":
    d = float(sys.argv[1]) if len(sys.argv) > 1 else D_NOM
    side = sys.argv[2] if len(sys.argv) > 2 else "L"
    s, L = (layout_R if side == "R" else layout)(d)
    print("th_t %.3f th_s %.3f th_c %.3f  K %s A %s B %s" % (s["th_t"], s["th_s"], s["th_c"],
          asm_xy(s["K"]), asm_xy(s["A"]), asm_xy(s["B"])))
    for c in L:
        print(json.dumps(c, ensure_ascii=False))
