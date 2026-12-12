"""膝同軸扭簧 (方案 B1) 裝配概念 — 參數 + 檢核計算 (單一來源, render_blender.py / section.py 都讀這裡)

    python spring_asm.py > asm_out.md

座標 (左腿; 右腿對 XZ 平面鏡像):
  y_rel = 距機身側板外表面 (mm, 往外為正), 與 cad/v1/params.py 檔頭的側向堆疊同一套。
  膝座標系 = 小腿 body 原點 (膝軸上, y_rel 32.5), 軸 = +Y (往外)。
  角度 θ 在膝軸的垂直平面量: θ = 0 指向輪軸 (小腿往下), 點 = (R sinθ, -R cosθ) 對應 (x, z)。
  固定在大腿的東西, 換到小腿座標要 θ_shank = θ_thigh − flex (flex = −膝角, 伸直 0°, 蹲 154°)。

所有數字都是概念估算, 沒有詢價、沒有 FEA。
"""
import math

# ---------------------------------------------------------------- 既有 v1 幾何 (cad/v1/params.py, MJCF)
Y_SHANK_BODY = 32.5          # 小腿 body 原點的 y_rel (MJCF: thigh 0.202 + 0.0305 − 側板 0.200)
Y_SHANK_OUT = 44.0           # 小腿板外表面
Y_BOSS_OUT = 48.0            # 小腿膝軸承凸台外緣 (D46)
BOSS_D = 46.0
L_SHANK = 320.0              # 膝 → 輪軸
TIRE_R = 254.0
Y_TIRE_OUT = 160.3 + 25.0    # 輪胎外緣 (Y_WHEEL + 寬/2)
SHAFT_D = 20.0
FLEX_STOP = (37.8, 157.8)    # MJCF knee range −157.8..−37.8° → 伸直端 / 蹲深端限位
FLEX_FREE = 0.0              # 扭簧零點 = 腿伸直 (方案 1-2)
K_SPRING = 10.9              # N·m/rad (站高 734 補償 65 %, study.py)

# ---------------------------------------------------------------- 扭簧 (線徑 7 不變, 中徑 46 → 52 讓軸向變短)
WIRE_D = 7.0
COIL_DM = 52.0
E_STEEL = 206000.0
N_FREE = E_STEEL * WIRE_D ** 4 / (64 * COIL_DM * K_SPRING * 1000)      # 有效圈數
PITCH = WIRE_D + 0.05        # 密圈
LEG_R = COIL_DM / 2          # 兩腳都做「軸向腳」, 插在同半徑的孔裡
ARBOR_D = 34.0               # POM 心軸套外徑

# ---------------------------------------------------------------- 新零件 (y_rel, mm)
SEAT_Y = (Y_SHANK_OUT, Y_SHANK_OUT + 6.0)            # ① 彈簧座板 6061 t6, 鎖小腿外側 (中孔讓開 D46 凸台)
SEAT_HOLE_D = 47.0
COIL_Y0 = SEAT_Y[1] + 0.5                            # 第一圈貼座板
COLLAR_T = 10.0                                      # ④ 錨定環 7075, D 形孔吃膝軸削平
COLLAR_R = 33.0
LUG = dict(r0=28.0, r1=58.0, w=14.0)                 # 錨定環上的止擋凸耳 (大腿側)
STANDOFF_R = 48.0                                    # ⑤ 支柱 7075 Ø14 ×2 (小腿側), 同時當限位柱
STANDOFF_D = 14.0
PU_OD, PU_L = 24.0, 12.0                             # ⑥ PU 套 (Shore 90A) 套在支柱上, 與凸耳同平面
CAP_T = 6.0                                          # ⑦ 外蓋板 6061 t6 + 銅套 Ø20/26, 撐住膝軸外端
END_WASHER = (30.0, 3.0)                             # ⑧ 端蓋墊圈 + M8 低頭螺絲 (軸向定位)
END_SCREW_H = 4.0
SHAFT_BORE = 10.0                                    # ② 加長膝軸 Ø20 中空 Ø10 (減重)

# 角度 (度): 內腳 (小腿) 朝輪的方向; 凸耳掃過的 120° 置中在輪的對面 → 支柱 / 凸耳都離輪胎最遠
THETA_IN = 0.0


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def stop_geometry():
    """凸耳 (大腿座標) 角度、兩支支柱 (小腿座標) 角度。凸耳在兩個限位剛好碰到 PU 套。"""
    sweep_mid = 180.0
    theta_lug_t = sweep_mid + 0.5 * (FLEX_STOP[0] + FLEX_STOP[1])        # 大腿座標
    half_lug = math.degrees(math.atan2(LUG["w"] / 2, STANDOFF_R))
    half_pu = math.degrees(math.asin((PU_OD / 2) / STANDOFF_R))
    delta = half_lug + half_pu
    a_ext = theta_lug_t - FLEX_STOP[0] + delta       # 伸直端: 凸耳往 θ 大的方向碰支柱 A
    a_deep = theta_lug_t - FLEX_STOP[1] - delta      # 蹲深端: 碰支柱 B
    return theta_lug_t % 360, a_ext % 360, a_deep % 360, delta


def coil_turns(flex):
    """彎膝 = 繞緊 (圈數增加、直徑變小)。回傳 (圈數, 中徑)。"""
    n = N_FREE + (flex - FLEX_FREE) / 360.0
    return n, COIL_DM * N_FREE / n


def theta_out_thigh():
    """外腳在大腿座標的角度 (自由狀態總螺旋角 = N_FREE × 360, 螺旋方向: 沿 +y 角度遞減)。"""
    return (THETA_IN - N_FREE * 360.0) % 360.0


def coil_y1(flex):
    n, _ = coil_turns(flex)
    return COIL_Y0 + WIRE_D / 2 + n * PITCH + WIRE_D / 2          # 最後一圈外表面


def stack():
    """回傳 y_rel 堆疊 (以最緊 = 蹲到底的彈簧長度定錨定環位置)"""
    y_coil_max = coil_y1(FLEX_STOP[1])
    collar = (y_coil_max + 1.5, y_coil_max + 1.5 + COLLAR_T)
    cap = (collar[1] + 1.0, collar[1] + 1.0 + CAP_T)
    washer = (cap[1], cap[1] + END_WASHER[1])
    screw = (washer[1], washer[1] + END_SCREW_H)
    standoff = (SEAT_Y[1], cap[0])
    pu = (collar[0] + COLLAR_T / 2 - PU_L / 2, collar[0] + COLLAR_T / 2 + PU_L / 2)
    shaft_end = washer[0]
    return dict(seat=SEAT_Y, coil=(COIL_Y0, y_coil_max), collar=collar, cap=cap, washer=washer, screw=screw,
                standoff=standoff, pu=pu, arbor=(SEAT_Y[1] + 1.0, collar[0] - 1.0), shaft_ext=(Y_BOSS_OUT, shaft_end))


def masses():
    """每腿新增質量 (kg), 依零件體積估算。回傳 [(名稱, kg, 歸屬)]"""
    rho_st, rho_al, rho_pom, rho_pu = 7.85e-6, 2.81e-6, 1.41e-6, 1.2e-6
    s = stack()
    tot_turn = N_FREE + 0.4                                          # 兩腳 ≈ 0.4 圈等效
    spring = math.pi * COIL_DM * tot_turn * math.pi / 4 * WIRE_D ** 2 * rho_st
    collar = (math.pi * (COLLAR_R ** 2 - (SHAFT_D / 2) ** 2) + (LUG["r1"] - COLLAR_R) * LUG["w"]) * COLLAR_T * rho_al
    seat_area = math.pi * 36 ** 2 + 2 * (STANDOFF_R * 2 * 14) - math.pi * (SEAT_HOLE_D / 2) ** 2
    seat = seat_area * (SEAT_Y[1] - SEAT_Y[0]) * rho_al
    sl = s["standoff"][1] - s["standoff"][0]
    standoffs = 2 * math.pi * (STANDOFF_D / 2) ** 2 * sl * rho_al
    pu = 2 * math.pi * ((PU_OD / 2) ** 2 - (STANDOFF_D / 2) ** 2) * PU_L * rho_pu
    cap = (2 * STANDOFF_R * 26 + math.pi * 13 ** 2) * CAP_T * rho_al + 0.012          # + 銅套
    al = s["arbor"][1] - s["arbor"][0]
    arbor = math.pi * ((ARBOR_D / 2) ** 2 - (SHAFT_D / 2 + 0.25) ** 2) * al * rho_pom
    ext = s["shaft_ext"][1] - s["shaft_ext"][0] + 6
    shaft = math.pi * ((SHAFT_D / 2) ** 2 - (SHAFT_BORE / 2) ** 2) * ext * rho_st
    end = 0.025
    return [("③ 扭簧 (線徑 7, 中徑 52)", spring, "半大腿 / 半小腿"), ("④ 錨定環 + 凸耳 (7075)", collar, "大腿"),
            ("① 彈簧座板 (6061 t6)", seat, "小腿"), ("⑤ 支柱 Ø14 ×2 (7075)", standoffs, "小腿"),
            ("⑥ PU 套 ×2", pu, "小腿"), ("⑦ 外蓋板 + 銅套", cap, "小腿"), ("⑨ POM 心軸套", arbor, "大腿"),
            ("② 膝軸加長段 (鋼, Ø20/Ø10)", shaft, "大腿"), ("⑧ 端蓋墊圈 + 螺絲", end, "大腿")]


def tire_clearance():
    """新零件到輪胎 (輪軸在小腿座標 θ = 0, 距離 320) 的最小徑向距離。"""
    _, a_ext, a_deep, _ = stop_geometry()
    pts = []
    for a in (a_ext, a_deep):                       # 支柱 + PU 外緣
        for k in range(36):
            b = math.radians(k * 10)
            r = PU_OD / 2
            pts.append((STANDOFF_R * math.sin(math.radians(a)) + r * math.cos(b),
                        -STANDOFF_R * math.cos(math.radians(a)) + r * math.sin(b)))
    for k in range(360):                            # 座板中央圓盤 R36、扭簧外徑
        b = math.radians(k)
        pts.append((36 * math.sin(b), -36 * math.cos(b)))
    best = min(math.hypot(x, z + L_SHANK) for x, z in pts)
    return best - TIRE_R


def main():
    k = K_SPRING
    lug_t, a_ext, a_deep, delta = stop_geometry()
    s = stack()
    print("# 膝扭簧裝配概念 — 檢核計算 (spring_asm.py 輸出)\n")
    print("## 1. 扭簧\n")
    tq = [k * math.radians(f) for f in FLEX_STOP]
    sig = 32 * tq[1] * 1000 * 1.1 / (math.pi * WIRE_D ** 3)
    n0, dm0 = coil_turns(FLEX_STOP[0])
    n1, dm1 = coil_turns(FLEX_STOP[1])
    print(f"- k = {k} N·m/rad, 零點 = 腿伸直; 線徑 {WIRE_D:.0f}, 中徑 {COIL_DM:.0f} (外徑 {COIL_DM+WIRE_D:.0f}), 有效 {N_FREE:.2f} 圈")
    print(f"- 伸直端限位 flex {FLEX_STOP[0]}° → {tq[0]:.1f} N·m (預壓); 站高 700 (flex 91.6°) → {k*math.radians(91.6):.1f} N·m; 蹲深限位 {FLEX_STOP[1]}° → {tq[1]:.1f} N·m")
    print(f"- 最大彎應力 (Ki 1.1) {sig:.0f} MPa (SWP-B / SWOSC-V 容許 ≈ 1100)")
    print(f"- 繞緊後中徑 {dm1:.1f} → 內徑 {dm1-WIRE_D:.1f} mm; POM 心軸套 Ø{ARBOR_D:.0f} (≤ 0.9×內徑 = {0.9*(dm1-WIRE_D):.1f}) OK")
    print(f"- 彈簧本體長: 伸直端 {coil_y1(FLEX_STOP[0])-COIL_Y0:.1f} / 蹲深 {coil_y1(FLEX_STOP[1])-COIL_Y0:.1f} mm (原規格草案中徑 46 約 116 mm, 改 52 後變短、應力不變、重量相同)")
    print(f"- 旋向: 依本圖幾何, 彎膝要讓彈簧繞緊 → **左腿右旋、右腿左旋** (詢價前用實物轉向再確認一次)")
    print(f"- 外腳 (大腿側) 角度 θ = {theta_out_thigh():.1f}° (大腿座標), 內腳 (小腿側) θ = {THETA_IN:.0f}°, 兩腳都是軸向腳, 插在 R{LEG_R:.0f} 的孔\n")

    print("## 2. 止擋 (凸耳 + PU 套)\n")
    print(f"- 凸耳在大腿座標 θ = {lug_t:.1f}°, 在小腿座標掃過 {wrap(lug_t-FLEX_STOP[0]):.0f}° → {wrap(lug_t-FLEX_STOP[1]):.0f}° (120°, 置中在輪的對面)")
    print(f"- 支柱 A (伸直端) θ = {wrap(a_ext):.1f}°, 支柱 B (蹲深端) θ = {wrap(a_deep):.1f}°, R{STANDOFF_R:.0f}; 碰觸角差 {delta:.1f}° (凸耳半寬 + PU 半徑)")
    print(f"- 只有在 MJCF 關節限位 (flex {FLEX_STOP[0]} / {FLEX_STOP[1]}°) 才碰到, 正常工作範圍內 PU 不受力\n")

    print("## 3. 側向堆疊 (y_rel, mm, 距機身側板外表面)\n")
    print("| 零件 | y_rel 起 | y_rel 迄 |")
    print("|---|---|---|")
    names = dict(seat="① 彈簧座板", coil="③ 扭簧 (蹲深最長)", arbor="⑨ POM 心軸套", collar="④ 錨定環 + 凸耳", pu="⑥ PU 套",
                 standoff="⑤ 支柱", cap="⑦ 外蓋板 + 銅套", washer="⑧ 端蓋墊圈", screw="⑧ M8 低頭螺絲頭", shaft_ext="② 膝軸加長段")
    for key in ("seat", "coil", "arbor", "collar", "pu", "standoff", "cap", "washer", "screw", "shaft_ext"):
        a, b = s[key]
        print(f"| {names[key]} | {a:.1f} | {b:.1f} |")
    print(f"\n- 最外側 {s['screw'][1]:.1f} mm, 輪胎外緣 {Y_TIRE_OUT:.1f} mm → 整機寬度不變 (差 {Y_TIRE_OUT-s['screw'][1]:.1f} mm)")
    print(f"- 到輪胎最小徑向間隙 (支柱 PU 外緣 / 座板 R36): {tire_clearance():.1f} mm (小腿上的零件跟輪子相對固定, 全行程都一樣)\n")

    print("## 4. 受力 (靜態, 蹲深限位 = 最大扭力)\n")
    T = tq[1]
    F_leg = T / (LEG_R / 1000)
    s_ext = s["shaft_ext"]
    y_brg = 40.0                                     # 2×6804 中心約 y_rel 40
    y_load = s["collar"][0] + COLLAR_T / 2
    y_cap = s["cap"][0] + CAP_T / 2
    a = y_load - y_brg
    L = y_cap - y_brg
    b = L - a
    m_cant = F_leg * a / 1000
    m_ss = F_leg * a * b / L / 1000
    I_fac = 1 - (SHAFT_BORE / SHAFT_D) ** 4
    z = math.pi * SHAFT_D ** 3 / 32 * I_fac
    tau = 16 * T * 1000 / (math.pi * SHAFT_D ** 3 * I_fac)
    print(f"- 腳端力 = {T:.1f} N·m / R{LEG_R:.0f} = **{F_leg:.0f} N** (外腳推錨定環、內腳推座板, 方向相反)")
    print(f"- 膝軸扭轉 {T:.1f} N·m, Ø20/Ø10 中空: τ = {tau:.0f} MPa (鋼, OK); 扭力經 D 形削平傳回大腿 (C2 膝軸防轉)")
    print(f"- 膝軸彎曲: 若外端**沒有**外蓋板支撐 (懸臂 {a:.0f} mm) M = {m_cant:.0f} N·m → σ = {m_cant*1000/z:.0f} MPa (太高);"
          f" 有外蓋板 + 銅套 (簡支 {L:.0f} mm) M ≈ {m_ss:.1f} N·m → σ = {m_ss*1000/z:.0f} MPa")
    F_so = F_leg * a / L
    sl = s["standoff"][1] - s["standoff"][0]
    m_so = F_so / 2 * sl / 2 / 1000
    z_so = math.pi * STANDOFF_D ** 3 / 32
    print(f"- 外蓋板把約 {F_so:.0f} N 經 2 支支柱傳回小腿: 每支 {F_so/2:.0f} N, 兩端固定長 {sl:.0f} mm → M ≈ {m_so:.1f} N·m,"
          f" σ ≈ {m_so*1000/z_so:.0f} MPa (7075-T6 降伏 ≈ 500, OK)")
    print(f"- 這些力在「小腿 + 座板 + 支柱 + 外蓋 + 膝軸」裡自己閉合, 2×6804 膝軸承只多吃一小部分 (≈ {F_leg - F_so:.0f} N); 原方案說「純力偶不加軸承負載」要修正成「大部分在籠內閉合」\n")

    print("## 5. 新增質量 (每腿, 體積估算)\n")
    print("| 零件 | kg | 跟著誰動 |")
    print("|---|---|---|")
    ms = masses()
    th = sh = 0.0
    for n, kg, who in ms:
        print(f"| {n} | {kg:.3f} | {who} |")
        if who == "大腿":
            th += kg
        elif who == "小腿":
            sh += kg
        else:
            th += kg / 2
            sh += kg / 2
    print(f"| **合計** | **{th+sh:.2f}** | 大腿 {th:.2f} / 小腿 {sh:.2f} |")
    print(f"\n- ⚠ 模擬 (sim_check.py、`--knee-spring … 0.75`) 假設每腿 0.75 kg 全加在大腿; 實際裝配約 {th+sh:.2f} kg, 小腿佔 {sh:.2f}。"
          "站立扭力會比 9.9 N·m 再高一點, 重練前要把質量改成「大腿 + 小腿」兩段 (列在待辦)。")


if __name__ == "__main__":
    main()
