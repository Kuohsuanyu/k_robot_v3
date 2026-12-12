"""站高 / 膝並聯彈簧 / 連桿 方案比較 (純計算, 不動 CAD、不跑模擬)。

    python docs/方案_站高與膝彈簧/study.py          (任何有 python 的環境; 只用標準函式庫)

模型假設 (與 cad/v1/kin.py static_torques 相同):
  - 輪軸在髖正下方, 大腿 = 小腿 = 320 mm, 平行四連桿 → 膝馬達驅動小腿絕對角
  - 每腿等效負載 F = (整機 - 2 小腿 - 2 輪模組) g / 2 = 114.54 N (2026-12-12 Codex 核對)
  - τ_knee = F × 膝水平力臂, τ_hip ≈ -τ_knee (所以一個膝「相對角」彈簧同時卸掉髖和膝)
  - 落地吸能: 只算機構行程 (不含輪胎), 觸地時腿在站姿, 往下蹲到膝 -152° 為止
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
S = json.load(open(os.path.join(ROOT, "urdf", "robot_summary.json"), encoding="utf-8"))
L = S["links"]
M = S["total_mass_kg"]
M_UNSPRUNG = L["shank_L"]["mass_kg"] + L["shank_R"]["mass_kg"] + L["wheel_L"]["mass_kg"] + L["wheel_R"]["mass_kg"]
M_SPRUNG = M - M_UNSPRUNG
G = 9.81
F_LEG = M_SPRUNG * G / 2                # 每腿等效支撐力 N
LT = 0.320
R_TIRE = 0.254
R_CRANK = 0.055
PSI0 = 187.8
TRACK = 2 * (0.200 + 0.1603)            # 輪距 m (Y_SIDE + Y_WHEEL)
TQ_RATED = 40.0
Q_MIN = -152.0                          # 蹲最深 (hw.KNEE_MIN_DEG)
F_WHEEL_PEAK = 1000.0                   # hw.WHEEL_FN_PEAK


def q_of_d(d):            # 膝相對角 (deg, 0 = 伸直, 負 = 彎)
    return -(180.0 - 2 * math.degrees(math.asin(d / (2 * LT))))


def d_of_q(q):
    return 2 * LT * math.sin(math.radians(180.0 + q) / 2)


def arm(d):               # 膝水平力臂 m
    return math.sqrt(max(LT ** 2 - (d / 2) ** 2, 1e-9))


def tau_static(d):
    return F_LEG * arm(d)


def com_h(d):             # 整機重心高 m (近似: 各段質心在段中點)
    h = d + R_TIRE
    zb = h + L["base_link"]["com_m"][2]
    zt = h - d / 4
    zs = R_TIRE + d / 4
    m_t = 2 * L["thigh_L"]["mass_kg"]
    m_s = 2 * L["shank_L"]["mass_kg"]
    m_w = 2 * L["wheel_L"]["mass_kg"]
    return (L["base_link"]["mass_kg"] * zb + m_t * zt + m_s * zs + m_w * R_TIRE) / M


def drop_capacity(d0, tq_lim, spring_k=0.0, n=400):
    """觸地時站在 d0, 蹲到 Q_MIN 前能停下的最大落下高度 H (m)。
    每腿垂直力 F(x) = min((tq_lim + 彈簧扭力) / arm, 輪峰值)。能量: 2∫F dx = m_s g (H + s)"""
    d1 = d_of_q(Q_MIN)
    s = d0 - d1
    W = 0.0
    for i in range(n):
        x = d0 - (i + 0.5) * s / n
        tq = tq_lim + spring_k * math.radians(-q_of_d(x))
        W += 2 * min(tq / arm(x), F_WHEEL_PEAK) * s / n
    return W / (M_SPRUNG * G) - s, s


def coupler(tq_motor, d):
    phi = q_of_d(d) + PSI0
    return abs(tq_motor) / (R_CRANK * abs(math.sin(math.radians(phi)))), phi


def main():
    print(f"整機 {M:.3f} kg, 簧上 {M_SPRUNG:.2f} kg, 每腿等效 F = {F_LEG:.2f} N, 輪距 {TRACK*1000:.0f} mm\n")

    print("## 1. 站姿高度對照 (靜止、輪在髖正下方)\n")
    print("| 髖高 mm | d mm | 膝角 ° | 膝/髖扭力 N·m | % 額定 | φ ° | 連桿力 N | 重心高 mm | 側翻推力 N | 下蹲行程 mm | 可承受落下 cm (60 / 96 N·m) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for hh in (550, 588, 650, 700, 734, 750, 800, 854):
        d = hh / 1000 - R_TIRE
        tq = tau_static(d)
        cf, phi = coupler(tq, d)
        hc = com_h(d)
        f_tip = M * G * (TRACK / 2) / hc
        H60, s = drop_capacity(d, 60.0)
        H96, _ = drop_capacity(d, 96.0)
        print(f"| {hh} | {d*1000:.0f} | {q_of_d(d):.1f} | {tq:.1f} | {tq/TQ_RATED:.0%} | {phi:.1f} | {cf:.0f} | {hc*1000:.0f} | {f_tip:.0f} | {s*1000:.0f} | {H60*100:.0f} / {H96*100:.0f} |")

    print("\n## 2. 膝並聯彈簧 (大腿–小腿相對角, 線性, 零點 = 腿伸直)\n")
    print("理想重力補償 τ(q) = F·L·sin(|q|/2) 幾乎是 |q| 的直線 → 零點放在伸直, 一根線性彈簧就能在各種站高都補償。\n")
    for hh in (550, 734):
        d = hh / 1000 - R_TIRE
        qs = q_of_d(d)
        for alpha in (0.6, 0.75):
            k = alpha * tau_static(d) / math.radians(-qs)
            print(f"### 站高 {hh} mm, 補償 {alpha:.0%}: k = {k:.1f} N·m/rad ({k*math.pi/180:.3f} N·m/°)\n")
            print("| 膝角 ° | 髖高 mm | 靜態需求 | 彈簧 | 馬達剩下 | 腿懸空時馬達要抵抗 |")
            print("|---|---|---|---|---|---|")
            for q in (-30, -60, -90, qs, -120, -152):
                dd = d_of_q(q)
                ts = k * math.radians(-q)
                print(f"| {q:.0f} | {(dd+R_TIRE)*1000:.0f} | {tau_static(dd):.1f} | {ts:.1f} | {tau_static(dd)-ts:+.1f} | {ts:.1f} |")
            E = 0.5 * k * math.radians(-Q_MIN) ** 2
            H60, s = drop_capacity(d, 60.0, k)
            print(f"\n蹲到 {Q_MIN:.0f}° 彈簧儲能 {E:.0f} J/腿; 落下能力 (馬達 60 N·m + 彈簧) {H60*100:.0f} cm\n")
    # 舊預設 (hw.KNEE_SPRING_DEFAULT 25 N·m @ -117.08°, 零點 -40°)
    k_old = 25.0 / math.radians(-40 + 117.08)
    print(f"對照: 現行模擬預設彈簧 25 N·m@-117°, 零點 -40° → k = {k_old:.1f} N·m/rad;"
          f" 在 -60° 只出 {k_old*math.radians(20):.1f} N·m (站高時幾乎沒作用), -152° 出 {k_old*math.radians(112):.1f} N·m\n")

    d = 0.734 - R_TIRE
    k75 = 0.75 * tau_static(d) / math.radians(-q_of_d(d))
    k = 0.65 * tau_static(d) / math.radians(-q_of_d(d))     # 建議值 (Codex 審查 a332: 摘要數字要用同一根彈簧)
    print(f"## 3. 彈簧實作尺寸估算 (建議 k = 站高 734 補償 65% = {k:.1f} N·m/rad)\n")
    E = 0.5 * k * math.radians(-Q_MIN) ** 2
    tq_max = k * math.radians(-Q_MIN)
    # 同軸扭簧 (SWP-B, 容許彎應力 1100 MPa, Ki 1.1, D/d ≈ 6.5)
    for dw in (6.0, 7.0, 8.0):
        sig = 32 * tq_max * 1000 * 1.1 / (math.pi * dw ** 3)
        D = 6.5 * dw
        n = 206000 * dw ** 4 / (64 * D * k * 1000)
        mass = math.pi * D * n * math.pi / 4 * dw ** 2 * 7.85e-6
        print(f"- 同軸扭簧 線徑 {dw:.0f} mm, 中徑 {D:.0f}: 彎應力 {sig:.0f} MPa, {n:.1f} 圈, 軸向長 ≈ {(n+1)*dw:.0f} mm, 鋼 {mass:.2f} kg/腿")
    # 線性彈簧 + 曲柄/凸輪 力臂 r (等效扭簧: 力 = τ/r, 行程 = r·Δq)
    for r in (0.030, 0.045, 0.060):
        print(f"- 直線彈簧, 有效力臂 {r*1000:.0f} mm: 最大力 {tq_max/r:.0f} N, 全行程 {r*math.radians(-Q_MIN)*1000:.0f} mm, 線性剛性 {k/r**2/1000:.1f} N/mm")
    print(f"- 儲能 {E:.0f} J/腿 → 壓縮彈簧鋼最少 ≈ {E/1.55e6*7.85e6/1000:.2f} kg, 扭簧鋼最少 ≈ {E/0.73e6*7.85e6/1000:.2f} kg (能量密度 τ²/4G vs σ²/8E)\n")

    print("## 4. 連桿力 (固定膝角 + 固定總需求扭力的靜態估算; 有彈簧時馬達只出差額; 彈簧直接作用在膝軸, 不經連桿)\n")
    print("⚠ 這是固定角度、固定總扭力的比較, 不是落地動態峰值 (動態要等重練後的落地模擬)。\n")
    for name, kk in ((f"建議 65% (k {k:.1f})", k), (f"對照 75% (k {k75:.1f})", k75)):
        print(f"### 彈簧 {name}\n")
        print("| 膝角 ° | φ ° | 需要總扭力 | 彈簧 | 馬達 | 連桿力 R55 / R70 N | 無彈簧連桿力 R55 / R70 N | 減少 (R55) |")
        print("|---|---|---|---|---|---|---|---|")
        for q, need in ((-83, 24.2), (-120, 60.0), (-140, 60.0), (-152, 60.0)):
            phi = q + PSI0
            ts = kk * math.radians(-q)
            mot = need - ts
            f = lambda t, rc: abs(t) / (rc * abs(math.sin(math.radians(phi))))
            print(f"| {q} | {phi:.1f} | {need:.1f} | {ts:.1f} | {mot:.1f} | {f(mot,0.055):.0f} / {f(mot,0.070):.0f} | {f(need,0.055):.0f} / {f(need,0.070):.0f} | {1-abs(mot)/need:.0%} |")
        print()

    print("## 5. 彈簧 / 重力需求比 (靜態, 只看扭力比; 斷電後怎麼動 = 未驗證, 要用停用致動器的模擬)\n")
    print("比值 < 100 %: 重力比彈簧大, 不出力時腿會往彎的方向走; > 100 %: 彈簧會把腿往伸直推。\n")
    print("| 髖高 mm | 膝角 ° | 重力需求 N·m | 65% 彈簧 N·m / 比值 | 75% 彈簧 N·m / 比值 |")
    print("|---|---|---|---|---|")
    for hh in (431, 550, 700, 734, 800):
        dd = hh / 1000 - R_TIRE
        q = q_of_d(dd)
        need = tau_static(dd)
        a, b = k * math.radians(-q), k75 * math.radians(-q)
        print(f"| {hh} | {q:.0f} | {need:.1f} | {a:.1f} / {a/need:.0%} | {b:.1f} / {b/need:.0%} |")
    w = (M_SPRUNG + 2 * 0.75) / M_SPRUNG
    print(f"\n註: 每腿加 0.75 kg 彈簧 + 夾環後重力需求 ×{w:.3f} (+{w-1:.1%}), 比值要再除以這個數; 彈簧剛度公差 ±10 % 要另外加減"
          f" (75 % 方案坐姿: 剛度 +10 % → {1.1*k75*math.radians(-q_of_d(0.431-R_TIRE))/tau_static(0.431-R_TIRE):.0%}, 再算進重量 → "
          f"{1.1*k75*math.radians(-q_of_d(0.431-R_TIRE))/tau_static(0.431-R_TIRE)/w:.0%})。")

if __name__ == "__main__":
    main()
