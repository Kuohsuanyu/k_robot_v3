"""硬體規格 / 安全限制 — 單一來源。

採購清單、結構、軸承改了: 先改對應的來源, 再照 docs/06_硬體變更與重新訓練.md 重跑。

| 東西 | 來源 (改這裡) | 怎麼進模擬 |
|---|---|---|
| 質量 / 重心 / 慣量 / 外形 | SolidWorks 組合件 | urdf/tools: sw_extract → step2stl → gen_robot → URDF + MJCF + robot_summary.json |
| 腿幾何 (大小腿長、曲柄、連桿角) | cad/v1/params.py | 本檔直接讀 (R_CRANK, PSI0_DEG); gen_robot 也讀 |
| 馬達 (峰值 / 額定 / 轉速 / Kt / 電阻) | sim/rl/motor_model.py | 環境每 20 ms 依轉速限扭力、估電流 |
| 安全限制 (下面這些) | **本檔** | 環境獎勵、評估判定、影片儀表、串接過載判定都從這裡讀 |
"""
import math
import os
import sys

import numpy as np

_CAD = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "cad", "v1"))
if _CAD not in sys.path:
    sys.path.insert(0, _CAD)
import params as _P  # noqa: E402  (cad/v1/params.py: 只有常數)

# ---------------------------------------------------------------- 馬達使用規則 (使用者規定)
PEAK_FRAC = 0.8                 # 峰值扭力只用 80 %: RS04 96 N·m、RS03 48 N·m (平常在額定內, 熱代理在 jump_env)
LEG_TQ_SOFT = 60.0              # 腿扭力軟上限 N·m (跳躍環境: 超過平方懲罰); 硬上限 = 各階段 --tq-cap (= 實機驅動器扭力限制)
LEG_TQ_PEAK = 120.0 * PEAK_FRAC # 96 N·m (儀表 / 報表用)

# ---------------------------------------------------------------- 輪子負載 (每輪, 20 ms 平均)
WHEEL_FN_RATED = 500.0          # N, 平常上限 (靜止每輪 ≈ 155 N 的 3 倍); 超過扣分
WHEEL_FN_PEAK = 1000.0          # N, 短時峰值 (≈ 100 kg); 超過 = 過載

# ---------------------------------------------------------------- 電源
FUSE_A_PER_LEG = 15.0           # 分電板每腿保險絲 A (待電供實測定版; 原地跳 10 cm 已到 30 A)

# ---------------------------------------------------------------- 平行四連桿 (cad/v1/params.py)
R_CRANK = _P.R_CRANK / 1000.0   # m, 曲柄 = 搖桿
PSI0_DEG = _P.PSI0_DEG          # φ (曲柄與大腿夾角) = knee + PSI0
PHI_MIN_DEG = 30.0              # 機構限制 φ ∈ [30, 150] (gen_robot) → 膝機械限位 −157.8°
KNEE_LIMIT_DEG = PHI_MIN_DEG - PSI0_DEG
KNEE_MIN_DEG = KNEE_LIMIT_DEG + 5.8   # 蹲的下限 −152° (跳躍環境: 更深就扣分, 不撞限位)


def coupler_force(tau_knee, knee_deg):
    """連桿軸向力 N = 膝扭力 / (R_CRANK · |sin φ|) (numpy 可廣播)"""
    s = np.maximum(np.abs(np.sin(np.radians(np.asarray(knee_deg) + PSI0_DEG))), 0.05)
    return np.abs(tau_knee) / (R_CRANK * s)


# ---------------------------------------------------------------- 連桿孔軸承 (承受能力評估.md)
# warn = 訓練軟上限 / 報表「注意」; lim = 過載 (串接停止)
BEARINGS = {
    "6800x2": dict(c0=1680.0, warn=1120.0, lim=1680.0, txt="6800-2RS ×2, s0 1.5 / 1"),
    "HK1012": dict(c0=6800.0, warn=2267.0, lim=3400.0, txt="HK1012 滾針, s0 3 / 2"),
    "GE10C": dict(c0=21600.0, warn=3000.0, lim=3400.0, txt="GE 10 C 關節軸承 (本身 s0 ≥ 6), 受膝樞軸 2×6804 限制 s0 1.45 / 1.3"),
}
LINK_BEARING = "GE10C"          # 目前選用 (2026-12-11 使用者決定; CAD 待改)
LINK_BEARING_LEGACY = "HK1012"  # 舊 run 的 env_cfg 沒寫 cpl_soft 時的預設 (3 / 5 / 10 cm 階段用這個)
KNEE_PIVOT = dict(name="6804-2RS ×2", c0=2 * 2470.0)

# ---------------------------------------------------------------- 過載限制目標 (自動調權重, train.py --lagrange)
# 每個限制一個乘數: 「回合中出現過載」的比例高於目標就自動加重懲罰, 低於就放鬆。換硬體不用手調權重。
LAG_TARGET = dict(wheel=0.02,   # 回合內任一 20 ms 單輪力 > WHEEL_FN_PEAK 的比例
                  coupler=0.05) # 回合內連桿力峰值 > 軸承注意線 的比例 (= 連桿 p95 ≤ 注意線)
LAG_RANGE = (0.5, 20.0)         # 乘數上下限

# ---------------------------------------------------------------- 膝關節並聯彈簧 (選配, 模擬評估中)
# 大腿–小腿之間的扭簧 / 氣壓彈簧, 直接幫小腿撐體重 (不經過連桿):
#   站立時膝扭力 ≈ 32 N·m (RS04 額定 40 的約 80 %, 2026-12-12 Codex 核對), 蹲到 −152° ≈ 46 N·m 而連桿槓桿最差 → 彈簧在蹲最深時出力最大, 正好卸掉連桿力。
# 環境參數 knee_spring = [tau0, ref_deg, mass_kg]: 標稱站姿時的彈簧扭力 N·m、零扭力膝角 (自由長度, 接近伸直限位)、每腿附加質量
KNEE_SPRING_DEFAULT = [25.0, -40.0, 0.3]


def knee_spring_k(tau0, ref_deg, knee_nom_deg):
    """線性扭簧剛性 N·m/rad: 在標稱膝角出 tau0, 在 ref_deg 為 0"""
    return float(tau0) / math.radians(float(ref_deg) - float(knee_nom_deg))


def bearing_of(cfg):
    """某個 run 的 env_cfg (或 env kwargs) 用的是哪種連桿軸承: link_bearing > 由 cpl_soft 反查 > 舊預設 HK1012"""
    cfg = cfg or {}
    if cfg.get("link_bearing") in BEARINGS:
        return cfg["link_bearing"]
    if cfg.get("cpl_soft") is not None:
        for k, v in BEARINGS.items():
            if abs(v["warn"] - float(cfg["cpl_soft"])) < 1.0:
                return k
    return LINK_BEARING_LEGACY

# ---------------------------------------------------------------- 機器人本體 (自動, 由 SolidWorks 產生)
def robot_mass():
    import json
    p = os.path.normpath(os.path.join(_CAD, "..", "..", "urdf", "robot_summary.json"))
    return json.load(open(p, encoding="utf-8"))["total_mass_kg"]


def summary():
    b = BEARINGS[LINK_BEARING]
    return (f"整機 {robot_mass():.1f} kg · 峰值扭力 {PEAK_FRAC:.0%} · 輪 {WHEEL_FN_RATED:.0f}/{WHEEL_FN_PEAK:.0f} N · "
            f"連桿軸承 {LINK_BEARING} (注意 {b['warn']:.0f} / 過載 {b['lim']:.0f} N) · 曲柄 {R_CRANK * 1000:.0f} mm · "
            f"膝限位 {KNEE_LIMIT_DEG:.1f}° · 每腿保險絲 {FUSE_A_PER_LEG:.0f} A")


if __name__ == "__main__":
    print(summary())
    for k in (-117.08, KNEE_MIN_DEG, KNEE_LIMIT_DEG):
        print(f"knee {k:7.2f}°  φ {k + PSI0_DEG:5.1f}°  96 N·m → 連桿 {coupler_force(96.0, k):.0f} N")
