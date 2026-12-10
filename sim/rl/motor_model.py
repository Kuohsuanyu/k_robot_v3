"""RobStride RS04 / RS03 致動器模型: 扭力-轉速限制 + 相電流 + 母線 (電池) 電流估算。

參數來源
- K-Scale ksim  examples/kbot/robot/kbot-headless/metadata.json (actuator_type_to_metadata):
    robstride_04: max_torque 120, armature 0.04, frictionloss 0.2, max_velocity 17.488 rad/s
    robstride_03: max_torque 60,  armature 0.02, frictionloss 0.2, max_velocity 18.849 rad/s
  K-Bot 腿 PD: RS04 kp 150 / kd 8.7–24.7, soft_torque_limit 84 (= 0.7 × 120); RS03 soft 42
- K-Scale klab  exts/kbot/kbot/assets/kbot.py (IdentifiedActuatorCfg):
    effort_limit 120 / 60, velocity_limit 14, friction_static 0.8 N·m, activation_vel 0.1, friction_dynamic 0.02
- RobStride 規格表 (代理商頁面):
    RS04: 額定 40 N·m @ 167 rpm, 峰值 120 N·m, 空載 200 rpm, 額定相電流 27 Apk, 最大 90 Apk, 48 V
    RS03: 額定 20 N·m @ 180 rpm, 峰值 60 N·m,  空載 195 rpm, 額定相電流 12 Apk, 最大 43 Apk
- Kt 與 KBot 雙腿實測程式 (test_policy.py MOTOR_KT) 一致: RS04 120/90, RS03 60/43 (N·m / Apk)

估計值 (規格表沒有, 待電源供應器實測校正 → 報告 §4.4):
- 相電阻 R: 由額定點效率 85%、銅損占損失 70% 反推 → RS04 ≈ 0.08 Ω, RS03 ≈ 0.21 Ω
- 減速機 + 驅動器效率 0.90; 每顆驅動器待機 2 W
"""
from dataclasses import dataclass

import numpy as np

RPM = 2 * np.pi / 60


@dataclass(frozen=True)
class Motor:
    name: str
    tau_peak: float      # N·m
    tau_rated: float     # N·m
    w_rated: float       # rad/s, 額定扭力下的轉速
    w_noload: float      # rad/s, 48 V 空載
    i_peak: float        # A (相電流峰值)
    i_rated: float
    kt: float            # N·m / A
    r_phase: float       # Ω (估計)
    armature: float      # kg·m² (反射慣量, ksim)
    frictionloss: float  # N·m (ksim)

    def torque_limit(self, w, tau_cmd):
        """扭力上限: 低速 = 峰值; 高速被反電動勢壓低 (過 (w_rated, tau_rated) 到 (w_noload, 0) 的直線)。
        回生方向 (扭力與轉速反向) 不受反電動勢限制。"""
        k = self.tau_rated / (self.w_noload - self.w_rated)
        lim_motoring = np.clip(k * (self.w_noload - np.abs(w)), 0.0, self.tau_peak)
        motoring = tau_cmd * w > 0
        return np.where(motoring, lim_motoring, self.tau_peak)


RS04 = Motor("RS04", 120.0, 40.0, 167 * RPM, 200 * RPM, 90.0, 27.0, 120 / 90, 0.08, 0.04, 0.2)
RS03 = Motor("RS03", 60.0, 20.0, 180 * RPM, 195 * RPM, 43.0, 12.0, 60 / 43, 0.21, 0.02, 0.2)

# 致動器順序與 MJCF <actuator> 相同: hip_L, knee_L, wheel_L, hip_R, knee_R, wheel_R
MOTORS = (RS04, RS04, RS03, RS04, RS04, RS03)
LEG_OF = np.array([0, 0, 0, 1, 1, 1])        # 0 = 左腿, 1 = 右腿 (對應分電板 CH-L / CH-R)

V_BUS = 48.0
ETA = 0.90
P_IDLE = 2.0

_TPEAK = np.array([m.tau_peak for m in MOTORS])
_TRATED = np.array([m.tau_rated for m in MOTORS])
_KT = np.array([m.kt for m in MOTORS])
_R = np.array([m.r_phase for m in MOTORS])
_IPEAK = np.array([m.i_peak for m in MOTORS])


_K = np.array([m.tau_rated / (m.w_noload - m.w_rated) for m in MOTORS])
_W0 = np.array([m.w_noload for m in MOTORS])


def clip_torque(tau_cmd, w, scale=1.0, peak_frac=1.0):
    """依每顆馬達的扭力-轉速曲線限制扭力 (6 維向量; scale = 扭力上限縮放, 用於 domain randomization;
    peak_frac = 峰值扭力使用上限, 例如 0.8 → RS04 最多 96 N·m、RS03 最多 48 N·m, 留餘裕避免過熱)"""
    tp = _TPEAK * peak_frac
    lim_m = np.minimum(np.maximum(_K * (_W0 - np.abs(w)), 0.0), tp)
    lim = np.where(tau_cmd * w > 0, lim_m, tp) * scale
    return np.minimum(np.maximum(tau_cmd, -lim), lim)


def electrical(tau, w, v_bus=V_BUS):
    """tau: 馬達輸出扭力 (N·m), w: 輸出軸轉速 (rad/s), 皆 6 維。
    回傳 dict: i_phase (Apk), p_bus (W, 負 = 回充), i_bus (A), i_leg (A, 左/右腿), i_total"""
    tau = np.asarray(tau, float)
    w = np.asarray(w, float)
    i_ph = np.abs(tau) / _KT
    p_cu = 1.5 * _R * i_ph ** 2
    p_mech = tau * w
    p_bus = np.where(p_mech >= 0, p_mech / ETA, p_mech * ETA) + p_cu + P_IDLE
    i_bus = p_bus / v_bus
    i_leg = np.array([i_bus[LEG_OF == k].sum() for k in (0, 1)])
    return dict(i_phase=i_ph, p_bus=p_bus, i_bus=i_bus, i_leg=i_leg, i_total=float(i_bus.sum()),
                p_total=float(p_bus.sum()))


def bus_power(tau, w):
    """向量化版本 (任意前置維度, 最後一維 6): 每顆馬達從母線取用的功率 W (負 = 回充)"""
    p_mech = tau * w
    p_cu = 1.5 * _R * (tau / _KT) ** 2
    return np.where(p_mech >= 0, p_mech / ETA, p_mech * ETA) + p_cu + P_IDLE


def thermal_ratio(tau_rms):
    """RMS 扭力 / 額定扭力 (> 1 表示長時間會過熱)"""
    return np.asarray(tau_rms) / _TRATED


if __name__ == "__main__":
    for m in (RS04, RS03):
        print(m.name, "峰值扭力可用到", round(m.w_noload - m.tau_peak * (m.w_noload - m.w_rated) / m.tau_rated, 2), "rad/s")
    # 例: 站姿每條腿 髖 15 N·m / 膝 25 N·m 靜止, 輪 5 N·m
    e = electrical([15, 25, 5, 15, 25, 5], [0] * 6)
    print("靜止站立估計: 相電流", e["i_phase"].round(1), "Apk; 每腿母線", e["i_leg"].round(2), "A")
    e = electrical([43, 43, 10, 43, 43, 10], [1.0, 1.0, 0, 1.0, 1.0, 0])
    print("起身峰值估計: 每腿母線", e["i_leg"].round(2), "A, 總", round(e["i_total"], 1), "A")
