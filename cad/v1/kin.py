"""腿部運動學 (平面, 機器人 x-z 座標, 髖軸 O 為原點)。

連桿方向用「從朝下開始, 繞機器人 +Y 轉 theta」表示: dir(theta) = (-sin, -cos)  (正 = 往後)。
平行四連桿 O-A-B-K:  A = O + c, B = K + c, c = R_CRANK * dir(theta_s + PSI0)
    → 小腿絕對角 theta_s = 曲柄(膝馬達)角 - PSI0, 與大腿角無關。
"""

import math
from params import L_THIGH, L_SHANK, R_CRANK, PSI0_DEG, TIRE_R


def dir_(theta_deg):
    t = math.radians(theta_deg)
    return (-math.sin(t), -math.cos(t))


def solve(xw=0.0, zw=None, d=None):
    """輪軸位置 (相對髖軸) → 各點與角度。給 d 時輪在髖正下方。膝朝後。"""
    if d is not None:
        xw, zw = 0.0, -d
    dd = math.hypot(xw, zw)
    th_w = math.degrees(math.atan2(-xw, -zw))
    c = (L_THIGH ** 2 + dd ** 2 - L_SHANK ** 2) / (2 * L_THIGH * dd)
    a = math.degrees(math.acos(max(-1.0, min(1.0, c))))
    th_t = th_w + a                      # 大腿 (髖馬達) 角
    K = tuple(L_THIGH * v for v in dir_(th_t))
    kv = (xw - K[0], zw - K[1])
    th_s = math.degrees(math.atan2(-kv[0], -kv[1]))   # 小腿絕對角
    th_c = th_s + PSI0_DEG                            # 曲柄 = 膝馬達輸出角 (相對機身)
    cv = tuple(R_CRANK * v for v in dir_(th_c))
    A = cv
    B = (K[0] + cv[0], K[1] + cv[1])
    knee_inner = 180.0 - abs(th_t - th_s) if abs(th_t - th_s) <= 180 else abs(th_t - th_s) - 180
    phi = (th_c - th_t + 180.0) % 360.0 - 180.0       # 曲柄與大腿夾角, 要遠離 0 / 180
    return dict(O=(0.0, 0.0), K=K, W=(xw, zw), A=A, B=B, d=dd,
                th_t=th_t, th_s=th_s, th_c=th_c, phi=phi, knee_inner=knee_inner,
                hip_h=-zw + TIRE_R if True else None)


def static_torques(m_leg_load_kg, sol, g=9.81):
    """輪子接地點只受垂直力 F (每腿支撐重量)。忽略腿自重。回傳 (髖, 膝) 馬達力矩 N.m。
    膝馬達經平行四連桿直接驅動小腿絕對角: tau_knee = F * (x_W - x_K)
    合力矩: tau_hip + tau_knee = F * (x_W - x_O)。"""
    F = m_leg_load_kg * g
    xK, xW = sol["K"][0], sol["W"][0]
    tau_k = F * (xW - xK) / 1000.0
    tau_total = F * (xW - 0.0) / 1000.0
    return tau_total - tau_k, tau_k


def coupler_force(tau_knee, sol):
    """連桿軸向力 (N): 曲柄力臂 = R_CRANK * |sin(phi)|"""
    return abs(tau_knee) / (R_CRANK / 1000.0 * abs(math.sin(math.radians(sol["phi"]))))
