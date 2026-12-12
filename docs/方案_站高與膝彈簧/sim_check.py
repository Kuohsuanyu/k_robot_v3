"""MuJoCo 核對: 不同站高 × 有無膝彈簧, LQR 平衡站 4 s, 取最後 1 s 的髖/膝馬達平均扭力。
純模擬 (不連硬體)。conda mujoco_env:
    python docs/方案_站高與膝彈簧/sim_check.py
彈簧 = MuJoCo 關節彈簧, 零點 = 腿伸直 (膝 0°), k 依站高 734 mm 補償 65% / 75% (study.py 第 2 節)。
另外量「坐姿」髖高 431 mm (停靠站架) 時彈簧佔需求的比例。
"""
import math
import os
import sys

import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.normpath(os.path.join(HERE, "..", "..", "sim", "mujoco")))
from load_model import load  # noqa: E402
import wip_ctrl as W  # noqa: E402

K_SPRINGS = (10.9, 12.6)   # N·m/rad (study.py: 站高 734 補償 65% / 75%)
SPRING_KG = 0.75           # 每腿扭簧 (線徑 7, k 10.9 約 0.67 kg, study.py 第 3 節) + 夾環, 加在大腿 (Codex 審查 a332)


def run(h, k_spring, T=4.0):
    m = load(visual=False)
    if k_spring:
        for s in "LR":
            j = m.joint("knee_" + s).id
            m.jnt_stiffness[j] = k_spring
            m.qpos_spring[m.jnt_qposadr[j]] = 0.0
            m.body_mass[m.body("thigh_" + s).id] += SPRING_KG
    d = mujoco.MjData(m)
    mujoco.mj_setConst(m, d)    # 改了質量 → 重算衍生常數
    r = W.Robot.__new__(W.Robot)
    r.m, r.d = m, d
    r.gs = W.GainSchedule(m, np.linspace(0.395, 0.82, 18))
    r.ids = {n: m.actuator(n).id for n in ("hip_L", "knee_L", "wheel_L", "hip_R", "knee_R", "wheel_R")}
    r.jq = {n: m.jnt_qposadr[m.joint(n).id] for n in ("hip_L", "knee_L", "hip_R", "knee_R", "wheel_L", "wheel_R")}
    r.jv = {n: m.jnt_dofadr[m.joint(n).id] for n in ("hip_L", "knee_L", "hip_R", "knee_R", "wheel_L", "wheel_R")}
    r.x = r.x_ref = 0.0
    r.last = {}
    r.iq = {k: 0.0 for k in ("hL", "kL", "hR", "kR")}
    W.set_pose(m, d, h=h, xw=r.gs.wheel_x(h))
    n = int(T / m.opt.timestep)
    acc = []
    for i in range(n):
        r.balance(h)
        mujoco.mj_step(m, d)
        if i * m.opt.timestep >= T - 1.0:
            acc.append([d.actuator_force[r.ids[k]] for k in ("hip_L", "knee_L", "hip_R", "knee_R")])
    a = np.array(acc)
    hz = d.xpos[m.body("base_link").id][2] if False else d.qpos[2]
    tilt = math.degrees(abs(r.last["phi"]))
    return np.abs(a).mean(0), hz, tilt


def main():
    print(f"timestep {load(visual=False).opt.timestep}, 彈簧 k = {K_SPRINGS} N·m/rad (零點 0°), 有彈簧時每腿大腿 +{SPRING_KG} kg")
    print("| 髖高 mm | 彈簧 | 髖 L/R N·m | 膝 L/R N·m | 最大 % 額定 | 實際髖高 mm | 機身傾角 ° |")
    print("|---|---|---|---|---|---|---|")
    for h in (0.431, 0.550, 0.588, 0.650, 0.700, 0.734, 0.780):
        for k in (0.0,) + K_SPRINGS:
            t, hz, tilt = run(h, k)
            print(f"| {h*1000:.0f} | {k if k else '無'} | {t[0]:.1f} / {t[2]:.1f} | {t[1]:.1f} / {t[3]:.1f} | {t.max()/40:.0%} | {hz*1000:.0f} | {tilt:.2f} |")


if __name__ == "__main__":
    main()
