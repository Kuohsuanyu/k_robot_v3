"""停靠站架 → 推到前擋板 → 收腿(輪離地) → 起身 → 平衡 → 開走 (狀態機, 非 RL 基準)

用法 (mujoco_env):
    python dock_standup_demo.py            # 無畫面跑完, 印各階段結果, 存 log/dock_run.npz/.json (Blender 用)
    python dock_standup_demo.py --view     # MuJoCo 視窗觀看

流程 (座標: 站架中心 x=0, 機器人從 x=-2.4 開進來, 前方 = +x):
  APPROACH  平衡站姿 h=0.588 開到 x=-0.26 (機身前緣在導軌導入段後方)
  CROUCH    邊平衡邊蹲到 h=0.431 (機身底懸在座板上方 6 mm, 低於導軌頂 12 mm)
  GLIDE     平衡著 0.08 m/s 前進 0.26 m, 導入斜面+導軌修正橫向, 機身前緣頂到前擋板 = 到位
  SIT       平衡狀態下降碰座板 → 關平衡、收腿到 h=0.404 (d=150) → 輪子離地約 2 cm
  DOCKED    停靠 (關機/充電狀態)
  EXTEND    伸腿到輪子剛著地
  RISE      開 LQR, 依髖高排程增益, 0.424 → 0.588 起身離座
  BALANCE   原地平衡
  LEAVE     往前開 (機身底 0.50 m 高過前擋板 0.364 m, 腿跨在站架兩側)
註: 試過「坐在座板上用輪子推」與「LQR 平衡時壓著座板推」兩種, 前者輪子反力矩會把機身翹起,
    後者 LQR 要先往後滾才能前傾加速 (非最小相位) 但前傾被座板擋住 → 一路往後退; 懸空滑入最穩。
"""
import argparse
import math
import os
import sys

import numpy as np
import mujoco
import mujoco.viewer

from dock_scene import load_scene, SADDLE_TOP, STOP_X0
from wip_ctrl import (Robot, set_pose, contact_forces, wheel_ground_force, pitch_deg, TrajLog,
                      H_STAND, R_WHEEL)

HERE = os.path.dirname(os.path.abspath(__file__))
X_START, X_APPROACH = -2.4, -0.26     # 在導軌導入段後方蹲下, 讓導入斜面能修正 ±8 mm 橫向誤差
H_CONTACT = SADDLE_TOP + 0.086      # 機身底貼座板時的髖高 0.425
H_HOVER = H_CONTACT + 0.006         # 滑入時懸空 6 mm
H_DOCKED = 0.404
BOX_BOTTOM = 0.086           # 髖軸到機身底


PHASES = ["APPROACH", "CROUCH", "GLIDE", "SIT", "DOCKED", "EXTEND", "RISE", "BALANCE", "LEAVE"]


def smooth(a, b, s):
    s = min(1.0, max(0.0, s))
    s = s * s * (3 - 2 * s)
    return a + (b - a) * s


def run(view=False, y0=0.0, x_app=None, tag="dock_run", visual=True):
    x_app = X_APPROACH if x_app is None else x_app
    m = load_scene(dock=True, visual=visual)
    d = mujoco.MjData(m)
    set_pose(m, d, x=X_START, h=H_STAND, y=y0)
    rob = Robot(m, d)
    rob.start_standing(x=X_START, y=y0)
    base = m.body("base_link").id
    log = TrajLog(m, fps=30)
    res = {}
    phase, t0 = "APPROACH", 0.0
    h = H_STAND
    v_cmd = 0.0
    still = 0.0
    peak = dict(knee=0.0, hip=0.0, wheel=0.0)
    rows = []

    viewer = None
    if view:

        viewer = mujoco.viewer.launch_passive(m, d)

    def go(p):
        nonlocal phase, t0
        res[f"t_{p}"] = round(d.time, 2)
        phase, t0 = p, d.time

    T_END = 40.0
    while d.time < T_END:
        t = d.time - t0
        x_world = d.qpos[0]
        F_saddle = contact_forces(m, d, "dock_saddle", base)
        F_stop = contact_forces(m, d, "dock_stop", base)
        F_guide = contact_forces(m, d, "dock_guide", base) + contact_forces(m, d, "dock_lead", base)
        F_wheel = wheel_ground_force(m, d)

        if phase == "APPROACH":
            err = x_app - x_world
            v_target = float(np.clip(1.2 * err, -0.45, 0.45))
            v_cmd += float(np.clip(v_target - v_cmd, -0.6 * 0.002, 0.6 * 0.002))     # 0.6 m/s² 加速度限制
            rob.balance(h, v_cmd)
            if abs(err) < 0.005 and abs(rob.last["xd"]) < 0.02 and t > 2:
                v_cmd = 0.0
                go("CROUCH")
        elif phase == "CROUCH":
            h = smooth(H_STAND, H_HOVER, t / 3.0)
            rob.balance(h, 0.0)
            if t > 3.5:
                rob.reset_odom()
                go("GLIDE")
        elif phase == "GLIDE":
            # 機身底懸在座板上方 6 mm (仍低於導軌頂 12 mm → 左右被導軌限位), 平衡著以 0.08 m/s 前進,
            # 機身前緣頂到前擋板 (法向力 > 20 N) 後再推 0.3 s = 到位
            rob.balance(H_HOVER, smooth(0.0, 0.08, t / 0.6))
            if F_saddle > 0 and "touch_during_glide_N" not in res:
                res["touch_during_glide_N"] = round(F_saddle, 1)
            if F_stop > 20.0 or still > 0:            # 第一次頂到擋板後再推 0.3 s
                still += 0.002
            if still > 0.3:
                res["x_docked"] = round(x_world, 4)
                res["y_docked"] = round(d.qpos[1], 4)
                q = d.qpos[3:7]
                res["yaw_docked"] = round(math.degrees(math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))), 2)
                go("SIT")
        elif phase == "SIT":
            # 先在平衡狀態下降到碰座板, 之後關平衡、收腿 → 機身坐穩, 輪子離地
            if t < 0.4:
                h = smooth(H_HOVER, H_CONTACT - 0.002, t / 0.4)
                rob.balance(h, 0.02)
                h_sit0 = h
            else:
                h = smooth(H_CONTACT - 0.002, H_DOCKED, (t - 0.4) / 2.0)
                rob.legs(h, ki=0.0 if t < 1.2 else 3000.0)
                rob.wheel_speed(0.02, lim=3.0) if t < 0.8 else rob.wheels_off()
            if t > 3.0:
                go("DOCKED")
        elif phase == "DOCKED":
            rob.legs(H_DOCKED)
            rob.wheels_off()
            if t > 0.5 and "wheel_gap_mm" not in res:
                zw = 0.5 * (d.xpos[m.body("wheel_L").id][2] + d.xpos[m.body("wheel_R").id][2])
                res["wheel_gap_mm"] = round((zw - R_WHEEL) * 1000, 1)
                res["docked_pitch_deg"] = round(pitch_deg(d), 2)
                res["F_saddle_docked"] = round(F_saddle, 1)
            if t > 4.0:
                go("EXTEND")
        elif phase == "EXTEND":
            # 伸腿到輪子剛好著地
            h = smooth(H_DOCKED, H_CONTACT - 0.001, t / 1.5)
            rob.legs(h)
            rob.wheels_off(2.0)
            if t > 1.7:
                rob.reset_odom()
                go("RISE")
        elif phase == "RISE":
            h = smooth(H_CONTACT - 0.001, H_STAND, t / 3.0)
            rob.balance(h, 0.0)
            if "t_liftoff" not in res and F_saddle < 1.0 and t > 0.05:
                res["t_liftoff"] = round(d.time, 2)
            if t > 3.2:
                go("BALANCE")
        elif phase == "BALANCE":
            rob.balance(H_STAND, 0.0)
            if t > 2.5:
                go("LEAVE")
        elif phase == "LEAVE":
            v = smooth(0.0, 0.6, t / 1.5) if d.qpos[0] < 1.2 else 0.0
            rob.balance(H_STAND, v)
            if t > 6.0:
                break

        kt = rob.knee_torques()
        if phase in ("EXTEND", "RISE", "BALANCE"):
            peak["hip"] = max(peak["hip"], abs(kt[0]), abs(kt[2]))
            peak["knee"] = max(peak["knee"], abs(kt[1]), abs(kt[3]))
            peak["wheel"] = max(peak["wheel"], abs(rob.last.get("tL", 0)), abs(rob.last.get("tR", 0)))
        mujoco.mj_step(m, d)
        log.maybe(d, phase, h=float(d.qpos[2]), pitch=pitch_deg(d), Fs=F_saddle, Fw=F_wheel, Fstop=F_stop,
                  hipL=kt[0], kneeL=kt[1], tL=float(rob.last.get("tL", 0)))
        if int(round(d.time / 0.002)) % 10 == 0:
            rows.append((d.time, d.qpos[0], d.qpos[1], d.qpos[2], pitch_deg(d), F_saddle, F_wheel, F_stop, F_guide,
                         kt[0], kt[1], rob.last.get("tL", 0), PHASES.index(phase)))
        if viewer is not None:
            if int(round(d.time / 0.002)) % 10 == 0:
                viewer.sync()
            if not viewer.is_running():
                break
        if d.qpos[2] < 0.25 or abs(pitch_deg(d)) > 45:
            res["FAILED"] = f"倒了 phase={phase} t={d.time:.2f}"
            break

    res["final_phase"] = phase
    res["peak_torque_standup_Nm"] = {k: round(v, 1) for k, v in peak.items()}
    R = np.array(rows)
    os.makedirs(os.path.join(HERE, "log"), exist_ok=True)
    np.savetxt(os.path.join(HERE, "log", tag + ".csv"), R, delimiter=",", fmt="%.4f",
               header="t,x,y,z,pitch_deg,F_saddle,F_wheel,F_stop,F_guide,tau_hipL,tau_kneeL,tau_wheelL,phase",
               comments="")
    log.save(os.path.join(HERE, "log", tag + ".npz"), meta=dict(scene="dock", result=res))
    return res, R


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--sweep", action="store_true", help="橫向偏差 / 蹲下位置 掃描 (停靠重複性)")
    a = ap.parse_args()
    if a.sweep:
        print("y0[mm]  x_app[m]  結果     停靠 x[mm]  停靠 y[mm]  yaw[deg]")
        for x_app in (-0.04, -0.26):
            for y0 in (0.0, 0.003, -0.005, 0.008):
                r, _ = run(False, y0=y0, x_app=x_app, tag="sweep", visual=False)
                print(f"{y0*1000:+5.0f}   {x_app:+.2f}    {'失敗 ' + r['FAILED'] if 'FAILED' in r else 'OK':8s} "
                      f"{r.get('x_docked', float('nan'))*1000:+7.1f}   {r.get('y_docked', float('nan'))*1000:+7.1f}   {r.get('yaw_docked', float('nan')):+.2f}")
    else:
        res, R = run(a.view)
        for k, v in res.items():
            print(f"  {k}: {v}")
