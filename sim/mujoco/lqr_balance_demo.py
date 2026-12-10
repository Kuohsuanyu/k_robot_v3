"""基準控制器 (非 RL): 腿用 PD 固定在站姿, 輪子用 LQR 做輪式倒單擺平衡 + 前後速度追蹤 + 轉向。
目的: 1) 驗證模型/質量/致動器是合理的  2) 之後 RL 的比較基準  3) 實機第一階段可以先上這個

用法 (mujoco_env):
    python lqr_balance_demo.py            # 跑腳本情境並印出結果 (無畫面)
    python lqr_balance_demo.py --view     # 開 MuJoCo 視窗看 (鍵盤: 方向鍵 ↑↓ 前後, ←→ 轉向)
"""
import argparse
import math
import sys

import numpy as np
import mujoco
import mujoco.viewer
from scipy.linalg import solve_continuous_are

from load_model import load

R_WHEEL = 0.254
LEG_KP, LEG_KD = 400.0, 12.0
X_ERR_MAX = 0.10      # m
YAW_KP = 25.0         # N.m / (rad/s)
PUSH_N = 80.0


def leg_targets(m):
    k = m.key("stand")
    q = k.qpos
    return dict(hip=q[7], knee=q[8])


def wip_gains(m, d):
    """由 MuJoCo 模型算出輪式倒單擺參數, 解 LQR (狀態 x, phi, xd, phid; 輸入 = 兩輪總力矩)"""
    mujoco.mj_forward(m, d)
    wl = m.body("wheel_L").id
    wr = m.body("wheel_R").id
    mw = m.body_mass[wl]
    Rw = d.ximat[wl].reshape(3, 3)
    Iw = (Rw @ np.diag(m.body_inertia[wl]) @ Rw.T)[1, 1]   # 繞輪軸 (世界 y) 的慣量
    # 只算機器人本體 (同一個根 body); 場景裡的 mocap 障礙物等不能算進來
    root = m.body_rootid[wl]
    robot = [b for b in range(1, m.nbody) if m.body_rootid[b] == root]
    M = sum(m.body_mass[b] for b in robot) - 2 * mw
    # 不含輪子的重心
    tot = np.zeros(3)
    for b in robot:
        if b in (wl, wr):
            continue
        tot += m.body_mass[b] * d.xipos[b]
    com = tot / M
    axle = 0.5 * (d.xpos[wl] + d.xpos[wr])
    l = math.hypot(com[0] - axle[0], com[2] - axle[2])
    # 機身繞自身重心的 pitch 慣量 (平行軸合成)
    Ib = 0.0
    for b in robot:
        if b in (wl, wr):
            continue
        R = d.ximat[b].reshape(3, 3)
        Iw_b = R @ np.diag(m.body_inertia[b]) @ R.T
        r = d.xipos[b] - com
        Ib += Iw_b[1, 1] + m.body_mass[b] * (r[0] ** 2 + r[2] ** 2)
    g = 9.81
    a11, a12, a22 = M + 2 * mw + 2 * Iw / R_WHEEL ** 2, M * l, Ib + M * l * l
    # [a11 a12; a12 a22] [xdd; phidd] = [T/r; M g l phi - T]
    Minv = np.linalg.inv(np.array([[a11, a12], [a12, a22]]))
    A = np.zeros((4, 4))
    A[0, 2] = A[1, 3] = 1.0
    A[2:, 1] = Minv @ np.array([0.0, M * g * l])
    B = np.zeros((4, 1))
    B[2:, 0] = Minv @ np.array([1.0 / R_WHEEL, -1.0])
    Q = np.diag([20.0, 400.0, 30.0, 10.0])
    Rm = np.array([[0.05]])
    P = solve_continuous_are(A, B, Q, Rm)
    K = np.linalg.solve(Rm, B.T @ P)
    info = dict(M=M, mw=mw, Iw=Iw, l=l, Ib=Ib)
    return K.ravel(), info


def state(m, d):
    """回傳 (phi, xd, phid, yaw, yawd): xd = 輪軸中點沿機頭方向速度; phi = 輪軸→重心連線前傾角
    (位置 x 由控制器積分 xd 得到, 跟實機用輪子編碼器積分一樣, 轉彎時不會亂跳)"""
    wl, wr = m.body("wheel_L").id, m.body("wheel_R").id
    axle = 0.5 * (d.xpos[wl] + d.xpos[wr])
    q = d.qpos[3:7]
    yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2))
    fwd = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    com = d.subtree_com[m.body("base_link").id]
    dx = com - axle
    phi = math.atan2(dx @ fwd, dx[2])
    # 速度
    vel = np.zeros(6)
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, wl, vel, 0)
    vl = vel[3:] @ fwd
    mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, wr, vel, 0)
    vr = vel[3:] @ fwd
    xd = 0.5 * (vl + vr)
    w = d.qvel[3:6]          # freejoint 角速度是「機身座標」: [roll, pitch, yaw] rate
    phid = w[1]
    yawd = w[2]
    return phi, xd, phid, yaw, yawd


class Controller:
    def __init__(self, m, d):
        self.m = m
        self.K, self.info = wip_gains(m, d)
        self.tg = leg_targets(m)
        self.x = self.x_ref = 0.0
        self.ids = {n: m.actuator(n).id for n in ("hip_L", "knee_L", "wheel_L", "hip_R", "knee_R", "wheel_R")}
        self.jq = {n: m.jnt_qposadr[m.joint(n).id] for n in ("hip_L", "knee_L", "hip_R", "knee_R")}
        self.jv = {n: m.jnt_dofadr[m.joint(n).id] for n in ("hip_L", "knee_L", "hip_R", "knee_R")}

    def __call__(self, d, v_ref=0.0, yawd_ref=0.0, dt=0.002):
        m = self.m
        phi, xd, phid, yaw, yawd = state(m, d)
        self.x += xd * dt
        self.x_ref += v_ref * dt
        x = self.x
        # 位置誤差限幅: 加減速時落後的距離不要事後硬追 (否則速度會超調)
        if abs(x - self.x_ref) > X_ERR_MAX:
            self.x_ref = x - math.copysign(X_ERR_MAX, x - self.x_ref)
        err = np.array([x - self.x_ref, phi, xd - v_ref, phid])
        T = float(-self.K @ err)                 # 兩輪總力矩
        Ty = YAW_KP * (yawd_ref - yawd)          # 轉向差動 (兩輪反向力矩)
        tL = np.clip(T / 2 - Ty / 2, -60, 60)
        tR = np.clip(T / 2 + Ty / 2, -60, 60)
        d.ctrl[self.ids["wheel_L"]] = tL
        d.ctrl[self.ids["wheel_R"]] = tR
        for s in "LR":
            qh, qk = d.qpos[self.jq[f"hip_{s}"]], d.qpos[self.jq[f"knee_{s}"]]
            vh, vk = d.qvel[self.jv[f"hip_{s}"]], d.qvel[self.jv[f"knee_{s}"]]
            th = LEG_KP * (self.tg["hip"] - qh) - LEG_KD * vh
            qs, vs = qh + qk, vh + vk                       # 小腿絕對角 = 膝馬達角
            tk = LEG_KP * (self.tg["hip"] + self.tg["knee"] - qs) - LEG_KD * vs
            d.ctrl[self.ids[f"hip_{s}"]] = np.clip(th, -120, 120)
            d.ctrl[self.ids[f"knee_{s}"]] = np.clip(tk, -120, 120)
        return dict(x=x, phi=phi, xd=xd, yawd=yawd, tL=tL, tR=tR)


def scenario(t):
    """(v_ref m/s, yaw_rate_ref rad/s): 站 3 s → 前進 0.8 → 停 → 後退 0.5 → 停 → 原地轉 → 停 (26 s 推擠)"""
    def ramp(t0, t1, v0, v1):
        return v0 + (v1 - v0) * min(1, max(0, (t - t0) / (t1 - t0)))
    if t < 3: return 0.0, 0.0
    if t < 8: return ramp(3, 4.5, 0, 0.8), 0.0
    if t < 11: return ramp(8, 9.5, 0.8, 0), 0.0
    if t < 16: return ramp(11, 12.5, 0, -0.5), 0.0
    if t < 19: return ramp(16, 17.5, -0.5, 0), 0.0
    if t < 23: return 0.0, 0.8
    return 0.0, 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", action="store_true")
    ap.add_argument("--push", type=float, default=80.0, help="推擠測試力 N (26 s, 0.2 s)")
    args = ap.parse_args()
    global PUSH_N
    PUSH_N = args.push
    m = load(visual=args.view)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    # 先把機身前傾到重心在輪軸正上方附近 (也可以不做, LQR 會自己接住)
    ctrl = Controller(m, d)
    inf = ctrl.info
    print(f"WIP 參數: 機身 {inf['M']:.2f} kg, 輪 {inf['mw']:.2f} kg, Iw {inf['Iw']:.4f}, "
          f"重心距輪軸 {inf['l']:.3f} m, 機身 pitch 慣量 {inf['Ib']:.3f} kg m2")
    print("LQR K =", np.round(ctrl.K, 2))

    if args.view:

        cmd = {"v": 0.0, "w": 0.0}

        def key(kc):
            if kc == 265: cmd["v"] = min(1.5, cmd["v"] + 0.2)     # up
            if kc == 264: cmd["v"] = max(-1.5, cmd["v"] - 0.2)    # down
            if kc == 263: cmd["w"] = min(2.0, cmd["w"] + 0.4)     # left
            if kc == 262: cmd["w"] = max(-2.0, cmd["w"] - 0.4)    # right
            if kc == 32: cmd["v"] = cmd["w"] = 0.0                # space
        with mujoco.viewer.launch_passive(m, d, key_callback=key) as v:
            import time
            while v.is_running():
                t0 = time.time()
                for _ in range(10):
                    ctrl(d, cmd["v"], cmd["w"])
                    mujoco.mj_step(m, d)
                v.sync()
                time.sleep(max(0, 0.02 - (time.time() - t0)))
        return

    log = []
    T_END = 30.0
    base = m.body("base_link").id
    fell = False
    while d.time < T_END:
        v_ref, w_ref = scenario(d.time)
        r = ctrl(d, v_ref, w_ref)
        # 推擠測試: 26 s 往前推 PUSH_N 牛頓 0.2 s (施力點在機身重心附近)
        d.xfrc_applied[base, 0] = PUSH_N if 26.0 <= d.time < 26.2 else 0.0
        mujoco.mj_step(m, d)
        if int(d.time / 0.002) % 25 == 0:
            log.append((d.time, v_ref, w_ref, r["xd"], math.degrees(r["phi"]), r["yawd"], r["tL"], r["tR"], d.qpos[2]))
        if d.qpos[2] < 0.3:
            fell = True
            break
    L = np.array(log)
    print(f"{'結果: 倒了' if fell else '結果: 全程站穩'}  (t = {d.time:.1f} s)")
    for name, (a, b) in {"站立": (1, 3), "前進 0.8": (5, 8), "後退 -0.5": (13, 16), "原地轉 0.8": (19, 23), "推擠恢復": (26, 30)}.items():
        s = L[(L[:, 0] > a) & (L[:, 0] < b)]
        if len(s):
            print(f"  {name:10s} 速度 {s[:, 3].mean():+.3f} m/s (目標 {s[:, 1].mean():+.2f}), 轉速 {s[:, 5].mean():+.2f} rad/s, "
                  f"前傾 {s[:, 4].mean():+.2f}±{s[:, 4].std():.2f} deg, 輪力矩峰值 {np.abs(s[:, 6:8]).max():.1f} N.m")
    np.savetxt("lqr_demo_log.csv", L, delimiter=",", fmt="%.4f",
               header="t,v_ref,yawd_ref,v,phi_deg,yawd,tauL,tauR,base_z", comments="")
    print("log → lqr_demo_log.csv")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
