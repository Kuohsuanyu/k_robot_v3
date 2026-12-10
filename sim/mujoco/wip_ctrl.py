"""共用: 腿長逆運動學 + 依髖高排程的 LQR 平衡控制器 + 接觸力量測 + Blender 軌跡記錄。
(lqr_balance_demo.py 是固定站姿版; 這裡讓髖高 h 可變: 蹲下停靠、起身都用同一個控制器)
"""
import json
import math
import os

import numpy as np
import mujoco

from lqr_balance_demo import wip_gains, state

HERE = os.path.dirname(os.path.abspath(__file__))
SUMMARY = json.load(open(os.path.join(HERE, "..", "..", "urdf", "robot_summary.json"), encoding="utf-8"))
LT = SUMMARY["leg_lengths_m"]["L"]["L_thigh"]
LS = SUMMARY["leg_lengths_m"]["L"]["L_shank"]
R_WHEEL = 0.254
H_STAND, H_MIN, H_MAX = 0.588, 0.395, 0.600
X_ERR_MAX = 0.10
YAW_KP = 25.0
LEG_KP, LEG_KD, LEG_KI, LEG_I_MAX = 600.0, 15.0, 3000.0, 60.0   # PID: 積分項抵銷重力負載 (純 PD 會下沉 ~46 mm)


def leg_ik(h, xw=0.0):
    """髖高 h, 輪軸在髖前方 xw (機身水平, 平地) → (hip, knee) rad (URDF 關節定義)"""
    d = h - R_WHEEL
    dd = math.hypot(xw, d)
    th_w = math.atan2(-xw, d)
    c = (LT ** 2 + dd ** 2 - LS ** 2) / (2 * LT * dd)
    th_t = th_w + math.acos(max(-1.0, min(1.0, c)))
    K = (-LT * math.sin(th_t), -LT * math.cos(th_t))
    kv = (xw - K[0], -d - K[1])
    th_s = math.atan2(-kv[0], -kv[1])
    return th_t, th_s - th_t


def set_pose(m, d, x=0.0, h=H_STAND, y=0.0, xw=0.0):
    hip, knee = leg_ik(h, xw)
    d.qpos[:] = 0
    d.qpos[0:3] = (x, y, h)
    d.qpos[3:7] = (1, 0, 0, 0)
    for s in "LR":
        d.qpos[m.jnt_qposadr[m.joint(f"hip_{s}").id]] = hip
        d.qpos[m.jnt_qposadr[m.joint(f"knee_{s}").id]] = knee
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)


class GainSchedule:
    def __init__(self, m, hs=None):
        hs = np.linspace(H_MIN, H_MAX, 12) if hs is None else hs
        dd = mujoco.MjData(m)
        self.h = np.array(hs)
        Ks, self.l, xws = [], [], []
        wl, wr = m.body("wheel_L").id, m.body("wheel_R").id
        for h in hs:
            # 找輪軸前後位置 xw, 讓「機身水平」時整機重心剛好在輪軸正上方 → 平衡時機身不前傾
            xw = 0.0
            for _ in range(6):
                set_pose(m, dd, x=-50.0, h=h, xw=xw)      # 遠離場景物件, 只用來算質量分佈
                axle = 0.5 * (dd.xpos[wl] + dd.xpos[wr])
                xw += dd.subtree_com[1][0] - axle[0]
            K, info = wip_gains(m, dd)
            Ks.append(K)
            xws.append(xw)
            self.l.append(info["l"])
        self.K = np.array(Ks)
        self.xw = np.array(xws)

    def __call__(self, h):
        return np.array([np.interp(h, self.h, self.K[:, i]) for i in range(4)])

    def wheel_x(self, h):
        return float(np.interp(h, self.h, self.xw))


class Robot:
    """平衡 + 腿高控制; 也提供停靠時用的「坐著推進」模式"""
    def __init__(self, m, d):
        self.m, self.d = m, d
        self.gs = GainSchedule(m)
        self.ids = {n: m.actuator(n).id for n in ("hip_L", "knee_L", "wheel_L", "hip_R", "knee_R", "wheel_R")}
        self.jq = {n: m.jnt_qposadr[m.joint(n).id] for n in ("hip_L", "knee_L", "hip_R", "knee_R", "wheel_L", "wheel_R")}
        self.jv = {n: m.jnt_dofadr[m.joint(n).id] for n in ("hip_L", "knee_L", "hip_R", "knee_R", "wheel_L", "wheel_R")}
        self.x = 0.0
        self.x_ref = 0.0
        self.last = {}
        self.iq = {k: 0.0 for k in ("hL", "kL", "hR", "kR")}

    def start_standing(self, x=0.0, y=0.0, h=H_STAND):
        """初始姿勢 = 該髖高的平衡姿勢 (輪在重心下方), 腿積分項預載靜態重力力矩 → 開場沒有下沉暫態"""
        set_pose(self.m, self.d, x=x, y=y, h=h, xw=self.gs.wheel_x(h))
        for s in "LR":
            self.iq["h" + s], self.iq["k" + s] = -31.0, 31.0

    def reset_odom(self):
        self.x = self.x_ref = 0.0

    def legs(self, h, kp=LEG_KP, kd=LEG_KD, ki=LEG_KI, dt=0.002, xw=None):
        d = self.d
        hip_t, knee_t = leg_ik(h, self.gs.wheel_x(h) if xw is None else xw)
        out = {}
        for s in "LR":
            qh, qk = d.qpos[self.jq[f"hip_{s}"]], d.qpos[self.jq[f"knee_{s}"]]
            vh, vk = d.qvel[self.jv[f"hip_{s}"]], d.qvel[self.jv[f"knee_{s}"]]
            eh, ek = hip_t - qh, hip_t + knee_t - (qh + qk)
            self.iq["h" + s] = float(np.clip(self.iq["h" + s] + ki * eh * dt, -LEG_I_MAX, LEG_I_MAX))
            self.iq["k" + s] = float(np.clip(self.iq["k" + s] + ki * ek * dt, -LEG_I_MAX, LEG_I_MAX))
            th = kp * eh - kd * vh + self.iq["h" + s]
            tk = kp * ek - kd * (vh + vk) + self.iq["k" + s]
            d.ctrl[self.ids[f"hip_{s}"]] = np.clip(th, -120, 120)
            d.ctrl[self.ids[f"knee_{s}"]] = np.clip(tk, -120, 120)
            out[s] = (th, tk)
        return out

    def balance(self, h, v_ref=0.0, yawd_ref=0.0, dt=0.002, **leg_kw):
        m, d = self.m, self.d
        phi, xd, phid, yaw, yawd = state(m, d)
        self.x += xd * dt
        self.x_ref += v_ref * dt
        if abs(self.x - self.x_ref) > X_ERR_MAX:
            self.x_ref = self.x - math.copysign(X_ERR_MAX, self.x - self.x_ref)
        K = self.gs(h)
        T = float(-K @ np.array([self.x - self.x_ref, phi, xd - v_ref, phid]))
        Ty = YAW_KP * (yawd_ref - yawd)
        tL, tR = np.clip(T / 2 - Ty / 2, -60, 60), np.clip(T / 2 + Ty / 2, -60, 60)
        d.ctrl[self.ids["wheel_L"]], d.ctrl[self.ids["wheel_R"]] = tL, tR
        self.legs(h, **leg_kw)
        self.last = dict(phi=phi, xd=xd, tL=tL, tR=tR)
        return self.last

    def wheel_speed(self, v_ref, kv=6.0, lim=25.0):
        """坐在座板上時: 輪子做速度控制 (機身不需平衡)"""
        d = self.d
        phi, xd, phid, yaw, yawd = state(self.m, self.d)
        self.x += xd * 0.002
        out = []
        for s in "LR":
            w = d.qvel[self.jv[f"wheel_{s}"]] + d.qvel[4]          # 輪對地角速度 ≈ 關節 + 機身 pitch rate
            t = float(np.clip(kv * (v_ref / R_WHEEL - w), -lim, lim))
            d.ctrl[self.ids[f"wheel_{s}"]] = t
            out.append(t)
        self.last = dict(phi=phi, xd=xd, tL=out[0], tR=out[1])
        return self.last

    def wheels_off(self, damp=0.5):
        d = self.d
        for s in "LR":
            d.ctrl[self.ids[f"wheel_{s}"]] = -damp * d.qvel[self.jv[f"wheel_{s}"]]
        self.last = dict(phi=0.0, xd=0.0, tL=0.0, tR=0.0)

    def knee_torques(self):
        d = self.d
        return [float(d.actuator_force[self.ids[n]]) for n in ("hip_L", "knee_L", "hip_R", "knee_R")]


def contact_forces(m, d, prefix_a, body_b=None, geom_pred=None):
    """名字以 prefix_a 開頭的 geom 與 (body_b 的 geom) 之間的法向力總和 N"""
    tot = 0.0
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        n1, n2 = m.geom(c.geom1).name, m.geom(c.geom2).name
        hit = n1.startswith(prefix_a) or n2.startswith(prefix_a)
        if not hit:
            continue
        other = c.geom2 if n1.startswith(prefix_a) else c.geom1
        if body_b is not None and m.geom_bodyid[other] != body_b:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        tot += abs(f6[0])
    return tot


def wheel_ground_force(m, d):
    tot = 0.0
    f6 = np.zeros(6)
    wb = {m.body("wheel_L").id, m.body("wheel_R").id}
    for i in range(d.ncon):
        c = d.contact[i]
        if m.geom_bodyid[c.geom1] in wb or m.geom_bodyid[c.geom2] in wb:
            mujoco.mj_contactForce(m, d, i, f6)
            tot += abs(f6[0])
    return tot


def pitch_deg(d):
    q = d.qpos[3:7]
    return math.degrees(math.asin(max(-1, min(1, 2 * (q[0] * q[2] - q[3] * q[1])))))


class TrajLog:
    """Blender 用: 每 1/fps 秒記錄機器人 7 個 body 的世界位姿 + 狀態文字"""
    def __init__(self, m, fps=30):
        self.m, self.fps = m, fps
        self.bodies = [m.body(i).name for i in range(1, m.nbody)]
        self.t, self.pos, self.quat, self.phase, self.scalars = [], [], [], [], []
        self.next_t = 0.0

    def maybe(self, d, phase, **sc):
        if d.time + 1e-9 < self.next_t:
            return
        self.next_t += 1.0 / self.fps
        self.t.append(d.time)
        self.pos.append(d.xpos[1:].copy())
        self.quat.append(d.xquat[1:].copy())
        self.phase.append(phase)
        self.scalars.append(sc)

    def save(self, path, meta=None):
        m = self.m
        geoms = []
        for g in range(m.ngeom):
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_bodyid[g] >= 1:
                geoms.append(dict(body=m.body(m.geom_bodyid[g]).name, mesh=m.mesh(m.geom_dataid[g]).name,
                                  pos=m.geom_pos[g].tolist(), quat=m.geom_quat[g].tolist()))
        np.savez_compressed(path, t=np.array(self.t), pos=np.array(self.pos), quat=np.array(self.quat))
        keys = sorted({k for s in self.scalars for k in s})
        json.dump(dict(bodies=self.bodies, fps=self.fps, geoms=geoms, phase=self.phase,
                       scalars={k: [s.get(k) for s in self.scalars] for k in keys}, meta=meta or {}),
                  open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8"), ensure_ascii=False)
