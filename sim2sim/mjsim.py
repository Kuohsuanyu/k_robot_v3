# MuJoCo 共用平台：地形、扭力-轉速限制、LQR 基準、策略介面、測試迴圈。（MuJoCo 環境）
import os, sys, json, math, re
import numpy as np, mujoco
from scipy.linalg import solve_discrete_are
from scipy.ndimage import gaussian_filter
ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); MOD = os.path.join(ROOT, "model")
sys.path.insert(0, MOD)
SUM = json.load(open(os.path.join(MOD, "robot_summary.json"), encoding="utf-8")); RW0, LEG = SUM["geom"]["rw"], SUM["geom"]["leg"]; RW = float(os.environ.get("K1_RW", RW0))      # 環境變數 K1_RW 可改輪半徑（CAD 輪是 0.2945）
G = 9.81; DT = .0025; DEC = 8                                  # 物理 400 Hz、控制 50 Hz
# 馬達（RobStride 規格；峰值只用 80%）：[峰值上限, 額定, 額定轉速, 空載轉速]
RPM = 2 * math.pi / 60; M04, M03 = (96., 40., 167 * RPM, 200 * RPM), (48., 20., 180 * RPM, 195 * RPM)
_M = np.array([M04, M04, M03] * 2); TPK, TRT, W1, W0 = _M.T; KT = TRT / (W0 - W1)
def clip_tau(t, w): lim = np.where(t * w > 0, np.clip(KT * (W0 - abs(w)), 0, TPK), TPK); return np.clip(t, -lim, lim)
KP = np.array([150., 150., 0] * 2); KD = np.array([6., 6., 1.5] * 2)     # 策略用 PD；LQR 另外設


# ---------- 地形（MJCF 片段；機器人從 x=0 往 +x 走） ----------
def box(x0, x1, z0, z1, mu, y=2.5, extra="", col=".62 .66 .70"): return '<geom type="box" pos="%.5f 0 %.5f" size="%.5f %.3f %.5f" friction="%g .01 .001" rgba="%s 1" contype="2" conaffinity="1" condim="4" %s/>' % ((x0 + x1) / 2, (z0 + z1) / 2, (x1 - x0) / 2, y, (z1 - z0) / 2, mu, col, extra)
def ramp(deg, L, mu, x0=2.0):
    a = math.radians(deg); T = .2; n = np.array([-math.sin(a), 0, math.cos(a)]); c = np.array([x0 + L / 2 * math.cos(a), 0, L / 2 * math.sin(a)]) - n * T / 2; H = L * math.sin(a); X = x0 + L * math.cos(a)
    return '<geom type="box" pos="%.5f 0 %.5f" euler="0 %.6f 0" size="%.4f 2.5 %.3f" friction="%g .01 .001" rgba=".60 .68 .74 1" contype="2" conaffinity="1" condim="4"/>' % (c[0], c[2], -a, L / 2, T / 2, mu) + box(X, X + 4, H - .2, H, mu), X, H
def stairs(rise, run, n, mu, x0=2.0): return "".join(box(x0 + i * run, x0 + (i + 1) * run if i < n - 1 else x0 + n * run + 4, 0, (i + 1) * rise, mu, col=".72 .70 .66" if i % 2 else ".62 .60 .56") for i in range(n)), x0 + (n - 1) * run, n * rise
def terrain(name, mu=.9, seed=0, **k):
    """回傳 dict(xml, assets, floor_mu, goal_x, goal_h)"""
    r = dict(xml="", hf="", floor=mu, goal=6.0, h=0.0, data=None, soft=False)
    if name == "ramp": r["xml"], x, r["h"] = ramp(k["deg"], k.get("L", 3.0), mu); r["goal"] = x + .8
    if name == "stairs": r["xml"], x, r["h"] = stairs(k["rise"], k["run"], k["n"], mu); r["goal"] = x + .8
    if name == "down":      # 從高台往下：k 有 deg 是下坡，否則是下樓梯
        if "deg" in k: q = math.radians(k["deg"]); L = k.get("L", 3.0); H = L * math.sin(q); X = 2 + L * math.cos(q); T = .2; r["xml"] = box(-3, 2, H - .2, H, mu) + '<geom type="box" pos="%.5f 0 %.5f" euler="0 %.6f 0" size="%.4f 2.5 %.3f" friction="%g .01 .001" rgba=".60 .68 .74 1" contype="2" conaffinity="1" condim="4"/>' % (2 + L / 2 * math.cos(q) - math.sin(q) * T / 2, H / 2 - math.cos(q) * T / 2, q, L / 2, T / 2, mu)
        else: n = k["n"]; H = n * k["rise"]; X = 2 + (n - 1) * k["run"]; r["xml"] = box(-3, 2, 0, H, mu) + "".join(box(2 + i * k["run"], 2 + (i + 1) * k["run"], 0, H - (i + 1) * k["rise"], mu, col=".72 .70 .66" if i % 2 else ".62 .60 .56") for i in range(n - 1))
        r["goal"], r["z0"] = X + .8, H
    if name in ("grass", "rough"):
        rng = np.random.default_rng(seed); n = 400; A = k.get("amp", .03); z = gaussian_filter(rng.standard_normal((n // 2, n)), 2.0) if name == "grass" else np.kron(rng.random((n // 8, n // 4)), np.ones((4, 4))); z = (z - z.min()) / np.ptp(z)
        xs = np.linspace(-2, 8, n); z *= np.clip((xs - .7) / .5, 0, 1)[None, :]; r["data"] = z.astype(np.float32); r["amp"] = A; r["soft"] = name == "grass"
        r["hf"] = '<hfield name="hf" nrow="%d" ncol="%d" size="5 2.5 %.4f .1"/>' % (z.shape[0], z.shape[1], A)
        r["xml"] = '<geom type="hfield" hfield="hf" pos="3 0 0" friction="%g .02 %g" rgba="%s 1" contype="2" conaffinity="1" condim="6" solref="%s"/>' % (mu, .004 if r["soft"] else .001, ".36 .58 .28" if r["soft"] else ".6 .55 .48", ".03 1" if r["soft"] else ".012 1")
    return r


def build(t, robot="k1_v7.xml", visual=False, mass_add=0.0, extra_asset="", extra_world="", floor=True):
    x = open(os.path.join(MOD, robot), encoding="utf-8").read(); A = {}
    if visual: A = {"meshes/" + n: open(os.path.join(MOD, "meshes", n), "rb").read() for n in os.listdir(os.path.join(MOD, "meshes"))}
    else: x = "\n".join(l for l in x.split("\n") if 'class="visual" mesh' not in l and "<mesh name" not in l)
    if visual and abs(RW - .2945) > 1e-4: x = re.sub(r'(<mesh name="wheel_[LR]_rubber" file="[^"]+")', r'\1 scale="%.5f 1 %.5f"' % (RW / .2945, RW / .2945), x)      # CAD 輪外觀半徑 294.5 mm，縮成和物理相同
    x = x.replace("<asset>", '<visual><global offwidth="1280" offheight="720"/><headlight ambient=".45 .45 .45" diffuse=".5 .5 .5"/></visual><asset><texture name="g" type="2d" builtin="checker" rgb1=".82 .84 .87" rgb2=".72 .74 .77" width="300" height="300"/><material name="g" texture="g" texrepeat="1 1" texuniform="true"/><texture type="skybox" builtin="gradient" rgb1=".9 .93 .97" rgb2=".6 .7 .8" width="64" height="64"/>' + t["hf"] + extra_asset, 1)
    fz = -.001 if t["data"] is not None else 0
    x = x.replace("<worldbody>", '<worldbody><light pos="1 -3 5" dir="0 .5 -1" diffuse=".5 .5 .5"/>' + ('<geom name="floor" type="plane" pos="0 0 %g" size="40 40 .1" material="g" contype="2" conaffinity="1" friction="%g .01 .001" condim="4"/>' % (fz, t["floor"]) if floor else "") + t["xml"] + extra_world, 1)
    if RW != RW0: assert x.count('size="%.4f 0.0120"' % RW0) == 2 and x.count("0 0 %.5f 1 0 0 0" % (.44 + RW0)) == 1; x = x.replace('size="%.4f 0.0120"' % RW0, 'size="%.4f 0.0120"' % RW).replace("0 0 %.5f 1 0 0 0" % (.44 + RW0), "0 0 %.5f 1 0 0 0" % (.44 + RW))
    # 輪胎摩擦由地形決定：MuJoCo 取兩者較大值，所以把輪胎設低
    x = x.replace('condim="4" friction="0.9 0.01 0.001" solref="0.012 0.8"', 'condim="4" friction="0.05 0.005 0.0005" solref="0.012 0.8"').replace('friction="0.6 0.005 0.0001"', 'friction="0.05 0.005 0.0001"')
    m = mujoco.MjModel.from_xml_string(x, A); m.opt.timestep = DT
    if t["data"] is not None: m.hfield_data[:] = t["data"].ravel()
    if mass_add: b = mujoco.mj_name2id(m, 1, "base_link"); s = (m.body_mass[b] + mass_add) / m.body_mass[b]; m.body_mass[b] *= s; m.body_inertia[b] *= s; mujoco.mj_setConst(m, mujoco.MjData(m))      # 更新 subtreemass 等常數
    return m


class Robot:
    def __init__(s, m, noise=0.0, seed=0, delay=0):
        s.m, s.d = m, mujoco.MjData(m); s.b = mujoco.mj_name2id(m, 1, "base_link"); s.w = [mujoco.mj_name2id(m, 1, "wheel_" + c) for c in "LR"]; s.rng = np.random.default_rng(seed); s.noise = noise; s.delay = delay; s.buf = []; s.reset()
    def reset(s, x=0, y=0, z=0, yaw=0, legs=None):
        mujoco.mj_resetDataKeyframe(s.m, s.d, 0); s.d.qpos[0] += x; s.d.qpos[1] += y; s.d.qpos[2] += z + .002; s.d.qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        if legs is not None: s.d.qpos[7:13] = legs
        mujoco.mj_forward(s.m, s.d); s.tau = np.zeros(6); s.buf = []
    @property
    def R(s): return s.d.xmat[s.b].reshape(3, 3)
    @property
    def q(s): return s.d.qpos[7:13]
    @property
    def dq(s): return s.d.qvel[6:12]
    def grav(s): return -s.R[2]                                 # 機身座標的重力方向
    def gyro(s): return s.d.qvel[3:6].copy()                    # 機身座標角速度
    def vel(s): return s.R.T @ s.d.qvel[:3]
    def yaw(s): return math.atan2(s.R[1, 0], s.R[0, 0])
    def pitch(s): return math.atan2(-s.R[2, 0], math.hypot(s.R[2, 1], s.R[2, 2]))
    def roll(s): return math.atan2(s.R[2, 1], s.R[2, 2])
    def step(s, fn):       # fn() 每 2.5 ms 回傳扭力指令
        t = clip_tau(fn(), s.dq); s.buf.append(t); t = s.buf[max(0, len(s.buf) - 1 - s.delay)]; s.tau = t; s.d.ctrl[:] = t; mujoco.mj_step(s.m, s.d)
    def fallen(s): return s.R[2, 2] < .5 or s.d.xpos[s.b][2] - min(s.d.xpos[w][2] for w in s.w) < .12


class LQR:
    """輪式倒單擺 LQR：狀態 [位置誤差, 重心傾角, 速度, 傾角速度]，輸出輪扭力；腿用 PD 維持高度與水平"""
    name = "LQR"
    def __init__(s, height=SUM["stand"]["d"]): s.h = height; s.K = {}; s.rg = .1; s.R = .2; s.kq = 5.; s.reset()
    def reset(s): s.xr = None; s.v = 0.0; s.n = 0; s.iw = 0.0
    def gain(s, M, l, I):
        k = (round(M, 1), round(l, 2), round(I, 1))
        if k in s.K: return s.K[k]
        mw = 2 * SUM["bodies"]["wheel_L"]["mass"]; Iw = 2 * (SUM["bodies"]["wheel_L"]["I"][1][1] + .02); E = np.array([[mw + M + Iw / RW ** 2, M * l], [M * l, I + M * l * l]]); Ei = np.linalg.inv(E)
        A = np.zeros((4, 4)); A[0, 2] = A[1, 3] = 1; A[2:, 1] = Ei @ [0, M * G * l]; B = np.zeros((4, 1)); B[2:, 0] = Ei @ [1 / RW, -1]
        from scipy.linalg import expm
        Z = expm(np.block([[A, B], [np.zeros((1, 5))]]) * DT); Ad, Bd = Z[:4, :4], Z[:4, 4:]; Q = np.diag([20, 400, 30, s.kq]); Rr = np.array([[s.R]]); P = solve_discrete_are(Ad, Bd, Q * DT, Rr * DT); s.K[k] = np.linalg.solve(Rr * DT + Bd.T @ P @ Bd, Bd.T @ P @ Ad)[0]; return s.K[k]
    def inertia(s, r, c):      # 輪子以外的質量繞重心的俯仰慣量（每 0.1 s 重算）
        if s.n % 40 == 0:
            m, d = r.m, r.d; I = 0
            for b in range(1, m.nbody):
                if b in r.w or m.body_mass[b] == 0: continue
                X = d.ximat[b].reshape(3, 3); f = np.array([-math.sin(r.yaw()), math.cos(r.yaw()), 0]); a = X.T @ f; p = d.xipos[b] - c; p = p - f * (p @ f); I += (a * a) @ m.body_inertia[b] + m.body_mass[b] * (p @ p)
            s.I = I
        s.n += 1; return s.I
    def torque(s, r, cmd):
        d, m = r.d, r.m; wp = (d.xpos[r.w[0]] + d.xpos[r.w[1]]) / 2; mw = m.body_mass[r.w[0]] * 2; Mt = m.body_subtreemass[r.b]; c = (d.subtree_com[r.b] * Mt - m.body_mass[r.w[0]] * d.xipos[r.w[0]] - m.body_mass[r.w[1]] * d.xipos[r.w[1]]) / (Mt - mw)
        f = np.array([math.cos(r.yaw()), math.sin(r.yaw()), 0]); e = c - wp; l = math.hypot(e @ f, e[2]); th = math.atan2(e @ f, e[2]); s.v += np.clip(cmd[0] - s.v, -1.5 * DT, 1.5 * DT)
        v = .5 * (d.cvel[r.w[0]][3:] + d.cvel[r.w[1]][3:]); vx = d.qvel[:3] @ f if False else (r.dq[2] + r.dq[5]) / 2 * RW + r.gyro()[1] * RW + (r.dq[0] + r.dq[1] + r.dq[3] + r.dq[4]) / 2 * RW
        x = wp @ f
        s.xr = x if s.xr is None else np.clip(s.xr + s.v * DT, x - .5, x + .5); K = s.gain(Mt - mw, l, s.inertia(r, c))
        thd = r.gyro()[1] * 1.0; u = -(K @ np.array([x - s.xr, th, vx - s.v, thd])); ew = cmd[1] - r.gyro()[2]; s.iw = float(np.clip(s.iw + 20 * ew * DT, -10, 10)); yw = 12 * ew + s.iw; t = np.zeros(6); t[2] = u / 2 - yw / 2; t[5] = u / 2 + yw / 2
        h = np.clip(cmd[2] if len(cmd) > 2 else s.h, .30, .58); a = math.acos(h / 2 / LEG); hz = r.pitch()                            # 腿長固定；髖整體轉動讓機身保持水平
        ql = np.array([a, -2 * a]); F = np.array([1., 1.]) * 0; g = .5 * (Mt - mw) * G * LEG * math.sin(a)
        roll = np.clip(s.rg * r.roll() + s.rg * .08 * r.gyro()[0], -.08, .08); ff = t[2] - t[5]
        for i, sg in ((0, 1), (3, -1)):
            hh = np.clip(h - sg * roll * .55, .28, .60); a_ = math.acos(hh / 2 / LEG); tgt = np.array([a_, -2 * a_]); t[i] = 250 * (tgt[0] - r.q[i]) - 12 * r.dq[i]; t[i + 1] = 250 * (tgt[1] - r.q[i + 1]) - 12 * r.dq[i + 1] + g
            dw = sg * ff / 2; t[i] += dw * (hh / RW + 1); t[i + 1] += dw * (hh / 2 / RW + 1)          # 前饋：抵銷輪子差動力，兩腿才不會前後岔開
        return t


def run(m, ctrl, cmd, T=10., goal=None, push=None, log=False, x0=0, y0=0, z0=0, yaw=0, noise=0, seed=0, delay=0, frames=None, robot=None):
    """cmd: 常數或函式 t→(vx, wz[, h])。回傳指標 dict"""
    r = robot or Robot(m, noise, seed, delay); r.reset(x0, y0, z0, yaw); ctrl.reset(); L = []; tm = 0.; res = "逾時" if goal else "完成"; tq = np.zeros(6); n = 0; pk = np.zeros(6); wf = [np.zeros(2)] * 2; wpk = np.zeros(2); f6 = np.zeros(6)
    ob = mujoco.mj_name2id(m, 1, "base_link")
    while tm < T:
        c = cmd(tm) if callable(cmd) else cmd
        if push: r.d.xfrc_applied[ob, :3] = push[1] if push[0] <= tm < push[0] + push[2] else 0
        r.step(lambda: ctrl.torque(r, c)); tm += DT; n += 1; tq += r.tau ** 2; pk = np.maximum(pk, abs(r.tau)); F = np.zeros((2, 3))
        for j in range(r.d.ncon):      # 每輪接觸合力（世界座標），取 5 ms 平均再記峰值
            k = r.d.contact[j]; b1, b2 = m.geom_bodyid[k.geom1], m.geom_bodyid[k.geom2]
            for i, w in enumerate(r.w):
                if w in (b1, b2): mujoco.mj_contactForce(m, r.d, j, f6); F[i] += (1 if b2 == w else -1) * (k.frame.reshape(3, 3).T @ f6[:3])
        wf = [wf[1], np.linalg.norm(F, axis=1)]; wpk = np.maximum(wpk, (wf[0] + wf[1]) / 2) if tm > .5 else wpk
        if log and n % 4 == 0: L.append(np.r_[tm, r.d.qpos[:3], r.pitch(), r.roll(), r.vel(), r.gyro(), r.q, r.dq, r.tau, c[0], c[1]])
        if frames is not None and n % frames[1] == 0: frames[0](r)
        if r.fallen() or not np.isfinite(r.d.qpos).all(): res = "跌倒"; break
        if goal and r.d.xpos[r.w[0]][0] > goal[0] and r.d.xpos[r.w[1]][0] > goal[0] and min(r.d.xpos[w][2] for w in r.w) > goal[1] + RW - .03: res = "成功"; break
    return dict(result=res, t=round(tm, 2), x=float(r.d.qpos[0]), z=float(r.d.qpos[2]), rms=np.sqrt(tq / n).round(1).tolist(), peak=pk.round(1).tolist(), wforce=wpk.round(0).tolist(), log=np.array(L) if log else None)
