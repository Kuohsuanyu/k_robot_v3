# 第二代策略（train/k1_v2.py）在 MuJoCo 執行。路徑後加 :blind ＝模擬光達失效（沒有地形高度，只靠本體感測）
from mjsim import *
import policy as P1, onnxruntime as ort
class Policy2(P1.Policy):
    name = "RL2"
    def __init__(s, path, height=.45, hold=True):
        s.blind = path.endswith(":blind"); path = path[:-6] if s.blind else path; o = ort.SessionOptions(); o.intra_op_num_threads = o.inter_op_num_threads = 1; s.n = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"]); s.inp = s.n.get_inputs()[0]; assert s.inp.shape[-1] == 368, s.inp.shape; s.h, s.hold = height, hold; s.nudge = s.sym = False; s.side = []; s.reset()
    def reset(s): super().reset(); s.hb = []; s.est = np.zeros(12); s.off_h = None
    def torque(s, r, cmd):
        if s.k % DEC == 0:
            k = r.noise; u = lambda n, a: k * a * r.rng.uniform(-1, 1, n); s.v += np.clip(cmd[0] - s.v, -.04, .04); wz = cmd[1]
            if s.hold and wz == 0: wz = float(np.clip(1.2 * math.remainder(s.head - r.yaw(), 2 * math.pi), -.8, .8))
            h = cmd[2] if len(cmd) > 2 else s.h; f = np.r_[(r.gyro() + u(3, .15)) * .25, r.grav() + u(3, .03), s.v, wz, (h - .45) * 5, r.q[P1.LG] + u(4, .015) - P1.Q0[P1.LG], (r.dq + u(6, .5)) * .05, s.a]
            s.buf = np.tile(f, (10, 1)) if s.buf is None else np.roll(s.buf, 1, 0); s.buf[0] = f
            if s.blind: g = np.zeros(118)
            else:
                s.off_h = u(1, .03) if s.off_h is None else s.off_h; s.hb = [s.heights(r)] + s.hb[:2]; g = np.r_[(s.hb[min(1, len(s.hb) - 1)] + s.off_h + u(117, .02)) * 2, 1.]      # 光達延遲 20 ms
            a, e = s.n.run(None, {s.inp.name: np.r_[s.buf.ravel(), g][None].astype(np.float32)})[:2]; s.a = np.clip(a[0], -8, 8); s.est = e[0]
        s.k += 1; t = np.zeros(6); L = P1.LG; tg = np.clip(P1.Q0[L] + s.a[L] * P1.SC[L], P1.LOQ, P1.HIQ); t[L] = 150 * (tg - r.q[L]) - 6 * r.dq[L]; t[P1.WH] = 1.5 * (s.a[P1.WH] * 10 - r.dq[P1.WH]); return t
