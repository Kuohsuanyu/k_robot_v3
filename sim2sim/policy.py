# 在 MuJoCo 執行 Isaac Lab 訓練出的 ONNX 策略；觀測、PD、扭力限制都與 train/k1_env.py 相同
from mjsim import *
import onnxruntime as ort
Q0 = np.array([.812756, -1.62551, 0.] * 2); LG, WH = [0, 1, 3, 4], [2, 5]; SC = np.array([.4, .4, 10.] * 2); KD_ = np.array([6., 6., 1.5] * 2); LOQ, HIQ = np.array([.0872665, -2.44346] * 2), np.array([1.74533, -.663225] * 2); FR, HI = 25, 5
GX, GY = np.meshgrid(np.linspace(-.6, .6, 13) + .3, np.linspace(-.4, .4, 9)); GX, GY = GX.ravel(), GY.ravel()
LR6 = [3, 4, 5, 0, 1, 2]; _I = np.r_[0:9, [11, 12, 9, 10], 13 + np.array(LR6), 19 + np.array(LR6)]; _S = np.r_[-1, 1, -1, 1, -1, 1, 1, -1, 1, np.ones(16)]      # 左右鏡射，與 train/sym.py 相同
MI = np.r_[np.concatenate([_I + 25 * k for k in range(5)]), 125 + np.array([13 * (8 - r) + c for r in range(9) for c in range(13)])]; MS = np.r_[np.tile(_S, 5), np.ones(117)]
class Policy:
    name = "RL"
    def __init__(s, path, height=.45, hold=True):      # 路徑後面加 :sym ＝執行時強制左右對稱（原輸出與鏡射輸出平均）
        s.nudge = path.endswith(':nudge'); path = path[:-6] if s.nudge else path      # :nudge ＝卡住就把目標航向轉 10°，打破「兩輪同時頂住」的對稱；只用輪編碼器和陀螺儀航向
        s.sym = path.endswith(':sym'); path = path[:-4] if s.sym else path
        o = ort.SessionOptions(); o.intra_op_num_threads = 1; o.inter_op_num_threads = 1; s.n = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"]); s.inp = s.n.get_inputs()[0]; s.per = s.inp.shape[-1] > FR * HI + 1; s.side = [1.] if s.inp.shape[-1] in (FR * HI + 1, FR * HI + 118) else [];      # side：慣用腳，+1 先抬左、−1 先抬右
        s.h, s.hold = height, hold; assert not (s.sym and s.side), ':sym 不支援慣用腳版'; s.reset()
    def reset(s): s.od = []; s.back = 0; s.off = 0.; s.tries = 0; s.k = 0; s.a = np.zeros(6); s.buf = None; s.head = 0.; s.v = 0.
    def heights(s, r):
        y = r.yaw(); c, n = math.cos(y), math.sin(y); p = r.d.qpos[:3]; out = np.zeros(len(GX)); g = np.zeros(1, np.int32); gg = np.array([1, 0, 0, 0, 1, 1], np.uint8); z0 = p[2] + 1.
        for i, (a, b) in enumerate(zip(GX, GY)): t = mujoco.mj_ray(r.m, r.d, np.array([p[0] + c * a - n * b, p[1] + n * a + c * b, z0]), np.array([0, 0, -1.]), gg, 1, r.b, g); out[i] = 0. if t < 0 else np.clip(p[2] - (z0 - t) - .70, -1, 1)
        return out
    def torque(s, r, cmd):
        if s.k % DEC == 0:
            if s.nudge:
                s.od = [*s.od[-75:], (s.od[-1] if s.od else 0.) + (r.dq[2] + r.dq[5]) / 2 * RW * DEC * DT]      # 輪里程（m），留 1.5 s
                if s.back > 0: s.back -= 1; s.off = s.off if s.back else 0.
                elif cmd[0] > .2 and len(s.od) > 75 and s.od[-1] - s.od[0] < .10: s.tries += 1; s.off = math.radians(10 if s.tries % 2 else -10); s.back = 150; s.od = []      # 1.5 s 前進不到 10 cm → 轉 10° 維持 3 s，下次換邊
            k = r.noise; u = lambda n, a: k * a * r.rng.uniform(-1, 1, n); s.v += np.clip(cmd[0] - s.v, -.04, .04); wz = cmd[1]
            if s.hold and wz == 0: wz = float(np.clip(1.2 * math.remainder(s.head + s.off - r.yaw(), 2 * math.pi), -.8, .8))
            h = cmd[2] if len(cmd) > 2 else s.h; f = np.r_[(r.gyro() + u(3, .15)) * .25, r.grav() + u(3, .03), s.v, wz, (h - .45) * 5, r.q[LG] + u(4, .015) - Q0[LG], (r.dq + u(6, .5)) * .05, s.a]
            s.buf = np.tile(f, (HI, 1)) if s.buf is None else np.roll(s.buf, 1, 0); s.buf[0] = f; o = s.buf.ravel()
            if s.per: o = np.r_[o, (s.heights(r) + u(len(GX), .02)) * 2]
            o = np.r_[o, s.side]; F = lambda o: s.n.run(None, {s.inp.name: o[None].astype(np.float32)})[0][0]
            s.a = np.clip((F(o) + F(o[MI[:len(o)]] * MS[:len(o)])[LR6]) / 2 if s.sym else F(o), -8, 8)
        s.k += 1; t = np.zeros(6); tg = np.clip(Q0[LG] + s.a[LG] * SC[LG], LOQ, HIQ); t[LG] = 150 * (tg - r.q[LG]) - 6 * r.dq[LG]; t[WH] = 1.5 * (s.a[WH] * 10 - r.dq[WH]); return t
