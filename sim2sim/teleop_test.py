# 遙控搶斷測試（MuJoCo，完整控制鏈）：python teleop_test.py <onnx> [--n 10] [--k0 0] [--pay 0] [--out 名稱] [--w 6]
# 封包位元組 → 解碼 → 仲裁 → 策略 → 馬達。封包 50 Hz，加 0～20 ms 傳輸延遲與 2% 掉包
import argparse, time, sys, os
from concurrent.futures import ProcessPoolExecutor
from mjsim import *
sys.path.insert(0, os.path.join(ROOT, "control"))
import pilot as P
EDGE = lambda mu: dict(xml=box(-3, 4.5, 0, .6, mu), hf="", floor=mu, goal=6., h=0., data=None, soft=False, z0=.6)
PARK = os.environ.get("K1_PARK", "1") == "1"
T0 = 1.0      # 1 秒時按下「允許自動」


def odo(r):      # 輪子里程（實機也有：機身陀螺儀＋髖、膝、輪編碼器），假設輪子不打滑
    v = r.d.qvel; return RW * float(v[4] + .5 * (v[6:12].sum()))


class Ctl:
    """包住策略：扭力由仲裁結果決定要不要輸出"""
    def __init__(s, c, sc, rng): s.c, s.sc, s.rng = c, sc, rng
    def reset(s): s.c.reset(); s.p = P.Pilot(); s.n = 0; s.L = []; s.q = []; s.o = None
    def torque(s, r, cmd):
        if s.n % DEC == 0:
            t = s.n * DT; e = s.sc(t); rx = b""
            if t < .5: e = dict(e, arm=False)
            if e.get("link", True) and s.rng.random() > .02: s.q.append((t + s.rng.uniform(0, .02), P.frame(**{k: v for k, v in dict(dict(resume=T0 <= t < T0 + .1), **e).items() if k not in ("link", "nav", "es")})))
            while s.q and s.q[0][0] <= t: rx += s.q.pop(0)[1]
            nav = e.get("nav", (.6, 0.))
            if nav is not None: s.p.nav(t, *nav)
            s.o, head = s.p.tick(t, rx, r.yaw(), e.get("es", False), odo(r) if PARK else None); s.c.head = head; f = [math.cos(r.yaw()), math.sin(r.yaw())]; s.L.append((t, s.o.mode, s.o.vx, s.o.wz, float(r.d.qvel[0] * f[0] + r.d.qvel[1] * f[1]), float(r.d.qpos[0]), float(r.d.qpos[1]), r.yaw(), float(r.d.qpos[2])))
        if s.n == 0: s.q0 = r.d.qpos.copy()
        if s.o.mode == 'LOCK' and s.n * DT < 1.: r.d.qpos[:] = s.q0; r.d.qvel[:] = 0; s.c.reset(); s.n += 1; return np.zeros(6)      # 上鎖時由架子扶著，解鎖後才放手
        s.n += 1; t = s.c.torque(r, (s.o.vx, s.o.wz, s.o.h)); return t if s.o.torque else np.zeros(6)


def after(t, t0, **k): return k if t >= t0 else {}
flat = lambda mu: terrain("flat", mu)
# 名稱, 地形, 腳本(t)→遙控器與導航狀態, 事件時間, 期望模式, 檢查
S = [
    ("平地自動中：搖桿往後拉", flat, lambda t: after(t, 4, vx=-.8), 4, "MANUAL", "back"),
    ("平地自動中：撥停住", flat, lambda t: after(t, 4, mode=-1), 4, "HOLD", "stop"),
    ("平地自動中：遙控斷線", flat, lambda t: after(t, 4, link=False), 4, "HOLD", "stop"),
    ("平地自動中：導航當掉", flat, lambda t: after(t, 4, nav=None), 4, "HOLD", "stop"),
    ("導航亂跳，搖桿接管停下", flat, lambda t: dict(dict(nav=((.6, 0.) if t < 3 else (1. if int(t * 4) % 2 else -1., 1. if int(t * 3) % 2 else -1.))), **(dict(vx=.5) if 4 <= t < 5 else {})), 4, "MANUAL", "stop1"),
    ("手動轉 90° 後放開", flat, lambda t: dict(nav=None, **(dict(wz=.8) if 4 <= t < 6 else {})), 4, "MANUAL", "turn"),
    ("衝向 60 cm 斷崖：搖桿搶回", EDGE, lambda t: after(t, 7.2, vx=-1.), 7.2, "MANUAL", "edge"),
    ("衝向 60 cm 斷崖：撥停住", EDGE, lambda t: after(t, 7.2, mode=-1), 7.2, "HOLD", "edge"),
    ("上坡 20° 中途撥停住", lambda mu: terrain("ramp", mu, deg=20, L=6.), lambda t: after(t, 6.5, mode=-1), 6.5, "HOLD", "stop"),
    ("上坡 20° 中途搶斷退回", lambda mu: terrain("ramp", mu, deg=20, L=6.), lambda t: after(t, 6.5, vx=-.6), 6.5, "MANUAL", "back"),
    ("下坡 15° 中途撥停住", lambda mu: terrain("down", mu, deg=15, L=8.), lambda t: after(t, 6.5, mode=-1), 6.5, "HOLD", "stop"),
    ("樓梯 10 cm 中途搶斷退回", lambda mu: terrain("stairs", mu, rise=.10, run=.35, n=8), lambda t: after(t, 6, vx=-.5), 6, "MANUAL", "back"),
    ("碎石 5 cm 上搶斷轉彎", lambda mu: terrain("rough", mu, amp=.05), lambda t: after(t, 5, vx=.4, wz=.8), 5, "MANUAL", "up"),
    ("亂推搖桿 10 秒", flat, None, 3, "MANUAL", "up"),
    ("機身急停：立即斷扭力", flat, lambda t: after(t, 4, es=True), 4, "KILL", "kill"),
]
_C = {}
def job(a):
    i, k, p, pay = a; from policy2 import Policy2; c = _C.setdefault(p, None) or _C.__setitem__(p, Policy2(p)) or _C[p]
    nm, ter, sc, te, want, chk = S[i]; rng = np.random.default_rng(1000 * (300 + i) + k); T = ter(.9 * rng.uniform(.9, 1.1)); m = build(T, mass_add=pay + rng.uniform(-2, 2))
    if sc is None: X = rng.uniform(-1, 1, (40, 2)); sc = lambda t: dict(vx=X[int(t / .4) % 40, 0], wz=X[int(t / .4) % 40, 1]) if t >= 3 else {}
    r = Robot(m, 1., k, int(rng.integers(0, 4))); C = Ctl(c, sc, rng); R = run(m, C, (0, 0), T=te + (2. if chk == "kill" else 9. if chk == "up" else 5.), z0=T.get("z0", 0), yaw=rng.uniform(-.05, .05), robot=r)
    L = C.L; t = np.array([l[0] for l in L]); J = [l for l in L if l[0] >= te - 1e-9]; lat = next((l[0] - te for l in J if l[1] == want), None); v = np.array([l[4] for l in J]); x = np.array([l[5] for l in J]); y = np.array([l[6] for l in J]); fall = R["result"] == "跌倒"; ok = lat is not None and (not fall or chk == "kill"); D = {}
    if ok and chk in ("stop", "stop1"): j0 = 50 if chk == "stop1" else 0; q = np.where(abs(v[j0:]) < .1)[0]; e = np.hypot(x[-1] - x[-100], y[-1] - y[-100]); D = dict(dist=float(np.max(np.hypot(x - x[0], y - y[0]))), drift=float(e), tstop=float(q[0] * .02) if len(q) else 9.); ok = D["tstop"] < 2. and e < .25
    if ok and chk == "back": q = np.where(v < 0)[0]; D = dict(trev=float(q[0] * .02) if len(q) else 9., over=float(x.max() - x[0])); ok = x[-1] < x[0] - .3
    if ok and chk == "edge": D = dict(over=float(x.max() - x[0]), margin=float(4.5 - x.max())); ok = x.max() < 4.5 and R["z"] > .9
    if ok and chk == "turn": h = np.unwrap([l[7] for l in J]); D = dict(turn=float(math.degrees(h[110] - h[0])), back=float(math.degrees(h[-1] - h[125]))); ok = D["turn"] > 60 and abs(D["back"]) < 12
    return i, dict(ok=bool(ok), lat=lat, fall=fall, **D)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); q = argparse.ArgumentParser(); q.add_argument("ctrl"); q.add_argument("--n", type=int, default=10); q.add_argument("--k0", type=int, default=0); q.add_argument("--pay", type=float, default=0.); q.add_argument("--w", type=int, default=6); q.add_argument("--out"); a = q.parse_args(); t0 = time.time(); R = {}; O = []
    with ProcessPoolExecutor(a.w) as ex:
        for i, r in ex.map(job, [(i, k, a.ctrl, a.pay) for i in range(len(S)) for k in range(a.k0, a.k0 + a.n)], chunksize=2): R.setdefault(i, []).append(r)
    for i, L in R.items():
        lt = [r["lat"] * 1000 for r in L if r["lat"] is not None]; ks = [k for k in ("tstop", "dist", "drift", "trev", "over", "margin", "turn", "back") if any(k in r for r in L)]; D = {k: float(np.median([r[k] for r in L if k in r])) for k in ks}
        O.append(dict(case=S[i][0], n=len(L), ok=sum(r["ok"] for r in L), fall=sum(r["fall"] for r in L), lat_med=float(np.median(lt)) if lt else None, lat_max=float(max(lt)) if lt else None, **D)); print("%-22s %2d/%d 跌倒 %d ｜換手 中位 %s 最慢 %s ms ｜%s" % (S[i][0], O[-1]["ok"], len(L), O[-1]["fall"], "%.0f" % np.median(lt) if lt else "-", "%.0f" % max(lt) if lt else "-", " ".join("%s=%.2f" % z for z in D.items())), flush=True)
    json.dump(O, open(os.path.join(ROOT, "results", "teleop_%s.json" % (a.out or "test")), "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("合計 %d/%d ｜%.0f 秒" % (sum(o["ok"] for o in O), sum(o["n"] for o in O), time.time() - t0))
