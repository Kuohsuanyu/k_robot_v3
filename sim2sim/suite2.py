# 第二版場景測試：python suite2.py <onnx>[:blind] [--n 20] [--set 基本|障礙|擾動|全部] [--pay 10] [--robot k1_v7_arm.xml] [--out 名稱] [--w 6]
# 舊的 suite.CASES 全部保留（可和第一代直接比），再加：路緣、門檻、管子、亂石、波浪地、溝縫、側坡、窄階、推撞、IMU 偏移、低摩擦斑塊
import argparse, time
from concurrent.futures import ProcessPoolExecutor
from mjsim import *
import suite as S1
B = lambda x0, x1, z0, z1, mu, **k: box(x0, x1, z0, z1, mu, **k)
def rails(h, w, n, gap, mu): return "".join(B(2 + i * gap, 2 + i * gap + w, 0, h, mu, col=".80 .62 .30") for i in range(n)), 2 + (n - 1) * gap + w
def pipes(d, n, gap, mu): return "".join('<geom type="cylinder" pos="%.3f 0 %.4f" euler="1.5707963 0 0" size="%.4f 2.5" friction="%g .01 .001" rgba=".55 .58 .62 1" contype="2" conaffinity="1" condim="4"/>' % (2 + i * gap, d / 2 - .004, d / 2, mu) for i in range(n)), 2 + (n - 1) * gap
def extra(name, mu, seed, k):
    r = dict(xml="", hf="", floor=mu, goal=6., h=0., data=None, soft=False); rng = np.random.default_rng(seed)
    if name == "curb": r["xml"] = B(2, 3.5, 0, k["h"], mu) + B(5, 9, 0, k["h"], mu); r["goal"], r["h"] = 5.8, k["h"]      # 上人行道 → 下 → 再上
    if name == "rail": r["xml"], x = rails(k["h"], k["w"], k["n"], k["gap"], mu); r["goal"] = x + .8
    if name == "pipe": r["xml"], x = pipes(k["d"], k["n"], k["gap"], mu); r["goal"] = x + .8
    if name == "rock":
        for _ in range(90): a, b, h = rng.uniform(.10, .35), rng.uniform(.10, .35), rng.uniform(.3, 1) * k["h"]; r["xml"] += '<geom type="box" pos="%.3f %.3f %.4f" euler="%.3f %.3f %.3f" size="%.3f %.3f %.4f" friction="%g .01 .001" rgba=".52 .49 .45 1" contype="2" conaffinity="1" condim="4"/>' % (rng.uniform(1.6, 5.4), rng.uniform(-1.6, 1.6), h / 2 - .02, rng.uniform(-.15, .15), rng.uniform(-.15, .15), rng.uniform(0, 3.1), a, b, h / 2, mu)
    if name in ("wave", "cross"):
        n = 400; xs = np.linspace(-2, 8, n); ys = np.linspace(-2.5, 2.5, n // 2); X, Y = np.meshgrid(xs, ys); fade = np.clip((X - .8) / .8, 0, 1); z = k["amp"] * (1 - np.cos(2 * math.pi * np.clip(X - 1, 0, None) / k["L"])) / 2 if name == "wave" else (Y + 2.5) * math.tan(math.radians(k["deg"])) * fade + 2.5 * math.tan(math.radians(k["deg"])) * (1 - fade); z = z - z.min(); A = max(float(z.max()), 1e-4)
        r["hf"] = '<hfield name="hf" nrow="%d" ncol="%d" size="5 2.5 %.4f .1"/>' % (n // 2, n, A); r["data"] = (z / A).astype(np.float32); r["xml"] = '<geom type="hfield" hfield="hf" pos="3 0 0" friction="%g .01 .001" rgba=".6 .62 .55 1" contype="2" conaffinity="1" condim="4"/>' % mu; r["z0"] = float(z[n // 4, np.argmin(abs(xs))]); r["h"] = -1.
    if name == "gap": r["xml"] = B(-3, 2, 0, .5, mu) + B(2 + k["w"], 9, 0, .5, mu); r["goal"], r["h"], r["z0"] = 3.6, .5, .5
    if name == "ice": r["xml"] = B(-3, 2, 0, .02, .9) + B(2, 3.5, 0, .02, mu, col=".70 .85 .95") + B(3.5, 9, 0, .02, .9); r["h"], r["z0"], r["goal"] = .02, .02, 5.5
    return r
N = [("路緣 上下上 %d cm" % h, "curb", .9, dict(h=h / 100), .6) for h in (6, 10, 15)] + [("門檻 %d×%d cm 三道" % (h, w), "rail", .9, dict(h=h / 100, w=w / 100, n=3, gap=1.2), .6) for h, w in ((4, 8), (8, 10), (12, 12))] + [("管子 直徑 %d cm 三根" % d, "pipe", .8, dict(d=d / 100, n=3, gap=1.2), .6) for d in (5, 9, 12)]
N += [("亂石 最高 %d cm" % h, "rock", .8, dict(h=h / 100), .5) for h in (6, 10, 15)] + [("波浪地 高 %d cm" % a, "wave", .8, dict(amp=a / 100, L=1.6), .7) for a in (15, 30)] + [("側坡 %d°" % d, "cross", .8, dict(deg=d), .6) for d in (8, 15)] + [("溝縫 %d cm" % w, "gap", .9, dict(w=w / 100), .8) for w in (10, 20)] + [("冰面斑塊 μ0.1", "ice", .1, {}, .6)]
N += [("窄階 15cm/24cm（32°）", "stairs", .9, dict(rise=.15, run=.24, n=6), .6), ("緩階 14cm/76cm", "stairs", .9, dict(rise=.14, run=.76, n=6), .6), ("圓角感 滑樓梯 15cm/30cm μ0.5", "stairs", .5, dict(rise=.15, run=.30, n=6), .6)]
D = [("側推 %d N×0.2 s" % f, dict(push=(2., (0, f, 0), .2))) for f in (100, 200, 300)] + [("前推 %d N×0.2 s" % f, dict(push=(2., (f, 0, 0), .2))) for f in (200, 400)] + [("IMU 俯仰偏 %d°" % a, dict(imu=a)) for a in (3, 6)] + [("急停 1.0→0 m/s", dict(stop=1)), ("原地轉 1 rad/s", dict(turn=1))]
TAG = dict(基本=[("1", i) for i in range(len(S1.CASES))], 障礙=[("2", i) for i in range(len(N))], 擾動=[("3", i) for i in range(len(D))]); TAG["全部"] = TAG["基本"] + TAG["障礙"] + TAG["擾動"]
def ctrl(p):
    if p == "lqr": return S1.make(p)
    import onnxruntime as ort; q = p.split(":blind")[0]
    if ort.InferenceSession(re.sub(r":\w+$", "", q), providers=["CPUExecutionProvider"]).get_inputs()[0].shape[-1] == 368: from policy2 import Policy2; return Policy2(p)
    from policy import Policy; return Policy(p)
_C = {}
def job(a):
    (tag, i), k, p, rb, pay = a; c = _C.setdefault(p, None) or _C.__setitem__(p, ctrl(p)) or _C[p]
    if tag == "1":
        nm, t, mu, kw, v = S1.CASES[i]; rng = np.random.default_rng(1000 * i + k); T = terrain(t, mu * rng.uniform(.9, 1.1), seed=k, **kw); m = build(T, rb, mass_add=pay + rng.uniform(-2, 2)); g = T["goal"] if T["goal"] is not None else 6
    elif tag == "2": nm, t, mu, kw, v = N[i]; rng = np.random.default_rng(1000 * (100 + i) + k); T = terrain("stairs", mu * rng.uniform(.9, 1.1), seed=k, **kw) if t == "stairs" else extra(t, mu * rng.uniform(.9, 1.1), k, kw); m = build(T, rb, mass_add=pay + rng.uniform(-2, 2)); g = T["goal"]
    else:
        nm, q = D[i]; rng = np.random.default_rng(1000 * (200 + i) + k); m = build(terrain("flat", .9), rb, mass_add=pay + rng.uniform(-2, 2)); r = Robot(m, 1., k, int(rng.integers(0, 4)))
        if "imu" in q: e = math.radians(q["imu"]) * (1 if k % 2 else -1); gr = r.grav; r.grav = lambda: (lambda g: np.array([g[0] * math.cos(e) + g[2] * math.sin(e), g[1], -g[0] * math.sin(e) + g[2] * math.cos(e)]))(gr())
        cmd = (lambda t: (1. if t < 3 else 0., 0)) if "stop" in q else (lambda t: (0., 1. if t > 1 else 0.)) if "turn" in q else (.5, 0); R = run(m, c, cmd, T=7., push=q.get("push"), robot=r, yaw=rng.uniform(-.05, .05)); ok = R["result"] == "完成" and abs(r.d.qpos[1]) < 2.5
        if "stop" in q or "turn" in q: ok = ok and np.hypot(*r.d.qvel[:2]) < .25 and (abs(r.d.qpos[0]) < .6 if "turn" in q else True)
        R["result"] = "成功" if ok else "跌倒" if R["result"] == "跌倒" else "沒穩住"; return (tag, i), nm, R
    R = run(m, c, (v, 0), T=4 + 2.5 * g / v, goal=(g, T["h"]), z0=T.get("z0", 0), x0=rng.uniform(-.3, .3), y0=rng.uniform(-.3, .3), yaw=rng.uniform(-.08, .08), noise=1., seed=k, delay=int(rng.integers(0, 4))); return (tag, i), nm, R
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); q = argparse.ArgumentParser(); q.add_argument("ctrl"); q.add_argument("--n", type=int, default=10); q.add_argument("--set", default="全部"); q.add_argument("--only"); q.add_argument("--robot", default="k1_v7.xml"); q.add_argument("--pay", type=float, default=0.); q.add_argument("--out"); q.add_argument("--w", type=int, default=6); q.add_argument("--k0", type=int, default=0, help="隨機情境起始編號：挑策略和最後打分用不同編號"); a = q.parse_args(); t0 = time.time(); nm = lambda c: (S1.CASES if c[0] == "1" else N if c[0] == "2" else D)[c[1]][0]
    J = [(c, k, a.ctrl, a.robot, a.pay) for c in TAG[a.set] if not a.only or any(x in nm(c) for x in a.only.split(",")) for k in range(a.k0, a.k0 + a.n)]; R = {}
    with ProcessPoolExecutor(a.w) as ex:
        for c, n_, r in ex.map(job, J, chunksize=2): R.setdefault(c, []).append(r)
    O = []
    for c, L in R.items():
        ok = sum(r["result"] == "成功" for r in L); f = {}; [f.__setitem__(r["result"], f.get(r["result"], 0) + 1) for r in L if r["result"] != "成功"]; O.append(dict(group={"1": "基本", "2": "障礙", "3": "擾動"}[c[0]], case=nm(c), n=len(L), ok=ok, fail=f, x=float(np.mean([r["x"] for r in L])), peak=np.max([r["peak"] for r in L], 0).tolist(), rms=np.mean([r["rms"] for r in L], 0).tolist(), wforce=float(np.median([max(r["wforce"]) for r in L]))))
        print("%-26s %2d/%d %s" % (nm(c), ok, len(L), " ".join("%s×%d" % z for z in f.items())), flush=True)
    json.dump(O, open(os.path.join(ROOT, "results", "suite2_%s.json" % (a.out or "test")), "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("合計 %d/%d ｜%.0f 秒" % (sum(o["ok"] for o in O), sum(o["n"] for o in O), time.time() - t0))
